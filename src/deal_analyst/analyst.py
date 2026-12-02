"""The financial analyst: one deal, one run.

`analyze` reads the documents (the digest), models the deal record's own terms,
then asks the model, one streamed turn at a time, until it submits an analysis
the schema accepts. Every turn sends the same system prompt and the same three
tools, and the history is only ever appended to, the model's turns going back
verbatim with their thinking, so the cached prefix holds and no thinking block
is invalidated. The code runs the two tools the model calls: the calculator and
the book.

What a turn's stop reason does:

  tool_use     every tool called is run, one tool_result per call. A submit the
               schema accepts ends the run; one it refuses answers every call
               of the turn as an error and counts as a nudge.
  end_turn     a turn that called nothing is nudged, at most MAX_NUDGES times.
  max_tokens   the turn is thrown away, its half-written submit never read, and
               the same messages are sent once more with more room. A second
               cut-off fails the run.
  refusal      fails the run, naming the category.
  anything     fails the run, naming the stop reason.
  else

A run that fails raises AnalysisFailed and returns nothing: no partial analysis
is ever produced.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from deal_analyst import llm
from deal_analyst.book import Book, run_comparables_tool
from deal_analyst.deal import (activity_notes, adjustments_text, facts_json, facts_of,
                               terms_model, why_not_modelled)
from deal_analyst.documents import Digest, build_digest, header_name
from deal_analyst.mandate import DEFAULT_MANDATE, Mandate, system_prompt
from deal_analyst.metrics import run_compute_tool
from deal_analyst.schema import (COMPARABLES_NAME, SUBMIT_NAME, TOOLS, finalize,
                                 validate_submit)
from deal_analyst.verify import received_context, verify_analysis

log = logging.getLogger(__name__)

MAX_TOOL_TURNS = 6
MAX_NUDGES = 2
DEADLINE_SECONDS = 900
STEPS = ("documents", "terms", "analysis", "writing", "checking")
ACTIVITY_LOG_REF = "activity_log"

NUDGE = ("Your last reply called no tool. Call portfolio_comparables if you have not, then "
         "submit the analysis by calling submit_financial_analysis. Do not write the analysis "
         "as text.")

TOOL_USE = (
    "TOOL USE. Call compute_deal_metrics with the instrument's terms (principal, annual rate, "
    "term and payment frequency, and any fee, grace period, principal schedule or rate "
    "convention the record or the documents state) to see what they produce; never compute a "
    "figure yourself. Call portfolio_comparables once, with the deal's sector, type and amount, "
    "before you judge fit, concentration or the market. In its answer a book row's "
    "pct_portfolio is that position's share of the whole book, while concentration measures "
    "the book without this deal and then with it added: judge concentration on the "
    "concentration block. Then call submit_financial_analysis once, with metrics_inputs equal "
    "to the terms you modelled. The analysis is delivered only by that call, never as text."
)

_SKIPPED = {
    "unsupported_type": "a file type the reader does not open",
    "too_large": "too large to open",
    "no_text": "no text could be read from it",
    "budget": "the reading budget was spent before it",
}

_clock = time.monotonic


class AnalysisFailed(RuntimeError):
    """A run that ended without an analysis. `kind` says why: refused, truncated,
    no_submit, invalid_submit, unexpected_stop or deadline."""

    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


def _clause(reason: str) -> str:
    reason = (reason or "").strip()
    return reason[:-1] if reason.endswith(".") else reason


def _terms_text(facts: dict, terms: dict | None) -> str:
    if terms is None:
        return f"The record's own terms were not modelled: {why_not_modelled(facts)}."
    return ("The record's own terms, modelled before you were asked: compute_deal_metrics on "
            "its amount, IRR target, term and payment frequency, at the nominal rate, with no "
            "fee or grace period the record does not state. Cite the record fields they come "
            "from.\n" + json.dumps(terms, sort_keys=True, indent=2, default=str))


def _files_text(digest: Digest) -> str:
    read = [header_name(name) for name in digest.files_read]
    lines = ["Files read: " + ("; ".join(read) if read else "none.")]
    if digest.files_skipped:
        lines.append("Files skipped: " + "; ".join(
            f"{header_name(s.get('name'))} ({_SKIPPED.get(s.get('reason'), s.get('reason'))})"
            for s in digest.files_skipped))
    return "\n".join(lines)


def _deal_block(facts: dict, notes: str, terms_text: str, digest: Digest) -> str:
    return (
        "Please analyze the following investment deal and provide a complete financial "
        "assessment.\n\n"
        "THE DEAL RECORD (rate_meaning says what its IRR target is; cite its fields as kind "
        "card):\n"
        f"{facts_json(facts)}\n\n"
        f"THE DEAL'S ACTIVITY LOG (credentials removed; cite it as kind card, ref "
        f"{ACTIVITY_LOG_REF}):\n"
        f"{notes or 'The deal has no activity log.'}\n\n"
        f"{terms_text}\n\n"
        "THE DOCUMENTS:\n"
        f"{_files_text(digest)}"
        f"{digest.prompt_section()}"
    )


def _result(block, content: str, error: bool = False) -> dict:
    result = {"type": "tool_result", "tool_use_id": getattr(block, "id", None), "content": content}
    if error:
        result["is_error"] = True
    return result


def _arguments(block) -> Any:
    return getattr(block, "input", None)


def _answer(block, book: Book, company: str, tool_log: list) -> dict:
    """One tool call validated, run and answered. A call that fails is answered as
    an error the model can read, and the run goes on; only a call that answered
    is logged as a source for the verifier."""
    name = getattr(block, "name", None)
    arguments = _arguments(block)
    if not isinstance(arguments, dict):
        return _result(block, "The tool input was not a JSON object. Call the tool again.", True)
    try:
        if name == "compute_deal_metrics":
            output = run_compute_tool(arguments)
        elif name == COMPARABLES_NAME:
            output = run_comparables_tool(book, arguments, exclude_company=company)
        else:
            return _result(block, f"Unknown tool: {name}. The tools are compute_deal_metrics, "
                                  "portfolio_comparables and submit_financial_analysis.", True)
    except Exception as exc:                            # noqa: BLE001
        return _result(block, f"{type(exc).__name__}: {str(exc)[:500]}", True)
    if isinstance(output, dict) and "error" in output:
        return _result(block, json.dumps(output), True)
    tool_log.append((name, arguments, output))
    return _result(block, json.dumps(output, default=str))


def _refuse_turn(calls: list, submit, reason: str) -> list[dict]:
    return [_result(call, (f"The submission was not accepted: {_clause(reason)}. Fix it and "
                           "call submit_financial_analysis again.") if call is submit
                    else "Not run: the submission in this turn was not accepted.", True)
            for call in calls]


def analyze(deal: dict, *, documents_folder: str | Path | None = None, book: Book | None = None,
            mandate: Mandate = DEFAULT_MANDATE, settings: llm.ModelSettings | None = None,
            client=None, on_step: Callable[[str], None] | None = None) -> dict:
    """Analyse `deal` (a dict as `deal.load_deal` returns it) and return the
    analysis, verified, or raise AnalysisFailed."""
    settings = settings or llm.ModelSettings.from_env()
    client = client or llm.make_client()
    book = book or Book()
    started = _clock()
    said: set[str] = set()

    def step(name: str) -> None:
        if on_step is None or name in said:
            return
        said.add(name)
        try:
            on_step(name)
        except Exception:                               # noqa: BLE001
            pass

    company = str(deal.get("company_name") or "")
    step("documents")
    digest = build_digest(documents_folder or deal.get("documents_folder"), company, client,
                          settings)

    step("terms")
    facts = facts_of(deal)
    terms_text = _terms_text(facts, terms_model(facts))
    notes = activity_notes(deal)
    adjustments = adjustments_text(deal)
    ask = f"{adjustments}\n\n{TOOL_USE}" if adjustments else TOOL_USE
    system = [{"type": "text", "text": system_prompt(mandate), "cache_control": llm.EPHEMERAL}]
    messages: list = [{"role": "user", "content": [
        {"type": "text", "text": _deal_block(facts, notes, terms_text, digest),
         "cache_control": llm.EPHEMERAL},
        {"type": "text", "text": ask},
    ]}]

    step("analysis")
    tool_log: list[tuple[str, dict, Any]] = []
    tool_turns = nudges = invalid = 0
    max_tokens = settings.max_tokens
    cut_off = False
    unparseable = False

    def on_tool_start(name):
        if name == SUBMIT_NAME:
            step("writing")

    while True:
        elapsed = _clock() - started
        if elapsed >= DEADLINE_SECONDS:
            raise AnalysisFailed("deadline", f"The analysis ran out of time after "
                                             f"{max(1, int(elapsed // 60))} minutes.")
        try:
            final = llm.stream_turn(client, settings, system=system, tools=TOOLS,
                                    messages=messages, max_tokens=max_tokens,
                                    on_tool_start=on_tool_start)
        except ValueError as exc:
            # A tool input streamed as JSON the SDK could not parse: the turn is
            # unusable and is sent again once, unchanged.
            if unparseable:
                raise AnalysisFailed("invalid_submit", f"The model's tool input could not be "
                                                       f"parsed twice ({exc}).") from exc
            unparseable = True
            continue

        reason = llm.stop_reason(final)
        if reason == "max_tokens":
            if cut_off:
                raise AnalysisFailed("truncated", f"The analysis was cut off twice at the output "
                                                  f"limit ({max_tokens:,} tokens).")
            log.info("The turn stopped at max_tokens=%d; sending it again at %d.",
                     max_tokens, settings.retry_max_tokens)
            cut_off, max_tokens = True, settings.retry_max_tokens
            continue
        if reason == "refusal":
            raise AnalysisFailed("refused", f"The model declined this analysis (category "
                                            f"{llm.refusal_category(final) or 'none given'}).")
        if reason not in ("tool_use", "end_turn"):
            raise AnalysisFailed("unexpected_stop", f"The analysis stopped unexpectedly "
                                                    f"(stop_reason {reason}).")

        calls = llm.tool_uses(final)
        submit = next((c for c in calls if getattr(c, "name", None) == SUBMIT_NAME), None)
        if submit is not None:
            arguments = _arguments(submit)
            submitted, why = validate_submit(arguments if isinstance(arguments, dict) else None)
            if submitted is not None:
                step("checking")
                analysis = finalize(submitted, facts=facts, digest=digest.as_dict(),
                                    served_model=getattr(final, "model", None))
                received = received_context(
                    facts=facts, digest=digest.as_dict(), tool_calls=tool_log,
                    book_companies=book.companies(),
                    extra_texts=[notes, terms_text, adjustments],
                    extra_card_fields=[ACTIVITY_LOG_REF] if notes.strip() else [])
                return verify_analysis(analysis, received, mandate)
            if invalid or nudges >= MAX_NUDGES:
                raise AnalysisFailed("invalid_submit", f"The model's analysis failed its checks "
                                                       f"twice ({_clause(why)}).")
            invalid += 1
            nudges += 1
            messages.append({"role": "assistant", "content": llm.echo_content(final)})
            messages.append({"role": "user", "content": _refuse_turn(calls, submit, why)})
            continue

        if calls:
            if tool_turns >= MAX_TOOL_TURNS:
                raise AnalysisFailed("no_submit", "The model did not submit an analysis.")
            tool_turns += 1
            messages.append({"role": "assistant", "content": llm.echo_content(final)})
            messages.append({"role": "user",
                             "content": [_answer(call, book, company, tool_log) for call in calls]})
            continue

        if nudges >= MAX_NUDGES:
            raise AnalysisFailed("no_submit", "The model did not submit an analysis.")
        nudges += 1
        content = llm.echo_content(final)
        if content:
            messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": [{"type": "text", "text": NUDGE}]})
