"""The verifier: an analysis checked against what the model was given.

`received_context` names, once a run has its submit, everything the model was
handed: the deal record's fields, the files the digest read or attributes a
figure to, the tools it called, the companies of the book, and every text it
read. `verify_analysis` checks the analysis against it in four passes and
returns a copy carrying `verification`:

- Evidence. A ref that names nothing of its kind is dropped, and a claim left
  with none is listed as unsourced.
- The mandate's decision rules, one code each (`ISSUE_CODES`).
- Figures. Every number the prose states is looked for in what the model read,
  in the server's own metrics and in the mandate (each of its numbers only in
  its own unit); one found nowhere is listed as written. Both ends of a range
  are read. A percentage can match a fraction in the texts (0.5 supports 50%).
- House style: an em dash, or the lender called a fund.

Nothing here blocks a result. Pure: no file, no model call. Neither function
raises; each pass and each rule runs on its own, so a malformed field costs
that one check and the rest still run.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import re
from typing import Any

from deal_analyst.mandate import DEFAULT_MANDATE, Mandate, instrument_hurdle
from deal_analyst.style import HouseStyle

log = logging.getLogger(__name__)

ISSUE_CODES = (
    "approve_below_hurdle",
    "approve_without_documents",
    "high_risk_unmitigated",
    "below_floor",
    "conditions_count",
    "would_change_missing",
    "concentration_unaddressed",
    "card_rate_is_blended",
)

CONDITIONS_MIN, CONDITIONS_MAX = 1, 4
# Two figures agree within half a percent of the larger.
FIGURE_TOLERANCE = 0.005
# A name inside another counts only with this many letters or digits, so "pdf"
# does not stand inside every file name.
_MIN_CONTAINED = 4
_APPROVALS = ("APPROVE", "APPROVE_WITH_CONDITIONS")
_COMPARABLES = "portfolio_comparables"


def _text(value) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _number(value) -> float | None:
    if value is None or isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _lines(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [line for line in (_text(v) for v in value) if line]


def _dicts(value):
    if isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, dict):
                yield i, item


def _names(value) -> list[str]:
    out: list[str] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            name = _text(item)
            if name and name not in out:
                out.append(name)
    return out


def _as_json(value) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:                                   # noqa: BLE001
        return str(value)


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _pct(value: float) -> str:
    return f"{value:g}%"


# --- What the model was given ---

_HEADER = re.compile(r"^-{3}[ \t]*(.+?)[ \t]*-{3}[ \t]*$", re.MULTILINE)
_BRACKET = re.compile(r"\[([^\[\]\n]+)\]")


def _digest_documents(digest: dict, text: str) -> list[str]:
    found: list = []
    if isinstance(digest.get("files_read"), list):
        found += digest["files_read"]
    found += _HEADER.findall(text)
    found += _BRACKET.findall(text)
    return _names(found)


def _companies(output: dict) -> list:
    rows = []
    for key in ("book", "passed"):
        rows += [row for _, row in _dicts(output.get(key))]
    targets = output.get("pipeline_targets")
    if isinstance(targets, dict):
        rows += [row for _, row in _dicts(targets.get("deals"))]
    concentration = output.get("concentration")
    if isinstance(concentration, dict) and isinstance(concentration.get("largest_position"), dict):
        rows.append(concentration["largest_position"])
    return [row.get("company") for row in rows]


def received_context(*, facts: dict, digest: dict, tool_calls: list[tuple[str, dict, Any]],
                     book_companies: list[str] | None = None,
                     extra_texts: list[str] | None = None,
                     extra_card_fields: list[str] | None = None) -> dict:
    """What the model was given in one run, as `verify_analysis` reads it.

    `facts` is the deal record as the prompt carried it; `digest` the document
    reading as a dict; `tool_calls` one (name, input, output) per call that
    answered; `book_companies` every company of the book. `extra_texts` are
    other texts the prompt carried (notes, adjustments), and
    `extra_card_fields` other names the model may cite as kind card."""
    facts = facts if isinstance(facts, dict) else {}
    digest = digest if isinstance(digest, dict) else {}
    text = digest.get("text") if isinstance(digest.get("text"), str) else ""

    tools: list[str] = []
    outputs: list[str] = []
    portfolio: list[str] = list(book_companies or [])
    answer: dict | None = None
    for call in tool_calls if isinstance(tool_calls, (list, tuple)) else []:
        try:
            name, _arguments, output = call
        except (TypeError, ValueError):
            continue
        name = _text(name)
        if not name:
            continue
        tools.append(name)
        outputs.append(_as_json(output))
        if name == _COMPARABLES and isinstance(output, dict):
            answer = output
            portfolio += _companies(output)

    concentration = answer.get("concentration") if answer else None
    card_fields = [key for key, value in facts.items()
                   if isinstance(key, str) and value is not None
                   and not (isinstance(value, str) and not value.strip())]
    return {
        "card_fields": card_fields + list(extra_card_fields or []),
        "documents": _digest_documents(digest, text),
        "tools": _names(tools),
        "portfolio": _names(portfolio),
        "texts": [_as_json(facts), text, *outputs, *[t for t in extra_texts or [] if t]],
        "rate_meaning": _text(facts.get("rate_meaning")),
        "deal_type": _text(facts.get("deal_type")),
        "seniority": _text(facts.get("seniority")),
        "concentration": concentration if isinstance(concentration, dict) else None,
        "docs_read": bool(text.strip()) and digest.get("source") == "model",
    }


# --- Evidence ---

def _same_file(ref: str, name: str) -> bool:
    ref, name = _key(ref), _key(name)
    if ref == name:
        return True
    short, long_ = (ref, name) if len(ref) <= len(name) else (name, ref)
    return sum(c.isalnum() for c in short) >= _MIN_CONTAINED and short in long_


def _resolves(evidence, received: dict) -> bool:
    if not isinstance(evidence, dict):
        return False
    ref = _text(evidence.get("ref"))
    if not ref:
        return False
    kind = evidence.get("kind")
    if kind == "document":
        return any(_same_file(ref, name) for name in _names(received.get("documents")))
    pool = {"card": "card_fields", "tool": "tools", "portfolio": "portfolio"}.get(kind)
    return bool(pool) and _key(ref) in {_key(n) for n in _names(received.get(pool))}


def _claims(analysis: dict):
    for i, risk in _dicts(analysis.get("risk_assessment")):
        yield f"risk_assessment[{i}]", risk
    for i, point in _dicts(analysis.get("key_points_detail")):
        yield f"key_points_detail[{i}]", point
    for key in ("market_comparison", "recommendation"):
        if isinstance(analysis.get(key), dict):
            yield key, analysis[key]


def _check_evidence(analysis: dict, received: dict) -> tuple[list[str], int]:
    """Drops, in place, every ref that does not resolve. Returns the claims left
    with no evidence and how many refs were dropped."""
    unsourced: list[str] = []
    dropped = 0
    for path, item in _claims(analysis):
        if "evidence" not in item:
            continue
        refs = item["evidence"]
        refs = refs if isinstance(refs, list) else ([] if refs is None else [refs])
        kept = [ref for ref in refs if _resolves(ref, received)]
        dropped += len(refs) - len(kept)
        item["evidence"] = kept
        if not kept:
            unsourced.append(path)
    return unsourced, dropped


# --- The decision rules. Each returns (code, detail) pairs. ---

def _decision(analysis: dict) -> str:
    rec = analysis.get("recommendation")
    decision = rec.get("decision") if isinstance(rec, dict) else None
    return decision.strip().upper() if isinstance(decision, str) else ""


def _irr(analysis: dict) -> float | None:
    metrics = analysis.get("metrics")
    return _number(metrics.get("irr_estimate_pct")) if isinstance(metrics, dict) else None


def _approve_below_hurdle(analysis, received, mandate):
    irr = _irr(analysis)
    if _decision(analysis) != "APPROVE" or irr is None:
        return []
    hurdle = instrument_hurdle(mandate, received.get("deal_type"), received.get("seniority"))
    if irr >= hurdle:
        return []
    return [("approve_below_hurdle",
             f"Modelled IRR {_pct(irr)} is below the {_pct(hurdle)} hurdle for this instrument.")]


def _approve_without_documents(analysis, received, mandate):
    if _decision(analysis) != "APPROVE" or received.get("docs_read") is True:
        return []
    return [("approve_without_documents", "Approved, but the documents were not read in full.")]


def _high_risk_unmitigated(analysis, received, mandate):
    if _decision(analysis) != "APPROVE":
        return []
    out = []
    for i, risk in _dicts(analysis.get("risk_assessment")):
        level = risk.get("level")
        if isinstance(level, str) and level.strip().upper() == "HIGH" \
                and not _text(risk.get("mitigation")):
            category = _text(risk.get("category")) or "uncategorised"
            out.append(("high_risk_unmitigated",
                        f"risk_assessment[{i}] ({category}) is HIGH with no mitigation."))
    return out


def _below_floor(analysis, received, mandate):
    irr = _irr(analysis)
    floor = mandate.return_floor_pct
    if _decision(analysis) not in _APPROVALS or irr is None or irr >= floor:
        return []
    return [("below_floor", f"Modelled IRR {_pct(irr)} is below the {_pct(floor)} floor.")]


def _conditions_count(analysis, received, mandate):
    if _decision(analysis) != "APPROVE_WITH_CONDITIONS":
        return []
    count = len(_lines(analysis["recommendation"].get("conditions")))
    if CONDITIONS_MIN <= count <= CONDITIONS_MAX:
        return []
    return [("conditions_count",
             f"{count} conditions; APPROVE_WITH_CONDITIONS takes "
             f"{CONDITIONS_MIN} to {CONDITIONS_MAX}.")]


def _would_change_missing(analysis, received, mandate):
    rec = analysis.get("recommendation")
    if not isinstance(rec, dict) or _lines(rec.get("would_change")):
        return []
    return [("would_change_missing", "The recommendation does not say what would change it.")]


_CONCENTRATION = re.compile(r"concentrat", re.IGNORECASE)
_SIZING = re.compile(r"concentrat|\bsiz(?:e|ed|es|ing)\b|\b(?:re|down)siz", re.IGNORECASE)


def _concentration_unaddressed(analysis, received, mandate):
    concentration = received.get("concentration")
    if not isinstance(concentration, dict):
        return []
    largest = concentration.get("would_be_largest") is True
    sector = concentration.get("sector_would_be_largest") is True
    if not (largest or sector):
        return []
    for _, risk in _dicts(analysis.get("risk_assessment")):
        level = risk.get("level")
        category = risk.get("category")
        if isinstance(level, str) and level.strip().upper() in ("MEDIUM", "HIGH") \
                and isinstance(category, str) and _CONCENTRATION.search(category):
            return []
    rec = analysis.get("recommendation")
    conditions = _lines(rec.get("conditions")) if isinstance(rec, dict) else []
    if any(_SIZING.search(line) for line in conditions):
        return []
    what = " and ".join(words for words, on in (("be the book's largest position", largest),
                                                 ("make its sector the largest", sector)) if on)
    return [("concentration_unaddressed",
             f"The deal would {what}, and no MEDIUM or HIGH concentration risk or sizing "
             f"condition addresses it.")]


def _card_rate_is_blended(analysis, received, mandate):
    inputs = analysis.get("metrics_inputs")
    if not isinstance(inputs, dict) or inputs.get("rate_source") != "card" \
            or received.get("rate_meaning") != "blended":
        return []
    return [("card_rate_is_blended",
             "The rate is the deal record's, and its IRR target is a blended IRR, not an "
             "interest rate.")]


_RULES = (
    _approve_below_hurdle,
    _approve_without_documents,
    _high_risk_unmitigated,
    _below_floor,
    _conditions_count,
    _would_change_missing,
    _concentration_unaddressed,
    _card_rate_is_blended,
)


# --- Prose ---

def _prose(analysis: dict) -> list[tuple[str, str]]:
    out = []
    for i, risk in _dicts(analysis.get("risk_assessment")):
        out += [(f"risk_assessment[{i}].{key}", risk.get(key))
                for key in ("category", "description", "mitigation")]
    market = analysis.get("market_comparison")
    if isinstance(market, dict):
        out += [(f"market_comparison.{key}", market.get(key))
                for key in ("summary", "benchmark_context", "competitive_landscape",
                            "sector_outlook")]
    out += [(f"key_points_detail[{i}].text", point.get("text"))
            for i, point in _dicts(analysis.get("key_points_detail"))]
    rec = analysis.get("recommendation")
    if isinstance(rec, dict):
        out.append(("recommendation.reasoning", rec.get("reasoning")))
        for key in ("conditions", "would_change"):
            lines = rec.get(key)
            lines = [lines] if isinstance(lines, str) else lines
            if isinstance(lines, list):
                out += [(f"recommendation.{key}[{j}]", line) for j, line in enumerate(lines)]
    return [(path, text) for path, text in out if _text(text)]


# --- Figures ---

_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def _end(n: int) -> str:
    return (r"(?:(?P<cur" + str(n) + r">US\$|\$|USD)\s?)?"
            r"(?P<num" + str(n) + r">" + _NUMBER + r")"
            r"(?:\s?(?P<word" + str(n) + r">%|percent|pp|bps?|million|billion|thousand|mm|bn)"
            r"|(?P<suffix" + str(n) + r">[xkmb]))?")


# A figure, or a range of two joined by a hyphen or an en dash ("$3.5-4M",
# "12-18%"). Not one glued to a letter or a digit (FY25, Q2, B2B), after a word
# and a hyphen (COVID-19), or inside a date (30/06).
_FIGURE = re.compile(
    r"(?<![\w.])(?<![A-Za-z]{2}-)(?<!\w\d-)(?<!\d/)"
    + _end(1) + r"(?:[-\u2013]" + _end(2) + r")?"
    + r"(?!\w)(?!/\d)",
    re.IGNORECASE,
)
_ANY_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_PERCENT_WORDS = ("%", "percent", "pp", "bp", "bps")
_MULTIPLIERS = {"thousand": 1e3, "million": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9}


def _ends(match: re.Match) -> list[tuple]:
    ends = [tuple(match.group(f"{part}{n}") for part in ("num", "cur", "word", "suffix"))
            for n in (1, 2) if match.group(f"num{n}")]
    if len(ends) == 2:
        (num1, cur1, word1, suffix1), (num2, cur2, word2, suffix2) = ends
        if not (word1 or suffix1):
            word1, suffix1 = word2, suffix2
        if not (word2 or suffix2):
            word2, suffix2 = word1, suffix1
        cur = cur1 or cur2
        ends = [(num1, cur, word1, suffix1), (num2, cur, word2, suffix2)]
    return ends


def _figure(end: tuple) -> tuple[float, str] | None:
    """The value one end states and its kind, or None for a year (1900 to 2100)
    or a count up to 12."""
    raw, cur, word, suffix = end
    value = float(raw.replace(",", ""))
    word = (word or "").casefold()
    suffix = (suffix or "").casefold()
    kind = "amount" if cur else "number"
    if word in _PERCENT_WORDS:
        kind = "percent"
        if word in ("bp", "bps"):
            value /= 100
    elif word in _MULTIPLIERS:
        value *= _MULTIPLIERS[word]
        kind = "amount"
    elif suffix == "x":
        kind = "multiple"
    elif suffix == "k":
        value *= 1e3
        kind = "amount"
    elif suffix in ("m", "b") and (cur or "." in raw):
        value *= 1e6 if suffix == "m" else 1e9
        kind = "amount"
    if kind == "number" and raw.isdigit() and (1900 <= value <= 2100 or value <= 12):
        return None
    return value, kind


def _number_from(raw: str) -> float | None:
    try:
        number = float(raw.replace(",", ""))
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _candidates(texts: list[str]) -> list[float]:
    values: set[float] = set()
    for text in texts:
        for raw in _ANY_NUMBER.findall(text):
            number = _number_from(raw)
            if number is not None:
                values.add(number)
        for match in _FIGURE.finditer(text):
            for end in _ends(match):
                figure = _figure(end)
                if figure:
                    values.add(figure[0])
    return sorted(values)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= FIGURE_TOLERANCE * max(abs(a), abs(b))


def _supported(value: float, kind: str, candidates: list[float], mandate: Mandate) -> bool:
    if any(kind == unit and _close(value, figure) for figure, unit in mandate.figures()):
        return True
    return any(_close(value, c) or (kind == "percent" and abs(c) <= 1 and _close(value, c * 100))
               for c in candidates)


def _unsupported_figures(analysis: dict, received: dict, mandate: Mandate) -> list[str]:
    given = received.get("texts")
    texts = [t for t in given if isinstance(t, str)] if isinstance(given, list) else []
    texts.append(_as_json(analysis.get("metrics")))
    candidates = _candidates(texts)
    out: list[str] = []
    for _, text in _prose(analysis):
        for match in _FIGURE.finditer(text):
            written = match.group(0).strip()
            if written in out:
                continue
            figures = [figure for figure in map(_figure, _ends(match)) if figure]
            if any(not _supported(value, kind, candidates, mandate) for value, kind in figures):
                out.append(written)
    return out


def _house_style(analysis: dict, style: HouseStyle) -> list[str]:
    words = {"em_dash": "em dash", "called_a_fund": "lender called a fund"}
    out: list[str] = []
    for path, text in _prose(analysis):
        for rule in style.violations(text):
            entry = f"{words.get(rule, rule)} in {path}"
            if entry not in out:
                out.append(entry)
    return out


def verify_analysis(analysis: dict, received: dict, mandate: Mandate = DEFAULT_MANDATE) -> dict:
    """A copy of `analysis` with every ref that does not resolve dropped, and
    `verification`: `issues` ([{"code", "detail"}]), `unsourced` (paths of the
    claims left with no evidence), `dropped_refs`, `unsupported_figures` (each
    figure of the prose found in no input, as written) and `house_style`.

    Never raises, and never changes the caller's analysis."""
    received = received if isinstance(received, dict) else {}
    try:
        out = copy.deepcopy(analysis) if isinstance(analysis, dict) else {}
    except Exception:                                   # noqa: BLE001
        out = json.loads(json.dumps(analysis, default=str))
    style = HouseStyle(mandate.company_name, mandate.not_a_fund)

    unsourced: list[str] = []
    dropped = 0
    try:
        unsourced, dropped = _check_evidence(out, received)
    except Exception:                                   # noqa: BLE001
        log.warning("The evidence check failed.", exc_info=True)

    issues: list[dict] = []
    for rule in _RULES:
        try:
            for code, detail in rule(out, received, mandate):
                issue = {"code": code, "detail": detail}
                if issue not in issues:
                    issues.append(issue)
        except Exception:                               # noqa: BLE001
            log.warning("The rule %s failed.", rule.__name__, exc_info=True)

    figures: list[str] = []
    try:
        figures = _unsupported_figures(out, received, mandate)
    except Exception:                                   # noqa: BLE001
        log.warning("The figures check failed.", exc_info=True)
    style_findings: list[str] = []
    try:
        style_findings = _house_style(out, style)
    except Exception:                                   # noqa: BLE001
        log.warning("The house-style check failed.", exc_info=True)

    out["verification"] = {
        "issues": issues,
        "unsourced": unsourced,
        "dropped_refs": dropped,
        "unsupported_figures": figures,
        "house_style": style_findings,
    }
    return out
