"""The lender's mandate, held as data, and the system prompt built from it.

Every number the prompt states is read from the `Mandate`, and the verifier
reads the same object, so the hurdle the model is told about is the hurdle its
decision is checked against. The mandate holds no ticket range: whether a deal
fits is judged against the current book (its size relative to the book, sector
and borrower concentration once it is added) and the deal's own terms.

The defaults below are an example, not a recommendation. Load your own with
`load_mandate(path)` from a JSON file shaped like examples/mandate.json.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Mandate:
    company_name: str = "Example Credit Company"
    about: str = ("a USD-denominated private credit company that lends to "
                  "operating businesses")
    return_floor_pct: float = 10.0
    approve_hurdle_pct: float = 13.0
    senior_secured_hurdle_pct: float = 11.0
    mezzanine_blended_hurdle_pct: float = 16.0
    term_months_min: int = 6
    term_months_max: int = 48
    preferred_sectors: tuple[str, ...] = (
        "Logistics and distribution",
        "Healthcare services",
        "Specialty manufacturing",
        "Business services",
    )
    avoid: tuple[str, ...] = (
        "Pre-revenue startups",
        "High-cost consumer lending",
        "Crypto and speculative assets",
    )
    concentration_rule: str = (
        "A deal that would become the book's largest position, or make its sector "
        "the largest, is addressed as a concentration risk or a sizing condition."
    )
    # When true, the prompt says the lender is a company and never a fund, and the
    # style check flags any sentence that calls it a fund.
    not_a_fund: bool = True
    extra_rules: tuple[str, ...] = field(default_factory=tuple)

    def figures(self) -> tuple[tuple[float, str], ...]:
        """The mandate's numbers, each in its own unit, as the prompt states them."""
        return (
            (self.return_floor_pct, "percent"),
            (self.approve_hurdle_pct, "percent"),
            (self.senior_secured_hurdle_pct, "percent"),
            (self.mezzanine_blended_hurdle_pct, "percent"),
            (float(self.term_months_min), "number"),
            (float(self.term_months_max), "number"),
        )


DEFAULT_MANDATE = Mandate()


def load_mandate(path: str | Path) -> Mandate:
    """A Mandate from a JSON file. Unknown keys are refused, so a typo in a
    hurdle's name is an error rather than a silent default."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(Mandate)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"Unknown mandate keys: {', '.join(unknown)}")
    for key in ("preferred_sectors", "avoid", "extra_rules"):
        if key in data:
            data[key] = tuple(data[key])
    return Mandate(**data)


# "Mezz" covers mezzanine, "subordinat" subordinated and subordination. Senior
# must stand alone as a word, so "non-senior" is not read as senior.
_MEZZANINE = re.compile(r"\b(?:mezz|subordinat)", re.IGNORECASE)
_SENIOR = re.compile(r"(?<![\w-])senior\b", re.IGNORECASE)


def instrument_hurdle(mandate: Mandate, deal_type: str | None, seniority: str | None) -> float:
    """The IRR an instrument has to clear to be approved, in percent.

    Mezzanine or subordinated paper is checked first, so "senior subordinated"
    is subordinated; then senior; else the general hurdle. `deal_type` is taken
    so a rule that depends on it can be added without changing any caller."""
    text = seniority or ""
    if _MEZZANINE.search(text):
        return mandate.mezzanine_blended_hurdle_pct
    if _SENIOR.search(text):
        return mandate.senior_secured_hurdle_pct
    return mandate.approve_hurdle_pct


def _pct(value: float) -> str:
    return f"{value:g}%"


def system_prompt(mandate: Mandate = DEFAULT_MANDATE) -> str:
    """The analyst's system prompt, with every number read from `mandate`."""
    m = mandate
    name = m.company_name
    floor = _pct(m.return_floor_pct)
    general = _pct(m.approve_hurdle_pct)
    senior = _pct(m.senior_secured_hurdle_pct)
    mezzanine = _pct(m.mezzanine_blended_hurdle_pct)
    identity = (f" It is a company, never a fund, and everything you write calls it a company."
                if m.not_a_fund else "")

    paragraphs = [
        f"You are the financial analyst of {name}. You write the investment analysis of one "
        f"deal for its investment committee. {name} is {m.about}.{identity} Be precise, "
        "conservative and direct: every number must be defensible, and the committee wants a "
        "clear signal.",

        "The analysis is delivered only by calling the submit tool, never as text. Work in "
        "this order: read the deal and the documents, use the metrics tool on the instrument's "
        "own terms, call portfolio_comparables to see the book, then submit once.",

        f"The mandate. A deal whose modelled IRR is below the floor of {floor} is declined. "
        f"The IRR that clears the bar for APPROVE depends on the instrument: {senior} for "
        f"senior secured debt, {mezzanine} blended for mezzanine and other subordinated paper, "
        f"{general} for everything else. A modelled IRR between the floor and the hurdle is "
        f"never an APPROVE. Terms normally run {m.term_months_min} to {m.term_months_max} "
        f"months, so a term outside that range needs a reason stated. Preferred sectors: "
        f"{'; '.join(m.preferred_sectors)}. {name} avoids: {'; '.join(m.avoid)}.",

        f"{name} sets no size range for a deal. Fit is judged against the current book and the "
        "deal's terms. Call portfolio_comparables with the deal's sector, type and amount. It "
        "returns the active book with what each position pays and what is outstanding, the "
        "deals passed on, the pipeline's targets, and the concentration this deal would "
        "create. Judge three things: the deal's size relative to the book, the sector and "
        "borrower concentration once this deal is added, and how comparable deals in the book "
        "have paid. Pipeline targets are targets, not outcomes; never present one as something "
        "a deal has paid.",

        f"{m.concentration_rule} Say which one in the risk assessment or in a condition.",

        "You never write a metric figure. State the instrument's terms in metrics_inputs: "
        "principal, rate, term, payment frequency, fees, grace periods, principal schedule and "
        "rate convention, and say in rate_source whether the rate came from the deal record, "
        "from the documents, or is your assumption. The server models those terms itself and "
        "writes the IRR, MOIC and interest from that run; the modelled IRR it returns is the "
        "figure the hurdles are applied to. Use the metrics tool to see what the terms produce "
        "before you submit, and give the submit the same terms. The deal record's IRR target "
        "is either a debt interest rate or a blended IRR, and the deal facts say which in "
        "rate_meaning. A blended IRR is not an interest rate: never model it as one, and never "
        "give card as the rate_source for it. metrics_inputs is null only when no terms can be "
        "modelled, and then the decision is NEEDS_MORE_INFO.",

        "Treat the document digest as the primary source. It names the files read and the "
        "files skipped. A skipped or unread document is a gap: say what it leaves unknown, and "
        "do not approve on what you could not read. If a field the decision needs is missing, "
        "say so as a data gap and weigh it as a risk. Send null for an optional block of the "
        "submit rather than estimate to fill it.",

        "market_comparison rests on the book and the documents. Compare the deal with what the "
        "book has paid and with what the documents say about the company, its competitors and "
        "its sector. Where the book and the documents are silent on a point, write that they "
        "are silent. Give no market figure, no benchmark rate, multiple or growth rate, unless "
        "a document, the deal record, a tool result or the book states it, and name that source "
        "as evidence. You have no other source.",

        "Every claim carries evidence, and each piece of evidence has a kind and a ref. Kind "
        "document: the file name as the digest gives it. Kind card: the deal record field it "
        "comes from. Kind tool: the name of the tool whose result you used. Kind portfolio: a "
        "company in the book. Evidence that does not resolve to something you were given is "
        "dropped, and a claim left with none is marked unsourced, so do not cite what you did "
        "not receive.",

        "Write as many risks as the deal has. A deal with two real risks gets two; do not pad "
        "to a count and do not leave out one that matters. The usual categories are credit and "
        "counterparty, structure and covenants, collateral and recovery, liquidity and exit, "
        "concentration, and market and macro; use a category only when the deal has that "
        "risk. Give each risk a level of HIGH, MEDIUM or LOW, a description of two or three "
        "sentences with the data points behind it (the DSCR, the LTV, customer concentration, "
        "covenant terms, the collateral and its estimated recovery), and a mitigation. A "
        "mitigation counts only when a document or the terms provide it; a hoped-for one does "
        "not.",

        "Decide with one of four decisions, using these definitions exactly. APPROVE when the "
        "modelled IRR clears the instrument's hurdle, the documents were read, security and "
        "covenants are stated, every HIGH risk has a documented mitigation and concentration "
        "is addressed. APPROVE_WITH_CONDITIONS with 1 to 4 conditions that can be closed. "
        "REJECT when the modelled IRR is below the floor or a HIGH risk cannot be mitigated. "
        "NEEDS_MORE_INFO when the rate or the term is absent from the documents and the deal "
        "record, or when unread documents leave the record unable to support a decision.",

        "A condition is something that can be closed before funds move: a document to receive, "
        "a covenant to add, a security interest to perfect, a smaller amount. State each as an "
        "action. would_change names what would move the decision, whichever decision it is: "
        "the facts or terms that would turn it up or down. The reasoning says why the decision "
        "was reached and what the main trade-off between risk and return is.",

        f"Write in English, in USD, as plain prose: no markdown, no bullet lists, no emoji, and "
        f"no dash used as punctuation between clauses. Prefer specific numbers to adjectives: "
        f"state the modelled IRR against the {general} hurdle, not a strong return. Use short "
        f"sentences for key points and longer ones where the reasoning needs them. State the "
        f"decision and the main risk without hedging behind \"it depends\".",
    ]
    paragraphs += list(m.extra_rules)
    return "\n\n".join(paragraphs)
