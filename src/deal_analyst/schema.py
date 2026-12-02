"""The analyst's tools, its closed submit, and the metrics the server models.

The model never writes a metric. It states the instrument's terms in
`metrics_inputs`, with `rate_source` saying where the rate came from, and the
server runs the calculator on those terms (`server_metrics`); `finalize` stores
what that run returns as `metrics`. A figure the model computed in its head
never reaches the committee.

Every object of the submit schema is closed and lists every property as
required; a value that may be absent is nullable instead. The tool inputs
stream unvalidated (eager input streaming), so `validate_submit` enforces the
schema itself: it restores what a strict grammar would have guaranteed (an
absent nullable key is null, a whole number is an integer where the schema says
integer), then `Analysis`, the Pydantic mirror, checks the rest.

Evidence kinds are exactly document, card, tool and portfolio: the analyst has
no web access, so it can cite only what it was given.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from deal_analyst.metrics import COMPUTE_TOOL, compute_deal_metrics

SUBMIT_NAME = "submit_financial_analysis"
COMPARABLES_NAME = "portfolio_comparables"

COMPARABLES_TOOL = {
    "name": COMPARABLES_NAME,
    "description": (
        "Read the lender's own book as the comparables for this deal. Returns every active "
        "position with its debt interest, its blended IRR, the kind of variable return it has, "
        "what is outstanding, its share of the portfolio, its sector and how it is paying. Then "
        "the deals passed on, the pipeline's targets (targets, not outcomes), and the "
        "concentration this deal would create once added: its share of the book, the largest "
        "position before and after, the sector's share before and after, and whether the deal "
        "or its sector would become the largest. Pass the deal's sector, type and amount."
    ),
    "eager_input_streaming": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sector": {"type": "string", "description": "The deal's sector."},
            "deal_type": {"type": "string", "description": "The deal's type (e.g. Debt)."},
            "amount_usd": {"type": "number", "description": "The deal's amount in USD."},
            "limit": {"type": "integer", "description": "How many passed deals and targets to list (default 5)."},
        },
    },
}


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


def _nullable(kind: str, description: str) -> dict:
    return {"type": [kind, "null"], "description": description}


def _nullable_enum(values: list[str], description: str) -> dict:
    return {"type": ["string", "null"], "enum": [*values, None], "description": description}


def _closed(properties: dict, description: str | None = None) -> dict:
    node = {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}
    if description:
        node["description"] = description
    return node


def _or_null(node: dict) -> dict:
    return {"anyOf": [node, {"type": "null"}]}


def _array(items: dict, description: str) -> dict:
    return {"type": "array", "description": description, "items": items}


EVIDENCE_KINDS = ["document", "card", "tool", "portfolio"]


def _evidence() -> dict:
    return _array(
        _closed({
            "kind": {"type": "string", "enum": list(EVIDENCE_KINDS),
                     "description": "document: a file the digest names. card: a field of the "
                                    "deal record. tool: a tool whose result you used. "
                                    "portfolio: a company in the book."},
            "ref": _string("The file name as the digest gives it, the deal record field's name, "
                           "the tool's name, or the company's name as the book gives it."),
        }),
        "Where this comes from, one entry per source. Cite only what you were given.",
    )


_METRICS_INPUTS = _closed({
    "principal_usd": _number("Principal in USD."),
    "annual_rate_pct": _number("Annual interest rate in percent (e.g. 12 for 12%). Never a "
                               "blended IRR."),
    "term_months": {"type": "integer", "description": "Term in months."},
    "payment_frequency": {"type": "string",
                          "enum": ["monthly", "quarterly", "semi-annual", "annual", "bullet"],
                          "description": "How often interest is paid. bullet: interest and "
                                         "principal are paid once, at maturity."},
    "annual_noi_usd": _nullable("number", "The borrower's annual net operating income or cash "
                                          "flow, for DSCR. null when no document states it."),
    "origination_fee_pct": _nullable("number", "Origination fee paid to the lender at closing, "
                                               "in percent of principal. null when none."),
    "exit_fee_pct": _nullable("number", "Exit fee paid to the lender at maturity, in percent "
                                        "of principal. null when none."),
    "interest_grace_months": _nullable("integer", "Months before the first interest payment. "
                                                  "null when there is no grace."),
    "principal_grace_months": _nullable("integer", "Amortising only: months before the first "
                                                   "principal instalment. null for the default, "
                                                   "one payment period after deployment."),
    "principal_schedule": _nullable_enum(["bullet", "amortising"],
                                         "bullet: all principal at maturity. amortising: equal "
                                         "instalments, one per payment period. null reads as "
                                         "bullet."),
    "rate_convention": _nullable_enum(["nominal", "effective"],
                                      "nominal: the rate divided by 12 each month, simple "
                                      "interest. effective: the compounded annual rate. null "
                                      "reads as nominal."),
    "rate_source": {"type": "string", "enum": ["card", "documents", "assumption"],
                    "description": "Where annual_rate_pct comes from: the deal record's IRR "
                                   "target (only when the facts' rate_meaning is "
                                   "debt_interest), the documents, or your assumption."},
}, "The instrument's terms. The server models them and writes the IRR, MOIC and interest from "
   "that run; you never write a metric. null only when no terms can be modelled, and then the "
   "decision is NEEDS_MORE_INFO.")

_TARGET_FINANCIALS = _closed({
    "period_label": _nullable("string", "e.g. 'LTM' or 'FY25'."),
    "revenue_usd": _nullable("number", "Revenue over the period, as stated."),
    "ebitda_usd": _nullable("number", "EBITDA over the period, as stated."),
    "ebitda_margin_pct": _nullable("number", "EBITDA margin in percent, as stated."),
    "revenue_breakdown": _array(
        _closed({"label": _string("Line of business."),
                 "pct": _number("Its share of revenue in percent.")}),
        "Revenue split by line of business, as stated. Empty when the documents give no split.",
    ),
}, "The borrower's own trailing figures, only where the documents state them. null when its "
   "accounts were not provided. Never infer these from the loan terms.")

_CAPITAL_STACK = _closed({
    "sources": _or_null(_array(
        _closed({"label": _string("e.g. 'Senior debt (13.75%)'."),
                 "amount_usd": _number("The source's amount in USD."),
                 "is_lender": _nullable("boolean", "true for the lender's own source.")}),
        "Each source of funds with its amount, as stated. null when none is stated.",
    )),
    "ownership_pct": _nullable("number", "The lender's equity stake in percent, if any."),
    "entry_multiple_x": _nullable("number", "Entry multiple on unadjusted LTM EBITDA."),
}, "Sources of funds for the transaction, as stated. null when the deal is a single instrument "
   "with no stack.")

_RETURNS_BY_LEG = _array(
    _closed({
        "basis": _string("Short label, 24 characters or fewer: 'Debt only', 'Equity only', "
                         "'Blended'. Not a sentence."),
        "capital_usd": _nullable("number", "The leg's capital in USD."),
        "irr_pct": _nullable("number", "The leg's IRR in percent, as the documents state it."),
        "moic_x": _nullable("number", "The leg's MOIC, as the documents state it."),
    }),
    "Returns split by instrument where the deal has more than one leg, as the documents state "
    "them. null for a single-leg deal: the server's metrics carry that case.",
)

_EXIT_SENSITIVITY = _array(
    _closed({
        "label": _string("e.g. '4.5x (base case)'."),
        "irr_pct": _nullable("number", "The blended IRR at this exit, in percent."),
        "moic_x": _nullable("number", "The blended MOIC at this exit."),
        "is_base": _nullable("boolean", "true for the base case."),
    }),
    "Blended outcome at each exit multiple the documents model. null when no exit is modelled.",
)

_RISK = _closed({
    "category": _string("The kind of risk, e.g. credit and counterparty, structure and "
                        "covenants, collateral and recovery, liquidity and exit, "
                        "concentration, market and macro."),
    "level": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
    "description": _string("2-3 sentences with the data points behind the risk."),
    "mitigation": _nullable("string", "What reduces the risk, only when a document or the "
                                      "terms provide it. null when nothing does."),
    "evidence": _evidence(),
})

_KEY_POINT = _closed({
    "text": _string("One observation a decision-maker needs to know."),
    "evidence": _evidence(),
})

_MARKET_COMPARISON = _closed({
    "summary": _string("2-3 sentences: how this deal compares with what the book has paid and "
                       "with what the documents say."),
    "benchmark_context": _string("Benchmarks only where the book, the deal record, a tool or a "
                                 "document states them; otherwise say they are silent."),
    "competitive_landscape": _string("The company's competitive position as the documents "
                                     "describe it, or that they are silent on it."),
    "sector_outlook": _string("The sector's trajectory as the documents describe it, or that "
                              "they are silent on it."),
    "evidence": _evidence(),
})

_RECOMMENDATION = _closed({
    "decision": {"type": "string",
                 "enum": ["APPROVE", "APPROVE_WITH_CONDITIONS", "REJECT", "NEEDS_MORE_INFO"]},
    "reasoning": _string("Why the decision was reached and the main trade-off between risk and "
                         "return."),
    "conditions": _array(_string("An action that can be closed before funds move."),
                         "1 to 4 conditions for APPROVE_WITH_CONDITIONS; empty otherwise."),
    "would_change": _array(_string("A fact or term that would move the decision."),
                           "What would turn the decision up or down, whichever it is."),
    "evidence": _evidence(),
})

SUBMIT_SCHEMA = _closed({
    "metrics_inputs": _or_null(_METRICS_INPUTS),
    "target_financials": _or_null(_TARGET_FINANCIALS),
    "capital_stack": _or_null(_CAPITAL_STACK),
    "returns_by_leg": _or_null(_RETURNS_BY_LEG),
    "exit_sensitivity": _or_null(_EXIT_SENSITIVITY),
    "risk_assessment": _array(_RISK, "As many risks as the deal has, each with its evidence."),
    "market_comparison": _MARKET_COMPARISON,
    "key_points_detail": _array(_KEY_POINT, "The observations a decision-maker needs, each with "
                                            "its evidence."),
    "recommendation": _RECOMMENDATION,
})

SUBMIT_TOOL = {
    "name": SUBMIT_NAME,
    "description": "Submit the complete structured financial analysis of the deal. State the "
                   "instrument's terms in metrics_inputs; the server models them and writes the "
                   "metrics.",
    "eager_input_streaming": True,
    "input_schema": SUBMIT_SCHEMA,
}

TOOLS = [COMPUTE_TOOL, COMPARABLES_TOOL, SUBMIT_TOOL]


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Evidence(_Closed):
    kind: Literal["document", "card", "tool", "portfolio"]
    ref: str


class MetricsInputs(_Closed):
    principal_usd: float
    annual_rate_pct: float
    term_months: int
    payment_frequency: Literal["monthly", "quarterly", "semi-annual", "annual", "bullet"]
    annual_noi_usd: Optional[float]
    origination_fee_pct: Optional[float]
    exit_fee_pct: Optional[float]
    interest_grace_months: Optional[int]
    principal_grace_months: Optional[int]
    principal_schedule: Optional[Literal["bullet", "amortising"]]
    rate_convention: Optional[Literal["nominal", "effective"]]
    rate_source: Literal["card", "documents", "assumption"]


class RevenueLine(_Closed):
    label: str
    pct: float


class TargetFinancials(_Closed):
    period_label: Optional[str]
    revenue_usd: Optional[float]
    ebitda_usd: Optional[float]
    ebitda_margin_pct: Optional[float]
    revenue_breakdown: list[RevenueLine]


class Source(_Closed):
    label: str
    amount_usd: float
    is_lender: Optional[bool]


class CapitalStack(_Closed):
    sources: Optional[list[Source]]
    ownership_pct: Optional[float]
    entry_multiple_x: Optional[float]


class Leg(_Closed):
    basis: str
    capital_usd: Optional[float]
    irr_pct: Optional[float]
    moic_x: Optional[float]


class ExitCase(_Closed):
    label: str
    irr_pct: Optional[float]
    moic_x: Optional[float]
    is_base: Optional[bool]


class Risk(_Closed):
    category: str
    level: Literal["HIGH", "MEDIUM", "LOW"]
    description: str
    mitigation: Optional[str]
    evidence: list[Evidence]


class KeyPoint(_Closed):
    text: str
    evidence: list[Evidence]


class MarketComparison(_Closed):
    summary: str
    benchmark_context: str
    competitive_landscape: str
    sector_outlook: str
    evidence: list[Evidence]


class Recommendation(_Closed):
    decision: Literal["APPROVE", "APPROVE_WITH_CONDITIONS", "REJECT", "NEEDS_MORE_INFO"]
    reasoning: str
    conditions: list[str]
    would_change: list[str]
    evidence: list[Evidence]


class Analysis(_Closed):
    metrics_inputs: Optional[MetricsInputs]
    target_financials: Optional[TargetFinancials]
    capital_stack: Optional[CapitalStack]
    returns_by_leg: Optional[list[Leg]]
    exit_sensitivity: Optional[list[ExitCase]]
    risk_assessment: list[Risk]
    market_comparison: MarketComparison
    key_points_detail: list[KeyPoint]
    recommendation: Recommendation


_ARGUMENTS = ("principal_usd", "annual_rate_pct", "term_months", "payment_frequency",
              "annual_noi_usd", "origination_fee_pct", "exit_fee_pct", "interest_grace_months",
              "principal_schedule", "principal_grace_months")


def server_metrics(inputs: dict | None) -> dict:
    """The metrics the calculator gives on `inputs`, plus the term it modelled.

    {} for None. A refusal raises ValueError with its sentence, and so does an
    arithmetic error, so `validate_submit` never raises."""
    if inputs is None:
        return {}
    arguments = {name: inputs.get(name) for name in _ARGUMENTS}
    try:
        out = compute_deal_metrics(**arguments,
                                   rate_convention=inputs.get("rate_convention") or "nominal")
    except ArithmeticError as exc:
        raise ValueError("The calculator could not model these terms.") from exc
    if "error" in out:
        raise ValueError(out["error"])
    return {**out, "term_months": out["inputs"]["term_months"]}


def _path(loc: tuple) -> str:
    """("risk_assessment", 0, "level") as "risk_assessment[0].level"."""
    path = ""
    for part in loc:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    return path or "input"


def _takes_null(node: dict) -> bool:
    kind = node.get("type")
    if isinstance(kind, list) and "null" in kind:
        return True
    return any(branch.get("type") == "null" for branch in node.get("anyOf") or [])


def _as_the_grammar_would(value, node: dict):
    """`value` as strict decoding against `node` would have given it, and no more:
    an absent nullable key is null, and 12.0 is 12 where the schema says integer.
    Everything else is left for the mirror to judge. Never changes `value`."""
    if value is None:
        return None
    branches = [b for b in node.get("anyOf") or [] if b.get("type") != "null"]
    if branches:
        node = branches[0]
    kind = node.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if "integer" in kinds and isinstance(value, float) and value.is_integer():
        return int(value)
    if "object" in kinds and isinstance(value, dict):
        properties = node.get("properties") or {}
        out = {key: _as_the_grammar_would(item, properties[key]) if key in properties else item
               for key, item in value.items()}
        for key, sub in properties.items():
            if key not in out and _takes_null(sub):
                out[key] = None
        return out
    if "array" in kinds and isinstance(value, list):
        return [_as_the_grammar_would(item, node["items"]) for item in value]
    return value


def validate_submit(payload: dict) -> tuple[Analysis | None, str | None]:
    """The submit as a model, or why it was refused, in one sentence.

    In order: the first schema error ("<path>: <message>"), an
    APPROVE_WITH_CONDITIONS with no condition, null terms outside
    NEEDS_MORE_INFO, and a calculator refusal on the stated terms."""
    if not isinstance(payload, dict):
        return None, "input: the submission is not an object"
    payload = _as_the_grammar_would(copy.deepcopy(payload), SUBMIT_SCHEMA)
    try:
        model = Analysis.model_validate(payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        return None, f"{_path(first['loc'])}: {first['msg']}"

    decision = model.recommendation.decision
    if decision == "APPROVE_WITH_CONDITIONS" and not any(
            c.strip() for c in model.recommendation.conditions):
        return None, "APPROVE_WITH_CONDITIONS needs at least one condition."
    if model.metrics_inputs is None:
        if decision != "NEEDS_MORE_INFO":
            return None, "metrics_inputs is null outside NEEDS_MORE_INFO."
        return model, None
    try:
        server_metrics(model.metrics_inputs.model_dump())
    except ValueError as exc:
        return None, str(exc)
    return model, None


def finalize(submitted: Analysis, *, facts: dict, digest: dict, served_model: str | None) -> dict:
    """The analysis as it is stored: what the model submitted, the metrics the
    server modelled from it, the deal facts it was given and the reading of the
    documents it worked from."""
    analysis = submitted.model_dump()
    return {
        **analysis,
        "metrics": server_metrics(analysis["metrics_inputs"]),
        "key_points": [point.text for point in submitted.key_points_detail],
        "deal_facts": facts,
        "model": served_model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "documents": digest,
    }
