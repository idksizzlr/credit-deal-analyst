"""The calculator: a credit instrument's metrics, modelled month by month.

The model never computes a figure itself. It calls `compute_deal_metrics` with
the instrument's terms, and the server runs the same function on the terms the
model finally submits, so every IRR, MOIC and interest figure in an analysis is
reproducible from its stated inputs.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from deal_analyst.schedule import DebtTerms, returns, schedule

# Fifty years. Every month is a row, so a term the model invents could otherwise
# exhaust the host's memory.
MAX_TERM_MONTHS = 600

_FREQ_MONTHS = {"monthly": 1, "quarterly": 3, "semi-annual": 6, "semiannual": 6, "annual": 12}
_PAID = {1: "monthly", 3: "quarterly", 6: "semi-annually", 12: "annually"}


def normalize_frequency(value: str | None) -> int | None:
    """Months between interest payments; None for a bullet, paid once at maturity.
    An unknown or missing frequency reads as monthly."""
    key = (value or "").strip().lower()
    if key == "bullet":
        return None
    return _FREQ_MONTHS.get(key, 1)


def compute_deal_metrics(principal_usd: float, annual_rate_pct: float, term_months: int,
                         payment_frequency: str | None = "monthly",
                         annual_noi_usd: float | None = None, *,
                         origination_fee_pct: float | None = None,
                         exit_fee_pct: float | None = None,
                         interest_grace_months: int | None = None,
                         principal_schedule: str | None = None,
                         principal_grace_months: int | None = None,
                         rate_convention: str | None = None) -> dict:
    """Deterministic metrics of a loan on its own terms.

    Returns {"error": ...} for terms it cannot model, never raises on them."""
    principal = float(principal_usd or 0)
    rate = float(annual_rate_pct or 0)
    months = int(term_months or 0)
    if principal <= 0 or months <= 0:
        return {"error": "principal_usd and term_months must both be above zero."}
    if months > MAX_TERM_MONTHS:
        return {"error": f"term_months must be {MAX_TERM_MONTHS} or fewer."}

    kind = (principal_schedule or "bullet").strip().lower()
    convention = (rate_convention or "nominal").strip().lower()
    if kind not in ("bullet", "amortising"):
        return {"error": f"principal_schedule must be bullet or amortising, not {principal_schedule!r}."}
    if convention not in ("nominal", "effective"):
        return {"error": f"rate_convention must be nominal or effective, not {rate_convention!r}."}

    frequency = normalize_frequency(payment_frequency)
    grace = int(interest_grace_months or 0)
    origination = float(origination_fee_pct or 0)
    exit_fee = float(exit_fee_pct or 0)
    rows = schedule(DebtTerms(
        principal=principal, annual_rate=rate / 100.0, duration_months=months,
        # A bullet pays its interest once, at maturity, whatever grace was asked for.
        interest_frequency_months=frequency or months,
        interest_grace_months=months if frequency is None else grace,
        principal_schedule=kind,
        principal_grace_months=None if principal_grace_months is None else int(principal_grace_months),
        origination_fee=origination / 100.0, exit_fee=exit_fee / 100.0,
        rate_convention=convention,
    ))
    result = returns(rows)
    repaid = [r for r in rows if r.principal_paid]

    sentences = [
        f"Modelled month by month at {rate:g}% a year, "
        f"{'effective (compounded)' if convention == 'effective' else 'nominal (simple interest)'}, "
        f"term {months}m.",
        "Interest is paid once, at maturity." if frequency is None else
        f"Interest is paid {_PAID[frequency]}" + (f", after {grace} months of grace." if grace else "."),
    ]
    if len(repaid) == 1:
        sentences.append(f"Principal returns in one payment in month {repaid[0].month}"
                         + (", at maturity." if repaid[0].month == months else "."))
    else:
        sentences.append(f"Principal returns in {len(repaid)} equal instalments, "
                         f"from month {repaid[0].month} to month {repaid[-1].month}.")
    if origination:
        sentences.append(f"Origination fee {origination:g}% of principal.")
    if exit_fee:
        sentences.append(f"Exit fee {exit_fee:g}% of principal.")
    if not (origination or exit_fee):
        sentences.append("No fees.")

    out = {
        "total_interest_usd": round(result.total_interest, 2),
        "simple_yield_pct": round(result.total_interest / principal * 100.0, 2),
        "monthly_income_usd": round(result.total_interest / months, 2),
        "moic_estimate": round(result.moic, 3),
        "irr_estimate_pct": None if result.irr_annual_pct is None else round(result.irr_annual_pct, 2),
        "interest_rate_pct": rate,
        "irr_method": "Monthly IRR of the schedule's cash flows, found by bisection and "
                      "annualised as (1 + monthly IRR)^12 - 1.",
        "fees_usd": round(result.fees, 2),
        "inputs": {
            "principal_usd": principal,
            "annual_rate_pct": rate,
            "term_months": months,
            "payment_frequency": payment_frequency or "monthly",
            "annual_noi_usd": annual_noi_usd,
            "origination_fee_pct": origination,
            "exit_fee_pct": exit_fee,
            "interest_grace_months": grace,
            "principal_schedule": kind,
            "principal_grace_months": principal_grace_months,
            "rate_convention": convention,
        },
        "assumptions": " ".join(sentences),
    }
    if annual_noi_usd:
        # An amortising loan services its principal every year; a bullet's is repaid at maturity.
        service = result.total_interest + (
            sum(r.principal_paid for r in rows) if kind == "amortising" else 0.0)
        annual_debt_service = service / (months / 12.0)
        if annual_debt_service:
            out["dscr"] = round(float(annual_noi_usd) / annual_debt_service, 2)
    return out


class ComputeArguments(BaseModel):
    """The calculator's arguments as the tool schema states them. The tool input
    streams unvalidated, so it is checked here before the calculator runs."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    principal_usd: float
    annual_rate_pct: float
    term_months: int
    payment_frequency: Optional[Literal["monthly", "quarterly", "semi-annual", "annual", "bullet"]] = None
    annual_noi_usd: Optional[float] = None
    origination_fee_pct: Optional[float] = None
    exit_fee_pct: Optional[float] = None
    interest_grace_months: Optional[int] = None
    principal_schedule: Optional[Literal["bullet", "amortising"]] = None
    principal_grace_months: Optional[int] = None
    rate_convention: Optional[Literal["nominal", "effective"]] = None


def run_compute_tool(arguments: dict) -> dict:
    """The tool call as the loop runs it: validated, then calculated."""
    try:
        parsed = ComputeArguments.model_validate(arguments)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "input"
        raise ValueError(f"{where}: {first['msg']}") from None
    values = parsed.model_dump()
    return compute_deal_metrics(
        values.pop("principal_usd"), values.pop("annual_rate_pct"), values.pop("term_months"),
        values.pop("payment_frequency"), values.pop("annual_noi_usd"), **values)


COMPUTE_TOOL = {
    "name": "compute_deal_metrics",
    "description": "Compute exact, deterministic metrics for a credit instrument: total interest, "
                   "simple yield, monthly income, MOIC, IRR, and DSCR when a net operating income "
                   "is given. The instrument is modelled month by month on the terms passed: pass "
                   "any fee, interest grace, amortising principal or bullet structure the card or "
                   "the documents state. ALWAYS use this for the numbers; never compute them "
                   "yourself.",
    "eager_input_streaming": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["principal_usd", "annual_rate_pct", "term_months"],
        "properties": {
            "principal_usd": {"type": "number", "description": "Principal in USD."},
            "annual_rate_pct": {"type": "number", "description": "Annual interest rate in percent (e.g. 12 for 12%)."},
            "term_months": {"type": "integer", "description": "Term in months."},
            "payment_frequency": {"type": "string", "enum": ["monthly", "quarterly", "semi-annual", "annual", "bullet"],
                                  "description": "How often interest is paid. bullet: interest and principal are paid once, at maturity."},
            "annual_noi_usd": {"type": "number", "description": "The borrower's annual net operating income or cash flow, for DSCR."},
            "origination_fee_pct": {"type": "number", "description": "Origination fee paid to the lender at closing, in percent of principal."},
            "exit_fee_pct": {"type": "number", "description": "Exit fee paid to the lender at maturity, in percent of principal."},
            "interest_grace_months": {"type": "integer", "description": "Months before the first interest payment. Ignored for a bullet."},
            "principal_schedule": {"type": "string", "enum": ["bullet", "amortising"],
                                   "description": "bullet (default): all principal at maturity. amortising: equal instalments, one per payment period."},
            "principal_grace_months": {"type": "integer", "description": "Amortising only: months before the first principal instalment."},
            "rate_convention": {"type": "string", "enum": ["nominal", "effective"],
                                "description": "nominal (default): the rate divided by 12 each month, simple interest. effective: the compounded annual rate."},
        },
    },
}
