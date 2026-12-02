"""A loan month by month.

Interest accrues each month and is paid from the grace month on, every
`interest_frequency_months`, for what accrued since the previous payment.
Principal comes back at maturity (bullet) or in INT((duration - grace) /
frequency) + 1 equal instalments (amortising). Under the effective convention
unpaid interest joins the balance and compounds to exactly the stated annual
rate; under the nominal one the rate is r/12 on the principal outstanding and
deferred interest stays simple. Every figure is from the lender's side and
positive: `deployed` is cash out, the rest is cash in (`fee` is income).

Interest still accrued at maturity is paid then, so a payment calendar that
misses the last month, or a grace at or past the term, never leaves interest
that is owed out of the lender's cash.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from deal_analyst.irr import irr


@dataclass(frozen=True)
class DebtTerms:
    principal: float
    annual_rate: float
    duration_months: int
    interest_frequency_months: int = 1
    interest_grace_months: int = 0
    principal_schedule: Literal["bullet", "amortising"] = "bullet"
    principal_frequency_months: int | None = None
    principal_grace_months: int | None = None
    origination_fee: float = 0.0
    exit_fee: float = 0.0
    rate_convention: Literal["nominal", "effective"] = "nominal"
    tranches: int = 1
    months_between_tranches: int = 1


@dataclass(frozen=True)
class Row:
    month: int
    deployed: float
    accrued: float
    interest_paid: float
    principal_paid: float
    fee: float


@dataclass(frozen=True)
class Returns:
    irr_annual_pct: float | None
    moic: float
    total_interest: float
    fees: float


def _monthly_rate(terms: DebtTerms) -> float:
    if terms.rate_convention == "effective":
        return (1 + terms.annual_rate) ** (1 / 12) - 1
    return terms.annual_rate / 12


def _instalments(terms: DebtTerms, duration: int, interest_frequency: int) -> dict[int, float]:
    if terms.principal_schedule != "amortising":
        return {duration: terms.principal}
    frequency = max(1, terms.principal_frequency_months or interest_frequency)
    # A grace of zero or none puts the first instalment a period after deployment, never at it.
    grace = min(terms.principal_grace_months or frequency, duration)
    count = (duration - grace) // frequency + 1
    return {grace + k * frequency: terms.principal / count for k in range(count)}


def schedule(terms: DebtTerms) -> list[Row]:
    duration = max(0, int(terms.duration_months))
    monthly = _monthly_rate(terms)
    effective = terms.rate_convention == "effective"
    frequency = max(1, int(terms.interest_frequency_months))
    grace = min(max(0, int(terms.interest_grace_months)), duration)
    tranches = max(1, int(terms.tranches))
    between = max(1, int(terms.months_between_tranches))
    instalments = _instalments(terms, duration, frequency)

    rows: list[Row] = []
    balance = 0.0
    unpaid = 0.0
    for month in range(duration + 1):
        deployed = (terms.principal / tranches
                    if month % between == 0 and month // between < tranches else 0.0)
        accrued = (balance if effective else balance - unpaid) * monthly
        unpaid += accrued
        due = (month >= grace and (month - grace) % frequency == 0) or month == duration
        interest_paid = unpaid if due else 0.0
        principal_paid = instalments.get(month, 0.0)
        fee = 0.0
        if month == 0:
            fee += terms.principal * terms.origination_fee
        if month == duration:
            fee += terms.principal * terms.exit_fee
        rows.append(Row(month, deployed, accrued, interest_paid, principal_paid, fee))
        balance += deployed + accrued - interest_paid - principal_paid
        unpaid -= interest_paid
    return rows


def returns(rows: list[Row]) -> Returns:
    deployed = sum(r.deployed for r in rows)
    total_interest = sum(r.interest_paid for r in rows)
    fees = sum(r.fee for r in rows)
    back = sum(r.principal_paid for r in rows) + total_interest + fees
    moic = back / deployed if deployed else 0.0

    cash = [0.0] * (max((r.month for r in rows), default=-1) + 1)
    for r in rows:
        cash[r.month] += -r.deployed + r.interest_paid + r.principal_paid + r.fee

    irr_annual_pct = None
    if any(c < 0 for c in cash) and any(c > 0 for c in cash):
        monthly = irr(cash)
        if monthly is not None:
            irr_annual_pct = ((1 + monthly) ** 12 - 1) * 100
    return Returns(irr_annual_pct, moic, total_interest, fees)
