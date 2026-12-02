"""Internal rate of return by bisection, with no dependency.

The bisection runs on a fixed bracket (-99.99% to +1000% a period). Long cash
flow vectors push `(1 + rate) ** i` out of floating point at both ends of that
bracket, so the NPV is worked out in log space there instead of raising.
"""
from __future__ import annotations

import math

# A flow this much smaller than the largest is float residue, never a payment.
# An amortising schedule repaid before maturity leaves a balance of about 1e-11
# on a million that accrues to maturity, and at the bracket's low end that flow
# would outweigh every real payment.
_RESIDUE = 1e-12


def _npv_out_of_range(rate: float, cashflows: list[float]) -> float:
    """The NPV of a long vector at the ends of the bracket.

    Below zero, `(1 + rate) ** i` underflows and the division raises, or two
    terms overflow to opposite infinities and sum to NaN: the sign is then the
    largest term's, found by comparing logarithms. Above zero the power
    overflows: those flows are worth nothing at that rate and count as zero.
    """
    if rate < 0:
        growth = -math.log1p(rate)
        terms = [(math.log(abs(cf)) + i * growth, cf) for i, cf in enumerate(cashflows) if cf]
        return math.copysign(math.inf, max(terms)[1]) if terms else 0.0
    terms = []
    for i, cf in enumerate(cashflows):
        try:
            terms.append(cf / ((1.0 + rate) ** i))
        except OverflowError:
            break
    return sum(terms)


def npv(rate: float, cashflows: list[float]) -> float:
    try:
        value = sum(cf / ((1.0 + rate) ** i) for i, cf in enumerate(cashflows))
    except ArithmeticError:
        return _npv_out_of_range(rate, cashflows)
    return _npv_out_of_range(rate, cashflows) if math.isnan(value) else value


def _without_residue(cashflows: list[float]) -> list[float]:
    floor = max((abs(cf) for cf in cashflows), default=0.0) * _RESIDUE
    if not any(0 < abs(cf) <= floor for cf in cashflows):
        return cashflows
    return [cf if abs(cf) > floor else 0.0 for cf in cashflows]


def irr(cashflows: list[float], lo: float = -0.9999, hi: float = 10.0,
        tol: float = 1e-7, iters: int = 300) -> float | None:
    """The periodic IRR of `cashflows`, or None when the bracket holds no root."""
    cashflows = _without_residue(list(cashflows))
    f_lo, f_hi = npv(lo, cashflows), npv(hi, cashflows)
    if f_lo == 0:
        return lo
    if f_lo * f_hi > 0:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid, cashflows)
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2.0
