import pytest

from deal_analyst.metrics import MAX_TERM_MONTHS, compute_deal_metrics, run_compute_tool
from deal_analyst.schedule import DebtTerms, returns, schedule


def test_a_bullet_pays_its_interest_once_and_returns_the_rate():
    out = compute_deal_metrics(1_000_000, 12, 12, "bullet")
    assert out["total_interest_usd"] == 120_000
    assert out["irr_estimate_pct"] == pytest.approx(12.0, abs=0.01)
    assert out["moic_estimate"] == 1.12
    assert "once, at maturity" in out["assumptions"]


def test_monthly_interest_compounds_into_the_annual_irr():
    out = compute_deal_metrics(1_000_000, 12, 12, "monthly")
    assert out["total_interest_usd"] == 120_000
    assert out["irr_estimate_pct"] == pytest.approx(12.68, abs=0.01)


def test_an_origination_fee_lifts_the_irr_above_the_coupon():
    plain = compute_deal_metrics(600_000, 12, 12, "monthly")
    with_fee = compute_deal_metrics(600_000, 12, 12, "monthly", origination_fee_pct=2)
    assert with_fee["fees_usd"] == 12_000
    assert with_fee["irr_estimate_pct"] > plain["irr_estimate_pct"] + 1.5


def test_amortising_principal_comes_back_in_equal_instalments():
    out = compute_deal_metrics(1_200_000, 12, 12, "quarterly", principal_schedule="amortising")
    assert "4 equal instalments" in out["assumptions"]
    # Less principal outstanding means less interest than the bullet.
    assert out["total_interest_usd"] < 144_000


def test_the_effective_convention_compounds_to_exactly_the_annual_rate():
    rows = schedule(DebtTerms(principal=1_000_000, annual_rate=0.12, duration_months=12,
                              interest_frequency_months=12, interest_grace_months=12,
                              rate_convention="effective"))
    assert returns(rows).total_interest == pytest.approx(120_000, rel=1e-9)


def test_dscr_uses_the_net_operating_income():
    out = compute_deal_metrics(1_000_000, 12, 12, "monthly", 240_000)
    assert out["dscr"] == 2.0


@pytest.mark.parametrize("principal,term", [(0, 12), (1000, 0), (-5, 12)])
def test_terms_it_cannot_model_are_refused_not_raised(principal, term):
    assert "error" in compute_deal_metrics(principal, 10, term)


def test_a_term_the_model_invents_is_refused_before_anything_is_built():
    assert "error" in compute_deal_metrics(1_000, 10, MAX_TERM_MONTHS + 1)


def test_the_tool_validates_its_input_before_running():
    with pytest.raises(ValueError, match="term_months"):
        run_compute_tool({"principal_usd": 1000, "annual_rate_pct": 10, "term_months": "soon"})
    with pytest.raises(ValueError):
        run_compute_tool({"principal_usd": 1000, "annual_rate_pct": 10, "term_months": 12,
                          "surprise": 1})
    assert "irr_estimate_pct" in run_compute_tool(
        {"principal_usd": 1000, "annual_rate_pct": 10, "term_months": 12})


def test_a_long_amortising_loan_still_has_an_irr():
    out = compute_deal_metrics(1_000_000, 14, 120, "monthly", principal_schedule="amortising")
    assert out["irr_estimate_pct"] is not None
