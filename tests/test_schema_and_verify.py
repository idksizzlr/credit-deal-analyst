from conftest import good_submit

from deal_analyst.mandate import DEFAULT_MANDATE
from deal_analyst.schema import finalize, validate_submit
from deal_analyst.verify import received_context, verify_analysis


def test_a_complete_submit_is_accepted():
    model, reason = validate_submit(good_submit())
    assert reason is None and model.recommendation.decision == "APPROVE_WITH_CONDITIONS"


def test_an_absent_nullable_key_reads_as_null_and_a_whole_float_as_an_integer():
    submit = good_submit()
    del submit["capital_stack"]
    submit["metrics_inputs"]["term_months"] = 36.0
    model, reason = validate_submit(submit)
    assert reason is None and model.capital_stack is None and model.metrics_inputs.term_months == 36


def test_a_metric_written_by_the_model_is_refused():
    model, reason = validate_submit(good_submit(metrics={"irr_estimate_pct": 40}))
    assert model is None and reason.startswith("metrics")


def test_conditional_approval_needs_a_condition():
    submit = good_submit()
    submit["recommendation"]["conditions"] = ["  "]
    assert validate_submit(submit) == (None, "APPROVE_WITH_CONDITIONS needs at least one condition.")


def test_no_terms_only_with_needs_more_info():
    assert validate_submit(good_submit(metrics_inputs=None))[1] == \
        "metrics_inputs is null outside NEEDS_MORE_INFO."


def test_terms_the_calculator_refuses_are_refused():
    submit = good_submit()
    submit["metrics_inputs"]["term_months"] = 0
    assert "above zero" in validate_submit(submit)[1]


def _verified(submit, **received):
    model, reason = validate_submit(submit)
    assert reason is None, reason
    analysis = finalize(model, facts={"collateral": "fleet", "deal_type": "Debt",
                                      "seniority": received.pop("seniority", "Senior secured")},
                        digest={"text": "", "files_read": ["financial-summary.md"]},
                        served_model="claude-opus-5-5")
    context = received_context(
        facts=analysis["deal_facts"], digest=analysis["documents"],
        tool_calls=received.pop("tool_calls", [("compute_deal_metrics", {}, {"x": 1})]),
        book_companies=["Pellham Cold Storage"],
        extra_texts=received.pop("texts", ["13.5% 13% 14% 34% 1.35x"]))
    context.update(received)
    return verify_analysis(analysis, context, DEFAULT_MANDATE)


def test_the_server_writes_the_metrics_from_the_stated_terms():
    out = _verified(good_submit())
    assert out["metrics"]["irr_estimate_pct"] > 15
    assert out["metrics"]["inputs"]["principal_schedule"] == "amortising"


def test_evidence_that_resolves_to_nothing_is_dropped():
    submit = good_submit()
    submit["key_points_detail"][0]["evidence"] = [{"kind": "document", "ref": "invented.pdf"}]
    out = _verified(submit)
    assert out["verification"]["unsourced"] == ["key_points_detail[0]"]
    assert out["verification"]["dropped_refs"] == 1


def test_an_approval_below_the_hurdle_is_flagged():
    submit = good_submit()
    submit["recommendation"]["decision"] = "APPROVE"
    submit["metrics_inputs"]["annual_rate_pct"] = 9
    submit["metrics_inputs"]["origination_fee_pct"] = None
    codes = [i["code"] for i in _verified(submit, seniority="")["verification"]["issues"]]
    assert "approve_below_hurdle" in codes and "below_floor" in codes


def test_a_figure_found_in_no_input_is_listed():
    submit = good_submit()
    submit["market_comparison"]["summary"] = "Peers lend at 31% on similar fleets."
    assert "31%" in _verified(submit)["verification"]["unsupported_figures"]


def test_concentration_must_be_addressed_when_the_sector_would_lead():
    submit = good_submit()
    submit["risk_assessment"][0]["category"] = "Customer"
    submit["recommendation"]["conditions"] = ["Receive the appraisal."]
    out = _verified(submit, concentration={"would_be_largest": False,
                                           "sector_would_be_largest": True})
    assert [i["code"] for i in out["verification"]["issues"]] == ["concentration_unaddressed"]


def test_the_verifier_never_changes_the_callers_analysis():
    model, _ = validate_submit(good_submit())
    analysis = finalize(model, facts={}, digest={}, served_model=None)
    analysis["key_points_detail"][0]["evidence"] = [{"kind": "card", "ref": "nothing"}]
    verify_analysis(analysis, {}, DEFAULT_MANDATE)
    assert analysis["key_points_detail"][0]["evidence"] == [{"kind": "card", "ref": "nothing"}]
    assert "verification" not in analysis


def test_house_style_is_checked_in_the_prose():
    submit = good_submit()
    submit["recommendation"]["reasoning"] = "Strong cover \u2014 and a first lien."
    assert _verified(submit)["verification"]["house_style"] == ["em dash in recommendation.reasoning"]
