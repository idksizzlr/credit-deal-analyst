import json

import pytest
from conftest import good_submit

from deal_analyst import llm
from deal_analyst.analyst import AnalysisFailed, analyze
from deal_analyst.llm import ModelSettings
from fakes import FakeClient, fallback, response, text, thinking, tool

COMPUTE = {"principal_usd": 2500000, "annual_rate_pct": 13.5, "term_months": 36,
           "payment_frequency": "quarterly", "origination_fee_pct": 2,
           "principal_schedule": "amortising"}
COMPARABLES = {"sector": "Logistics and distribution", "deal_type": "Debt", "amount_usd": 2500000}


def _tools_turn():
    return response(thinking(), tool("compute_deal_metrics", COMPUTE, "t1"),
                    tool("portfolio_comparables", COMPARABLES, "t2"))


def _submit_turn(submit=None):
    return response(thinking(), tool("submit_financial_analysis", submit or good_submit(), "s1"))


def _run(deal, book, turns, **settings):
    client = FakeClient(turns)
    steps = []
    out = analyze(deal, book=book, client=client, settings=ModelSettings(**settings),
                  on_step=steps.append)
    return out, client, steps


def test_a_full_run_models_compares_submits_and_checks(deal, book):
    out, client, steps = _run(deal, book, [_tools_turn(), _submit_turn()])
    assert steps == ["documents", "terms", "analysis", "writing", "checking"]
    assert out["recommendation"]["decision"] == "APPROVE_WITH_CONDITIONS"
    assert out["metrics"]["irr_estimate_pct"] > 15
    assert out["documents"]["files_read"] == ["company-overview.txt", "financial-summary.md",
                                              "term-sheet.md"]
    assert out["verification"]["issues"] == []
    assert out["verification"]["unsourced"] == []


def test_the_history_is_only_ever_appended_to(deal, book):
    _, client, _ = _run(deal, book, [_tools_turn(), _submit_turn()])
    first, second = client.requests
    assert second["system"] == first["system"] and second["tools"] == first["tools"]
    assert second["messages"][:len(first["messages"])] == first["messages"]
    results = second["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert not any(r.get("is_error") for r in results)
    assert second["messages"][-2]["content"][0].type == "thinking"


def test_the_request_shape(deal, book):
    _, client, _ = _run(deal, book, [_submit_turn()])
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["tool_choice"] == {"type": "auto"}
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "high"}
    assert request["fallbacks"] == "default" and request["betas"] == [llm.FALLBACK_BETA]
    assert all(t["eager_input_streaming"] for t in request["tools"])
    assert "temperature" not in request and "top_p" not in request


def test_a_model_without_server_fallbacks_is_sent_none(deal, book):
    _, client, _ = _run(deal, book, [_submit_turn()], analyst_model="claude-haiku-5-5")
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


def test_the_deal_block_carries_the_record_and_never_a_secret(deal, book):
    deal["activity_log"] = "Call notes. data room password: hunter2"
    _, client, _ = _run(deal, book, [_submit_turn()])
    block = client.requests[0]["messages"][0]["content"][0]["text"]
    assert "hunter2" not in block and "[removed]" in block
    assert "Quillmere Freight" in block and "Files read:" in block


def test_a_turn_without_a_tool_call_is_nudged(deal, book):
    out, client, _ = _run(deal, book, [response(text("Here is my view."), stop="end_turn"),
                                       _submit_turn()])
    assert out["recommendation"]["decision"] == "APPROVE_WITH_CONDITIONS"
    assert "submit_financial_analysis" in client.requests[1]["messages"][-1]["content"][0]["text"]


def test_a_refused_submit_is_answered_with_the_reason_and_fixed(deal, book):
    bad = good_submit()
    bad["recommendation"]["conditions"] = []
    out, client, _ = _run(deal, book, [_submit_turn(bad), _submit_turn()])
    error = client.requests[1]["messages"][-1]["content"][0]
    assert error["is_error"] and "needs at least one condition" in error["content"]
    assert out["recommendation"]["conditions"]


def test_two_refused_submits_fail_the_run(deal, book):
    bad = good_submit(metrics_inputs=None)
    with pytest.raises(AnalysisFailed) as failed:
        _run(deal, book, [_submit_turn(bad), _submit_turn(bad)])
    assert failed.value.kind == "invalid_submit"


def test_a_cut_off_turn_is_thrown_away_and_sent_again_with_more_room(deal, book):
    cut = response(tool("submit_financial_analysis", {"risk_assessment": []}, "x"), stop="max_tokens")
    out, client, _ = _run(deal, book, [cut, _submit_turn()])
    assert [r["max_tokens"] for r in client.requests] == [64000, 128000]
    assert client.requests[1]["messages"] == client.requests[0]["messages"]
    assert out["recommendation"]["decision"] == "APPROVE_WITH_CONDITIONS"


def test_two_cut_offs_fail_the_run(deal, book):
    cut = response(text("..."), stop="max_tokens")
    with pytest.raises(AnalysisFailed) as failed:
        _run(deal, book, [cut, cut])
    assert failed.value.kind == "truncated"


def test_a_refusal_fails_the_run_and_names_the_category(deal, book):
    with pytest.raises(AnalysisFailed) as failed:
        _run(deal, book, [response(stop="refusal", category="cyber")])
    assert failed.value.kind == "refused" and "cyber" in str(failed.value)


def test_a_tool_that_fails_is_answered_as_an_error_and_the_run_goes_on(deal, book):
    broken = response(tool("compute_deal_metrics", {"principal_usd": "a lot"}, "t1"))
    out, client, _ = _run(deal, book, [broken, _submit_turn()])
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "principal_usd" in result["content"]
    assert out["recommendation"]


def test_the_comparables_never_include_the_deal_itself(deal, book):
    book.positions.append({"company": "Quillmere Freight", "outstanding_usd": 9_000_000})
    _, client, _ = _run(deal, book, [_tools_turn(), _submit_turn()])
    answer = json.loads(client.requests[1]["messages"][-1]["content"][1]["content"])
    assert "Quillmere Freight" not in [row["company"] for row in answer["book"]]


def test_after_a_fallback_only_the_serving_models_calls_run(deal, book):
    turn = response(thinking("declined"), tool("compute_deal_metrics", COMPUTE, "old"),
                    fallback("claude-opus-5-5", "claude-opus-4-8"), thinking(),
                    tool("portfolio_comparables", COMPARABLES, "new"))
    _, client, _ = _run(deal, book, [turn, _submit_turn()])
    echoed = client.requests[1]["messages"][-2]["content"]
    assert [b.type for b in echoed] == ["fallback", "thinking", "tool_use"]
    assert [r["tool_use_id"] for r in client.requests[1]["messages"][-1]["content"]] == ["new"]


def test_an_unparseable_tool_input_is_sent_again_once(deal, book):
    out, client, _ = _run(deal, book, [ValueError("bad json"), _submit_turn()])
    assert len(client.requests) == 2 and out["recommendation"]
