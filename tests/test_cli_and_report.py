import json

from conftest import EXAMPLES, good_submit

from deal_analyst import llm
from deal_analyst.cli import main
from deal_analyst.report import to_markdown
from deal_analyst.schema import finalize, validate_submit
from fakes import FakeClient, response, tool


def test_the_analyze_command_writes_the_analysis_and_the_memo(tmp_path, monkeypatch, capsys):
    client = FakeClient([response(tool("submit_financial_analysis", good_submit(), "s1"))])
    monkeypatch.setattr(llm, "make_client", lambda: client)
    out, memo = tmp_path / "a.json", tmp_path / "a.md"
    code = main(["analyze", str(EXAMPLES / "deals" / "quillmere-freight.json"),
                 "--docs", str(EXAMPLES / "documents" / "quillmere-freight"),
                 "--book", str(EXAMPLES / "book.json"),
                 "--mandate", str(EXAMPLES / "mandate.json"),
                 "--model", "claude-sonnet-5-5", "--effort", "medium",
                 "--out", str(out), "--memo", str(memo)])
    assert code == 0
    assert json.loads(out.read_text())["recommendation"]["decision"] == "APPROVE_WITH_CONDITIONS"
    assert memo.read_text().startswith("# Quillmere Freight")
    assert client.requests[0]["model"] == "claude-sonnet-5-5"
    assert client.requests[0]["output_config"] == {"effort": "medium"}
    assert "Decision: APPROVE_WITH_CONDITIONS" in capsys.readouterr().err


def test_the_metrics_command_needs_no_model(capsys):
    assert main(["metrics", "--principal", "1000000", "--rate", "12", "--term", "12",
                 "--frequency", "bullet"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["irr_estimate_pct"] == 12.0


def test_the_memo_reads_the_decision_returns_and_checks():
    model, _ = validate_submit(good_submit())
    analysis = finalize(model, facts={"company_name": "Quillmere Freight"},
                        digest={"files_read": ["term-sheet.md"], "files_skipped": []},
                        served_model="claude-opus-5-5")
    analysis["verification"] = {"issues": [], "unsourced": [], "unsupported_figures": ["22%"],
                                "house_style": []}
    memo = to_markdown(analysis)
    assert memo.startswith("# Quillmere Freight: investment analysis")
    assert "Approve with conditions" in memo and "Modelled IRR" in memo
    assert "Figure not found in any input: 22%" in memo
    assert "\u2014" not in memo
