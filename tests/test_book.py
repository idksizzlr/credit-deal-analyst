import pytest

from deal_analyst.book import Book, portfolio_comparables, run_comparables_tool


def test_the_closest_position_ranks_first(book):
    out = portfolio_comparables(book, "Logistics and distribution", "Debt", 2_500_000)
    assert out["book"][0]["company"] == "Pellham Cold Storage"
    assert out["pipeline_targets"]["note"] == "targets, not outcomes"


def test_shares_are_of_the_whole_book(book):
    out = portfolio_comparables(book, "Logistics and distribution", "Debt", 2_500_000)
    total = sum(row["pct_portfolio"] for row in out["book"])
    assert total == pytest.approx(1.0, abs=1e-5)


def test_the_deal_would_make_its_sector_the_largest(book):
    concentration = portfolio_comparables(book, "Logistics and distribution", "Debt",
                                          2_500_000)["concentration"]
    assert concentration["sector_would_be_largest"] is True
    assert concentration["would_be_largest"] is False
    assert concentration["largest_position"]["company"] == "Vantrell Clinics"


def test_the_deal_under_analysis_is_never_its_own_comparable(book):
    out = run_comparables_tool(book, {"sector": "Healthcare services"},
                               exclude_company="vantrell clinics")
    assert "Vantrell Clinics" not in [row["company"] for row in out["book"]]


def test_no_amount_means_no_concentration(book):
    assert portfolio_comparables(book, "Logistics and distribution")["concentration"] is None


def test_only_the_listed_fields_reach_the_model():
    book = Book([{"company": "A", "outstanding_usd": 10, "memo": "confidential notes"}])
    row = portfolio_comparables(book)["book"][0]
    assert "memo" not in row


def test_the_tool_refuses_an_argument_outside_its_schema(book):
    with pytest.raises(ValueError):
        run_comparables_tool(book, {"sector": "x", "include_memos": True}, exclude_company=None)
