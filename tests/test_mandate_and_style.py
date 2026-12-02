import json

import pytest

from deal_analyst.mandate import DEFAULT_MANDATE, Mandate, instrument_hurdle, load_mandate, system_prompt
from deal_analyst.style import HouseStyle


@pytest.mark.parametrize("seniority,hurdle", [
    ("Senior secured", 11.0), ("Mezzanine", 16.0), ("Senior subordinated", 16.0),
    ("non-senior", 13.0), (None, 13.0),
])
def test_the_hurdle_follows_the_instrument(seniority, hurdle):
    assert instrument_hurdle(DEFAULT_MANDATE, "Debt", seniority) == hurdle


def test_the_prompt_states_the_mandate_it_is_built_from():
    mandate = Mandate(company_name="Acme Lending", return_floor_pct=9.5, approve_hurdle_pct=14.25)
    prompt = system_prompt(mandate)
    assert "Acme Lending" in prompt and "9.5%" in prompt and "14.25%" in prompt
    assert "\u2014" not in prompt


def test_the_prompt_says_company_only_when_asked():
    assert "never a fund" in system_prompt(Mandate(not_a_fund=True))
    assert "never a fund" not in system_prompt(Mandate(not_a_fund=False))


def test_a_mandate_file_with_a_misspelt_key_is_refused(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"approve_hurdel_pct": 12}))
    with pytest.raises(ValueError, match="approve_hurdel_pct"):
        load_mandate(path)


def test_the_example_mandate_loads(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    mandate = load_mandate(root / "examples" / "mandate.json")
    assert mandate.preferred_sectors[0] == "Logistics and distribution"


def test_style_flags_an_em_dash_and_the_lender_called_a_fund():
    style = HouseStyle("Example Credit Company")
    assert style.violations("Rates rose \u2014 sharply.") == ["em_dash"]
    assert style.violations("Example Credit's fund would hold it.") == ["called_a_fund"]
    assert style.violations("Our fund-level view.") == ["called_a_fund"]


def test_style_leaves_money_and_outside_funds_alone():
    style = HouseStyle("Example Credit Company")
    for text in ("The use of funds is stated.", "A credit fund is the co-lender.",
                 "Fund-raising closed in May.", "Rates of 12\u201318% are typical."):
        assert style.violations(text) == [], text


def test_style_rewrites_into_house_form():
    style = HouseStyle("Example Credit Company")
    assert style.enforce("Margins held \u2014 barely.") == "Margins held, barely."
    assert style.enforce("our fund lends") == "our company lends"


def test_style_without_the_fund_rule_flags_only_dashes():
    style = HouseStyle("Example Credit Company", not_a_fund=False)
    assert style.violations("our fund lends") == []
