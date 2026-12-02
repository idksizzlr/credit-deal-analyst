import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


@pytest.fixture
def book():
    from deal_analyst.book import Book

    return Book.load(EXAMPLES / "book.json")


@pytest.fixture
def deal():
    data = json.loads((EXAMPLES / "deals" / "quillmere-freight.json").read_text(encoding="utf-8"))
    data["documents_folder"] = str(EXAMPLES / "documents" / "quillmere-freight")
    return data


def good_submit(**overrides):
    submit = {
        "metrics_inputs": {
            "principal_usd": 2500000, "annual_rate_pct": 13.5, "term_months": 36,
            "payment_frequency": "quarterly", "annual_noi_usd": 1510000,
            "origination_fee_pct": 2, "exit_fee_pct": None, "interest_grace_months": None,
            "principal_grace_months": None, "principal_schedule": "amortising",
            "rate_convention": "nominal", "rate_source": "documents",
        },
        "target_financials": None,
        "capital_stack": None,
        "returns_by_leg": None,
        "exit_sensitivity": None,
        "risk_assessment": [{
            "category": "Concentration",
            "level": "MEDIUM",
            "description": "The largest customer is 34% of revenue.",
            "mitigation": "The term sheet sets a 1.35x DSCR covenant.",
            "evidence": [{"kind": "document", "ref": "financial-summary.md"}],
        }],
        "market_comparison": {
            "summary": "The 13.5% rate sits between the book's logistics position at 13% and its "
                       "healthcare position at 14%.",
            "benchmark_context": "The documents are silent on market benchmarks.",
            "competitive_landscape": "The documents are silent on competitors.",
            "sector_outlook": "The documents are silent on the sector's outlook.",
            "evidence": [{"kind": "portfolio", "ref": "Pellham Cold Storage"}],
        },
        "key_points_detail": [{"text": "Senior secured with a first lien on the fleet.",
                               "evidence": [{"kind": "card", "ref": "collateral"}]}],
        "recommendation": {
            "decision": "APPROVE_WITH_CONDITIONS",
            "reasoning": "The modelled IRR clears the senior secured hurdle.",
            "conditions": ["Cap the facility so logistics stays below the largest sector, or size it down."],
            "would_change": ["Loss of the largest customer."],
            "evidence": [{"kind": "tool", "ref": "compute_deal_metrics"}],
        },
    }
    submit.update(overrides)
    return submit
