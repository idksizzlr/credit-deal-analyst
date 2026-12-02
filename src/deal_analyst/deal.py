"""The deal record the analyst is given.

A deal is a JSON file (examples/deals/*.json). Its known fields become the
facts the model reads and may cite as kind `card`; anything else in the file is
refused, so a misspelt field is an error rather than a fact silently lost.

`rate_meaning` says what the record's IRR target is: "debt_interest" (the
coupon the debt pays) or "blended" (the expected return of debt plus an equity
stake or a kicker, which is not an interest rate). Left out, it is
"debt_interest" for a deal typed Debt and unknown for a hybrid or equity deal,
whose IRR target is usually a blended rate.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from deal_analyst.metrics import compute_deal_metrics

BLENDED_TYPES = ("hybrid", "equity")

FACT_FIELDS = (
    "company_name", "stage", "deal_type", "sector", "amount_usd", "irr_target_pct",
    "rate_meaning", "moic_target", "seniority", "payment_frequency", "term_months",
    "collateral", "covenants", "key_terms", "payment_structure", "floating_rate",
    "kicker_terms", "blended_irr_pct", "start_date", "end_date", "description", "notes",
    "origin", "responsible",
)
OTHER_FIELDS = ("activity_log", "adjustments", "documents_folder")

# A credential pasted into a note ("password: hunter2") never reaches a prompt.
_SECRET = re.compile(
    r"(?i)\b(password|passcode|senha|api[ _-]?key|token|secret|pin)\b(\s*[:=]\s*)(\S+)")


def redact_secrets(text: str | None) -> str:
    return _SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}[removed]", text or "")


def load_deal(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = sorted(set(data) - set(FACT_FIELDS) - set(OTHER_FIELDS))
    if unknown:
        raise ValueError(f"Unknown deal fields: {', '.join(unknown)}")
    if not str(data.get("company_name") or "").strip():
        raise ValueError("A deal needs a company_name.")
    return data


def _number(value) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def facts_of(deal: dict) -> dict:
    """The deal record as the analyst reads it."""
    facts = {name: deal.get(name) for name in FACT_FIELDS}
    for key in ("amount_usd", "irr_target_pct", "moic_target", "blended_irr_pct"):
        facts[key] = _number(facts[key])
    if facts["term_months"] is not None:
        facts["term_months"] = int(facts["term_months"])
    if not facts.get("rate_meaning") and facts.get("irr_target_pct"):
        typed = (facts.get("deal_type") or "").strip().lower()
        facts["rate_meaning"] = None if typed in BLENDED_TYPES else "debt_interest"
    return facts


def facts_json(facts: dict) -> str:
    """Sorted, so two runs on the same deal send the same text (and hit the cache)."""
    return json.dumps(facts, sort_keys=True, indent=2, default=str)


def activity_notes(deal: dict, budget: int = 8000) -> str:
    """The deal's activity log within `budget` characters, credentials removed
    BEFORE it is cut, so a trim never keeps half a password. The newest end is kept."""
    text = redact_secrets(deal.get("activity_log"))
    return text[-budget:].lstrip() if len(text) > budget else text


def terms_model(facts: dict) -> dict | None:
    """The metrics the record's own terms give, monthly and at the nominal rate.

    None when the IRR target is a blended rate (it prices no coupon), when the
    record lacks an amount, a rate or a term, or when the calculator refuses them."""
    meaning = facts.get("rate_meaning")
    typed = (facts.get("deal_type") or "").strip().lower()
    if meaning == "blended" or (typed in BLENDED_TYPES and meaning != "debt_interest"):
        return None
    amount, rate, term = facts.get("amount_usd"), facts.get("irr_target_pct"), facts.get("term_months")
    if not (amount and rate and term):
        return None
    metrics = compute_deal_metrics(amount, rate, int(term),
                                   facts.get("payment_frequency") or "monthly",
                                   rate_convention="nominal")
    return None if "error" in metrics else metrics


def why_not_modelled(facts: dict) -> str:
    meaning = facts.get("rate_meaning")
    typed = (facts.get("deal_type") or "").strip()
    if meaning == "blended":
        return "the record's IRR target is a blended IRR, not an interest rate"
    if typed.lower() in BLENDED_TYPES and meaning != "debt_interest":
        return (f"on a {typed} deal the IRR target may be a blended IRR, and nothing says it is "
                "the debt's interest")
    missing = [label for key, label in (("amount_usd", "amount"), ("irr_target_pct", "IRR target"),
                                        ("term_months", "term")) if not facts.get(key)]
    if missing:
        return "the record states no " + (missing[0] if len(missing) == 1 else
                                          f"{', '.join(missing[:-1])} or {missing[-1]}")
    return "the calculator refused the record's terms"


def adjustments_text(deal: dict) -> str:
    """Corrections and assumptions a reviewer added after an earlier run."""
    adjustments = deal.get("adjustments")
    if not isinstance(adjustments, dict):
        return ""
    parts = []
    for key, title in (("corrections", "Reviewer corrections (apply as labelled adjustments, "
                                        "keep the source data visible)"),
                       ("assumptions", "Reviewer-confirmed assumptions"),
                       ("key_decisions", "Earlier conclusions to build on")):
        items = [str(i) for i in adjustments.get(key) or [] if str(i).strip()]
        if items:
            parts.append(f"{title}:\n" + "\n".join(f"- {i}" for i in items))
    if not parts:
        return ""
    return ("ADJUSTMENTS FROM AN EARLIER REVIEW. The documents and the record are authoritative "
            "for raw numbers; apply these as clearly labelled assumptions.\n\n" + "\n\n".join(parts))
