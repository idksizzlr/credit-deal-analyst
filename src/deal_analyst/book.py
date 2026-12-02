"""The lender's own book, as the comparables for a deal under analysis.

The book is a JSON file (examples/book.json):

    {
      "positions": [{"company", "sector", "deal_type", "debt_interest_pct",
                     "blended_irr_pct", "upside_kind", "outstanding_usd",
                     "payment_status"}],
      "passed":    [{"company", "sector", "deal_type", "amount_usd", "irr_target_pct"}],
      "pipeline":  [{"company", "sector", "deal_type", "amount_usd", "irr_target_pct"}]
    }

Only the fields listed reach the model, whatever else a row carries, so no
earlier analysis or memo of any deal leaks into a new one.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, ValidationError

TARGETS_NOTE = "targets, not outcomes"
UNKNOWN_SECTOR = "Unknown"


def _finite(value) -> float | None:
    if value is None or isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive(value) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def _text(value) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


class Book:
    def __init__(self, positions: list[dict] | None = None, passed: list[dict] | None = None,
                 pipeline: list[dict] | None = None):
        self.positions = [p for p in positions or [] if isinstance(p, dict)]
        self.passed = [p for p in passed or [] if isinstance(p, dict)]
        self.pipeline = [p for p in pipeline or [] if isinstance(p, dict)]

    @classmethod
    def load(cls, path: str | Path) -> "Book":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data.get("positions"), data.get("passed"), data.get("pipeline"))

    def companies(self) -> list[str]:
        rows = self.positions + self.passed + self.pipeline
        return [name for name in (_text(r.get("company")) for r in rows) if name]


def _score(sector, deal_type, amount, row_sector, row_type, row_amount) -> int:
    """Sector +2, type +1, size within 0.5-2x of the amount +1."""
    score = 0
    if sector and row_sector and row_sector.casefold() == sector.casefold():
        score += 2
    if deal_type and row_type and row_type.casefold() == deal_type.casefold():
        score += 1
    if amount and row_amount and 0.5 <= row_amount / amount <= 2.0:
        score += 1
    return score


def _ranked(rows: list[tuple[int, float, dict]]) -> list[dict]:
    """By score, then by the second key, both descending; ties keep the order given."""
    return [row for _, _, row in sorted(rows, key=lambda t: (-t[0], -t[1]))]


def _share(part: float, whole: float) -> float:
    return round(part / whole, 6)


def _concentration(book: list[dict], sector: str | None, amount: float | None) -> dict | None:
    """What the deal would do to the book, by outstanding exposure.

    A position with no figure, or a negative one, counts as nothing outstanding.
    A position with no sector, and a deal asked about with none, count under
    "Unknown"."""
    if amount is None:
        return None
    sizes = [max(0.0, row["outstanding_usd"] or 0.0) for row in book]
    total = sum(sizes)
    after = total + amount

    by_sector: dict[str, list] = {}
    for row, size in zip(book, sizes):
        label = row["sector"] or UNKNOWN_SECTOR
        by_sector.setdefault(label.casefold(), [label, 0.0])[1] += size
    label = sector or UNKNOWN_SECTOR
    key = label.casefold()
    in_sector = by_sector[key][1] if key in by_sector else 0.0
    others = [size for k, (_, size) in by_sector.items() if k != key]

    largest_position = largest_sector = None
    if total > 0:
        i = max(range(len(sizes)), key=sizes.__getitem__)
        largest_position = {"company": book[i]["company"],
                            "share_before": _share(sizes[i], total),
                            "share_after": _share(sizes[i], after)}
        top_label, top_size = max(by_sector.values(), key=lambda entry: entry[1])
        largest_sector = {"sector": top_label, "share": _share(top_size, total)}

    return {
        "deal_share_after": _share(amount, after),
        "largest_position": largest_position,
        "would_be_largest": amount > max(sizes, default=0.0),
        "sector": label,
        "sector_share_before": _share(in_sector, total) if total > 0 else None,
        "sector_share_after": _share(in_sector + amount, after),
        "largest_sector_before": largest_sector,
        "sector_would_be_largest": all(in_sector + amount > size for size in others),
    }


def _position_row(position: dict, whole: float) -> dict:
    outstanding = _finite(position.get("outstanding_usd"))
    size = max(0.0, outstanding or 0.0)
    return {
        "company": _text(position.get("company")),
        "deal_type": _text(position.get("deal_type")),
        "sector": _text(position.get("sector")),
        "payment_status": _text(position.get("payment_status")),
        "debt_interest_pct": _finite(position.get("debt_interest_pct")),
        "blended_irr_pct": _finite(position.get("blended_irr_pct")),
        "upside_kind": _text(position.get("upside_kind")),
        "outstanding_usd": outstanding,
        "pct_portfolio": _share(size, whole) if whole > 0 else None,
    }


def _card_row(card: dict) -> dict:
    return {
        "company": _text(card.get("company")),
        "sector": _text(card.get("sector")),
        "deal_type": _text(card.get("deal_type")),
        "amount_usd": _positive(card.get("amount_usd")),
        "irr_target_pct": _positive(card.get("irr_target_pct")),
    }


def portfolio_comparables(book: Book, sector: str | None = None, deal_type: str | None = None,
                          amount_usd: float | None = None, limit: int | None = 5,
                          exclude_company: str | None = None) -> dict:
    """The book as the comparables for a deal under analysis.

    `book`: every position, the deal itself left out, ranked by the score (sector
    +2, type +1, size within 0.5-2x +1) then by outstanding, each with its share
    of the whole book (the deal's own position included when it is already
    held). `passed` and `pipeline_targets`: at most `limit` each, by the same
    score. `concentration`: what adding `amount_usd` would do to the book
    without this deal (None without a positive amount)."""
    sector = _text(sector)
    deal_type = _text(deal_type)
    amount = _positive(amount_usd)
    try:
        count = max(1, int(limit or 5))
    except (TypeError, ValueError, OverflowError):
        count = 5
    exclude = (_text(exclude_company) or "").casefold()

    whole = sum(max(0.0, _finite(p.get("outstanding_usd")) or 0.0) for p in book.positions)
    rows = []
    for position in book.positions:
        row = _position_row(position, whole)
        if exclude and (row["company"] or "").casefold() == exclude:
            continue
        size = max(0.0, row["outstanding_usd"] or 0.0)
        rows.append((_score(sector, deal_type, amount, row["sector"], row["deal_type"], size),
                     size, row))
    ranked = _ranked(rows)

    def cards(source: list[dict]) -> list[dict]:
        scored = []
        for card in source:
            row = _card_row(card)
            if exclude and (row["company"] or "").casefold() == exclude:
                continue
            scored.append((_score(sector, deal_type, amount, row["sector"], row["deal_type"],
                                  row["amount_usd"]), 0.0, row))
        return _ranked(scored)[:count]

    return {
        "book": ranked,
        "passed": cards(book.passed),
        "pipeline_targets": {"note": TARGETS_NOTE, "deals": cards(book.pipeline)},
        "concentration": _concentration(ranked, sector, amount),
    }


class ComparablesArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sector: Optional[str] = None
    deal_type: Optional[str] = None
    amount_usd: Optional[float] = None
    limit: Optional[int] = None


def run_comparables_tool(book: Book, arguments: dict, exclude_company: str | None) -> dict:
    """The tool call as the loop runs it: validated, then answered from the book.
    The deal under analysis is always left out, whatever the model sent."""
    try:
        parsed = ComparablesArguments.model_validate(arguments)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "input"
        raise ValueError(f"{where}: {first['msg']}") from None
    return portfolio_comparables(book, **parsed.model_dump(), exclude_company=exclude_company)
