"""deal-analyst: analyse a deal from the command line.

    deal-analyst analyze examples/deals/quillmere-freight.json \\
        --docs examples/documents/quillmere-freight \\
        --book examples/book.json --mandate examples/mandate.json \\
        --out analysis.json --memo analysis.md

    deal-analyst metrics --principal 2500000 --rate 13.5 --term 36 --frequency quarterly
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deal_analyst.analyst import AnalysisFailed, analyze
from deal_analyst.book import Book
from deal_analyst.deal import load_deal
from deal_analyst.llm import ModelSettings
from deal_analyst.mandate import DEFAULT_MANDATE, load_mandate
from deal_analyst.metrics import compute_deal_metrics
from deal_analyst.report import to_markdown

STEP_WORDS = {
    "documents": "Reading the documents",
    "terms": "Modelling the record's terms",
    "analysis": "Analysing",
    "writing": "Writing the analysis",
    "checking": "Checking it against what was read",
}


def _analyze(args) -> int:
    deal = load_deal(args.deal)
    book = Book.load(args.book) if args.book else Book()
    mandate = load_mandate(args.mandate) if args.mandate else DEFAULT_MANDATE
    settings = ModelSettings.from_env(analyst_model=args.model, reader_model=args.reader_model,
                                      effort=args.effort, fallbacks=not args.no_fallbacks)
    try:
        analysis = analyze(deal, documents_folder=args.docs, book=book, mandate=mandate,
                           settings=settings,
                           on_step=lambda s: print(f"{STEP_WORDS.get(s, s)}...", file=sys.stderr))
    except AnalysisFailed as exc:
        print(f"The analysis failed: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(analysis, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    if args.memo:
        Path(args.memo).write_text(to_markdown(analysis), encoding="utf-8")
    rec = analysis.get("recommendation") or {}
    irr = (analysis.get("metrics") or {}).get("irr_estimate_pct")
    issues = len((analysis.get("verification") or {}).get("issues") or [])
    print(f"Decision: {rec.get('decision')}, modelled IRR {irr}%, {issues} check issue(s).",
          file=sys.stderr)
    return 0


def _metrics(args) -> int:
    out = compute_deal_metrics(args.principal, args.rate, args.term, args.frequency,
                               args.noi, origination_fee_pct=args.origination_fee,
                               exit_fee_pct=args.exit_fee, interest_grace_months=args.grace,
                               principal_schedule=args.schedule, rate_convention=args.convention)
    print(json.dumps(out, indent=2))
    return 1 if "error" in out else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deal-analyst",
                                     description="An AI credit analyst for private lending deals.")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="Analyse one deal.")
    a.add_argument("deal", help="The deal record (JSON).")
    a.add_argument("--docs", help="A folder of the deal's documents (PDF, DOCX, PPTX, TXT, MD).")
    a.add_argument("--book", help="The lender's book (JSON).")
    a.add_argument("--mandate", help="The lender's mandate (JSON). Defaults to an example mandate.")
    a.add_argument("--out", help="Write the analysis JSON here instead of to stdout.")
    a.add_argument("--memo", help="Also write a Markdown memo here.")
    a.add_argument("--model", help="The analyst model (default claude-opus-5-5).")
    a.add_argument("--reader-model", help="The document reader model (default claude-haiku-5-5).")
    a.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    a.add_argument("--no-fallbacks", action="store_true",
                   help="Do not ask the API to retry a refusal on a fallback model.")
    a.set_defaults(func=_analyze)

    m = sub.add_parser("metrics", help="Model a loan's returns, no model call.")
    m.add_argument("--principal", type=float, required=True)
    m.add_argument("--rate", type=float, required=True, help="Annual rate in percent.")
    m.add_argument("--term", type=int, required=True, help="Term in months.")
    m.add_argument("--frequency", default="monthly",
                   choices=["monthly", "quarterly", "semi-annual", "annual", "bullet"])
    m.add_argument("--noi", type=float, help="Borrower's annual net operating income, for DSCR.")
    m.add_argument("--origination-fee", type=float)
    m.add_argument("--exit-fee", type=float)
    m.add_argument("--grace", type=int, help="Interest grace in months.")
    m.add_argument("--schedule", choices=["bullet", "amortising"])
    m.add_argument("--convention", choices=["nominal", "effective"])
    m.set_defaults(func=_metrics)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
