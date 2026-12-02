"""An analysis as a Markdown memo for the committee."""
from __future__ import annotations

DECISIONS = {
    "APPROVE": "Approve",
    "APPROVE_WITH_CONDITIONS": "Approve with conditions",
    "REJECT": "Reject",
    "NEEDS_MORE_INFO": "Needs more information",
}


def _money(value) -> str:
    return "n/a" if value is None else f"${value:,.0f}"


def _pct(value) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _evidence(item: dict) -> str:
    refs = [f"{e.get('kind')}: {e.get('ref')}" for e in item.get("evidence") or []]
    return f"  \n  *Sources: {'; '.join(refs)}*" if refs else "  \n  *No source survived the check.*"


def to_markdown(analysis: dict) -> str:
    facts = analysis.get("deal_facts") or {}
    rec = analysis.get("recommendation") or {}
    metrics = analysis.get("metrics") or {}
    check = analysis.get("verification") or {}
    lines = [
        f"# {facts.get('company_name') or 'Deal'}: investment analysis",
        "",
        f"**Decision: {DECISIONS.get(rec.get('decision'), rec.get('decision'))}**",
        "",
        rec.get("reasoning") or "",
        "",
    ]
    if rec.get("conditions"):
        lines += ["## Conditions before closing", ""]
        lines += [f"{i}. {c}" for i, c in enumerate(rec["conditions"], start=1)] + [""]
    if rec.get("would_change"):
        lines += ["## What would change this", ""] + [f"- {w}" for w in rec["would_change"]] + [""]

    lines += ["## Modelled returns", ""]
    if metrics:
        lines += [
            "| Metric | Value |", "| --- | --- |",
            f"| Modelled IRR | {_pct(metrics.get('irr_estimate_pct'))} |",
            f"| MOIC | {metrics.get('moic_estimate', 'n/a')}x |",
            f"| Total interest | {_money(metrics.get('total_interest_usd'))} |",
            f"| Fees | {_money(metrics.get('fees_usd'))} |",
            f"| Monthly income | {_money(metrics.get('monthly_income_usd'))} |",
        ]
        if metrics.get("dscr") is not None:
            lines.append(f"| DSCR | {metrics['dscr']} |")
        source = (analysis.get("metrics_inputs") or {}).get("rate_source")
        lines += ["", f"{metrics.get('assumptions', '')} Rate source: {source}.", ""]
    else:
        lines += ["No terms could be modelled.", ""]

    if analysis.get("risk_assessment"):
        lines += ["## Risks", ""]
        for risk in analysis["risk_assessment"]:
            lines.append(f"- **{risk.get('level')}, {risk.get('category')}.** "
                         f"{risk.get('description')}")
            if risk.get("mitigation"):
                lines[-1] += f" Mitigation: {risk['mitigation']}"
            lines[-1] += _evidence(risk)
        lines.append("")
    if analysis.get("key_points_detail"):
        lines += ["## Key points", ""]
        lines += [f"- {p.get('text')}{_evidence(p)}" for p in analysis["key_points_detail"]] + [""]
    market = analysis.get("market_comparison") or {}
    if market:
        lines += ["## Against the book and the market", "", market.get("summary") or "", ""]
        for key, title in (("benchmark_context", "Benchmarks"),
                           ("competitive_landscape", "Competition"),
                           ("sector_outlook", "Sector")):
            if market.get(key):
                lines.append(f"**{title}.** {market[key]}")
                lines.append("")

    documents = analysis.get("documents") or {}
    lines += ["## What it read", ""]
    read = documents.get("files_read") or []
    lines.append(f"Files read: {', '.join(read) if read else 'none'}.")
    skipped = documents.get("files_skipped") or []
    if skipped:
        lines.append("Files skipped: " + ", ".join(f"{s['name']} ({s['reason']})" for s in skipped) + ".")
    if documents.get("source") == "raw":
        lines.append("The reader was unavailable, so the analyst worked from raw excerpts.")
    lines.append("")

    lines += ["## Checks", ""]
    findings = [f"- {i['code']}: {i['detail']}" for i in check.get("issues") or []]
    findings += [f"- Unsourced claim: {path}" for path in check.get("unsourced") or []]
    findings += [f"- Figure not found in any input: {f}" for f in check.get("unsupported_figures") or []]
    findings += [f"- House style: {s}" for s in check.get("house_style") or []]
    lines += findings or ["No findings."]
    lines += ["", f"*Written by {analysis.get('model') or 'the model'} on "
                  f"{analysis.get('generated_at', '')[:10]}. Not investment advice.*", ""]
    return "\n".join(lines)
