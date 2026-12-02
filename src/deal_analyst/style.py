"""House style for model-written prose.

Two rules a prompt asks for and a model does not always keep: no em dash, and,
when the mandate says so, the lender is a company and never a fund. A prompt is
a request, not a guarantee, so this module is the detector the verifier uses
and a deterministic rewrite a caller can apply.

The en dash is deliberately left alone: it is the glyph for numeric ranges
("12\u201318%"), and rewriting it would corrupt figures.
"""
from __future__ import annotations

import re

# U+2014 em dash and U+2015 horizontal bar, the two glyphs models use for it.
_DASH_RUN = re.compile(r"\s*[\u2014\u2015]\s*")
_COMMA_AFTER_PUNCT = re.compile(r"([,;:])\s*,\s*")
_COMMA_BEFORE_TERMINAL = re.compile(r",\s*([.!?;:])")
_APOS = "['’]"
_NOT_COMPOUND = r"(?![-\u2011]\w)"
_LEGAL_SUFFIXES = {"llc", "inc", "inc.", "ltd", "ltd.", "company", "co", "co.", "corp", "corp.",
                   "lp", "l.p.", "plc"}


def _fund_pattern(company_name: str) -> re.Pattern:
    """The lender called a fund: "<name> fund", "<name>'s fund", "our fund",
    "the company's fund" and "fund-level". An outside fund ("a credit fund") and
    money ("use of funds", "fund-raising") are left alone."""
    words = [w for w in re.split(r"\s+", company_name.strip()) if w]
    core = list(words)
    while core and core[-1].lower().strip(",") in _LEGAL_SUFFIXES:
        core.pop()
    # The full name, the name without its legal suffix ("Example Credit"), and
    # its first word when that word is a name and not an article ("Example").
    forms = {" ".join(words), " ".join(core)}
    if core and core[0].lower() not in ("the", "a", "an") and len(core[0]) >= 4:
        forms.add(core[0])
    forms = sorted((f for f in forms if f), key=len, reverse=True)
    names = "|".join(re.escape(f) for f in forms) or r"(?!x)x"
    return re.compile(
        r"\b(?:the )?(?P<name>" + names + r")(?:" + _APOS + r"s)? fund\b" + _NOT_COMPOUND
        + r"|\b(?P<our>our) fund\b" + _NOT_COMPOUND
        + r"|\b(?P<company>the company)" + _APOS + r"s fund\b" + _NOT_COMPOUND
        + r"|\b(?P<fund>fund)(?P<level>[-\u2011]level)\b",
        re.IGNORECASE,
    )


def _company_form(m: re.Match) -> str:
    if m.group("name"):
        return m.group("name")
    if m.group("our"):
        return m.group("our") + " company"
    if m.group("company"):
        return m.group("company")
    word = "Company" if m.group("fund")[0].isupper() else "company"
    return word + m.group("level")


class HouseStyle:
    def __init__(self, company_name: str, not_a_fund: bool = True):
        self.not_a_fund = not_a_fund
        self._fund = _fund_pattern(company_name) if not_a_fund else None

    def violations(self, text: str | None) -> list[str]:
        """The rules `text` breaks: "em_dash", then "called_a_fund", each at most once."""
        if not text:
            return []
        found = []
        if _DASH_RUN.search(text):
            found.append("em_dash")
        if self._fund is not None and self._fund.search(text):
            found.append("called_a_fund")
        return found

    def enforce(self, text: str | None) -> str | None:
        """`text` with every em dash made a comma and every phrase that calls the
        lender a fund put in its company form."""
        if not text:
            return text
        out = _DASH_RUN.sub(", ", text)
        out = _COMMA_AFTER_PUNCT.sub(r"\1 ", out)
        out = _COMMA_BEFORE_TERMINAL.sub(r"\1", out)
        if self._fund is not None:
            out = self._fund.sub(_company_form, out)
        return out.strip()
