"""Read a deal's documents once, with a fast model, for the analyst.

Reading the documents straight into the analyst's prompt pulls two ways. A
small per-file budget is a quality problem in disguise: a term sheet keeps its
guarantees and covenants on pages four to eight, not on page one. Lifting the
budget is what costs money: a folder read in full is tens of thousands of
tokens at the analyst's input rate, on every run.

So reading and analysing are split by model. The reader reads every document
in full and returns a dense digest that attributes each figure to its file;
the analyst reads the digest. If the reader is unavailable, refuses or is cut
off, the digest falls back to bounded raw excerpts, so the documents are never
silently lost and an analysis is never blocked by the reader.
"""
from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from deal_analyst.llm import ModelSettings, ModelStopped, read_once

log = logging.getLogger(__name__)

MAX_CHARS_PER_DOC = 60_000
MAX_CHARS_TOTAL = 200_000
RAW_FALLBACK_CHARS = 40_000
MAX_FILE_BYTES = 30 * 1024 * 1024
# A PowerPoint or Word file whose zip says it expands past this is not opened.
MAX_UNPACKED_BYTES = 100 * 1024 * 1024

TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json"}
READABLE_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx", ".pptx"}

READER_SYSTEM = (
    "You are a diligence analyst at a private credit lender. You read a deal's documents and "
    "extract what an investment committee needs, so that the analyst who writes the "
    "recommendation never has to open the files.\n\n"
    "Rules:\n"
    "- Report ONLY what the documents state. Never estimate, never infer a figure from another "
    "figure, never fill a gap with what is typical.\n"
    "- Attribute every figure to the file it came from, in brackets.\n"
    "- A number you cannot find is reported as absent. Say so plainly and move on.\n"
    "- No preamble, no markdown headers, no bullet characters. Plain labelled lines, dense. "
    "You are writing notes, not prose."
)

SECTIONS = """Cover these, omitting any the documents do not support:

COMPANY: what it does, where, since when, market position.
TRADING: revenue, EBITDA, EBITDA margin, and the period they cover (LTM, FY25).
Revenue split by line of business, with percentages, if stated.
STRUCTURE: instrument(s), amount, rate, term, seniority, amortisation, fees.
SOURCES AND USES: each source of funds with its amount; the lender's own share;
ownership acquired; entry multiple and the metric it is struck on.
RETURNS: IRR and MOIC, split by leg (debt / equity / blended) if the documents
split them. Exit assumptions and any sensitivity cases modelled.
SECURITY: guarantees, collateral, personal guarantees, escrow, intercreditor.
COVENANTS: financial covenants and reporting obligations, with their levels.
COUNTERPARTIES: sponsor, operator, seller, advisors, and their commitments.
RISKS: what the documents themselves flag or reveal (concentration, key person,
litigation, going concern, unusual terms).
GAPS: name the documents that were unreadable or that you expected to carry a
figure and did not."""


@dataclass
class Digest:
    """What the documents yielded, how, and from which files.

    `source` is "model" (the reader read them), "raw" (bounded excerpts, the
    reader being unavailable) or "none" (nothing to read). `files_skipped`
    names each file left out with its reason: unsupported_type, too_large,
    no_text or budget."""
    text: str = ""
    source: str = "none"
    note: str = ""
    files_read: list[str] = field(default_factory=list)
    files_skipped: list[dict] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.text.strip())

    def as_dict(self) -> dict:
        return asdict(self)

    def prompt_section(self) -> str:
        if not self.available:
            return ("\n\nNo document could be read for this deal: what is known comes from the "
                    "deal record alone.")
        if self.source == "model":
            head = ("\n\nThe following was extracted from the deal's documents by a first-pass "
                    "reader that read every document in full. Treat it as primary source "
                    "material. Figures are attributed to their file in brackets; anything "
                    "reported as absent IS absent, so do not substitute a plausible value:\n\n")
        else:
            head = ("\n\nThe following excerpts are from the deal's documents. Use them as "
                    "primary source material for the analysis:\n\n")
        return head + self.text


_UNSAFE = re.compile(r"[\x00-\x1f\x7f  ]+")


def header_name(name: str | None) -> str:
    """A file name as it may appear in a header line: one line, no run of dashes,
    at most 120 characters. A file's name is chosen by whoever sent it, so a name
    with a line break and "---" must not be able to forge a header."""
    text = _UNSAFE.sub(" ", str(name or "untitled"))
    text = re.sub(r"-{3,}", "--", text).strip()
    return text[:120] or "untitled"


def _zip_too_large(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return sum(i.file_size for i in archive.infolist()) > MAX_UNPACKED_BYTES
    except zipfile.BadZipFile:
        return True


def _pdf_text(data: bytes, limit: int) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    used = 0
    for number, page in enumerate(reader.pages, start=1):
        if used >= limit:
            break
        text = (page.extract_text() or "").strip()
        if text:
            chunk = f"[Page {number}]\n{text}"
            parts.append(chunk)
            used += len(chunk)
    return "\n\n".join(parts)


def _docx_text(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _pptx_text(data: bytes) -> str:
    from pptx import Presentation

    deck = Presentation(io.BytesIO(data))

    def shape_text(shape, depth=0) -> list[str]:
        if depth > 6:
            return []
        out = []
        if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
            out.append(shape.text_frame.text.strip())
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    out.append(" | ".join(cells))
        for child in getattr(shape, "shapes", []) or []:
            out += shape_text(child, depth + 1)
        return out

    slides = []
    for number, slide in enumerate(deck.slides, start=1):
        if number > 200:
            break
        texts = [t for shape in slide.shapes for t in shape_text(shape)]
        if texts:
            slides.append(f"[Slide {number}]\n" + "\n".join(texts))
    return "\n\n".join(slides)


def file_text(path: Path, limit: int = MAX_CHARS_PER_DOC) -> tuple[str, str | None]:
    """A file's text, at most `limit` characters, or the reason it has none.
    Never raises: a corrupt file is "no_text"."""
    suffix = path.suffix.lower()
    if suffix not in READABLE_SUFFIXES:
        return "", "unsupported_type"
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return "", "too_large"
        data = path.read_bytes()
        if suffix in TEXT_SUFFIXES:
            text = data.decode("utf-8", errors="replace")
        elif suffix == ".pdf":
            text = _pdf_text(data, limit)
        elif _zip_too_large(data):
            return "", "too_large"
        elif suffix == ".docx":
            text = _docx_text(data)
        else:
            text = _pptx_text(data)
    except Exception:                                   # noqa: BLE001
        log.warning("Could not read %s.", path.name, exc_info=True)
        return "", "no_text"
    text = text.strip()
    return (text[:limit], None) if text else ("", "no_text")


def gather(folder: str | Path | None) -> tuple[str, list[str], list[dict]]:
    """Every readable file under `folder`, in name order, as one text with a
    `--- name ---` header per file, within the total budget."""
    if not folder:
        return "", [], []
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"No such folder: {root}")
    blocks: list[str] = []
    read: list[str] = []
    skipped: list[dict] = []
    used = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        name = path.relative_to(root).as_posix()
        if path.name.startswith("."):
            continue
        room = min(MAX_CHARS_PER_DOC, MAX_CHARS_TOTAL - used)
        if room <= 0:
            if path.suffix.lower() in READABLE_SUFFIXES:
                skipped.append({"name": name, "reason": "budget"})
            else:
                skipped.append({"name": name, "reason": "unsupported_type"})
            continue
        text, reason = file_text(path, room)
        if reason:
            skipped.append({"name": name, "reason": reason})
            continue
        blocks.append(f"--- {header_name(name)} ---\n{text}")
        read.append(name)
        used += len(text)
    return "\n\n".join(blocks), read, skipped


def build_digest(folder: str | Path | None, company_name: str, client,
                 settings: ModelSettings) -> Digest:
    """Read the folder whole and condense it. Never raises on the reader: a reader
    that fails leaves bounded raw excerpts in its place."""
    docs, read, skipped = gather(folder)
    if not folder:
        return Digest(note="no document folder was given")
    if not docs.strip():
        return Digest(note="the folder holds no readable documents", files_read=read,
                      files_skipped=skipped)
    prompt = f"Deal: {company_name or 'this deal'}\n\n{SECTIONS}\n\n=== DOCUMENTS ===\n{docs}"
    try:
        text = read_once(client, settings, system=READER_SYSTEM, prompt=prompt)
        return Digest(text=text, source="model", files_read=read, files_skipped=skipped,
                      note=f"read by {settings.reader_model}")
    except (ModelStopped, Exception) as exc:            # noqa: BLE001
        log.warning("The reader failed (%s); using raw excerpts.", exc)
        return Digest(text=docs[:RAW_FALLBACK_CHARS], source="raw", files_read=read,
                      files_skipped=skipped,
                      note=f"the reader was unavailable ({exc}); raw excerpts were used")
