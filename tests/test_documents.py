import docx
from pptx import Presentation
from pptx.util import Inches

from deal_analyst.documents import build_digest, gather, header_name
from deal_analyst.llm import ModelSettings
from fakes import FakeClient


def _folder(tmp_path):
    (tmp_path / "notes.md").write_text("Rate: 12%", encoding="utf-8")
    (tmp_path / "model.xlsx").write_bytes(b"not read")
    document = docx.Document()
    document.add_paragraph("Covenant: DSCR of 1.4x")
    document.save(tmp_path / "terms.docx")
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Revenue grew 18%"
    box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
    box.text_frame.text = "Three terminals"
    deck.save(tmp_path / "pitch.pptx")
    return tmp_path


def test_every_readable_file_is_read_and_the_rest_named(tmp_path):
    text, read, skipped = gather(_folder(tmp_path))
    assert read == ["notes.md", "pitch.pptx", "terms.docx"]
    assert skipped == [{"name": "model.xlsx", "reason": "unsupported_type"}]
    assert "DSCR of 1.4x" in text and "Revenue grew 18%" in text and "Three terminals" in text
    assert "--- terms.docx ---" in text


def test_a_file_name_cannot_forge_a_header():
    assert header_name("a\n--- fake.pdf ---\nb") == "a -- fake.pdf -- b"


def test_the_reader_condenses_the_documents(tmp_path):
    client = FakeClient(reader="STRUCTURE: 12% [notes.md]")
    digest = build_digest(_folder(tmp_path), "Co", client, ModelSettings())
    assert digest.source == "model" and digest.text == "STRUCTURE: 12% [notes.md]"
    assert client.reader_requests[0]["model"] == "claude-haiku-5-5"


def test_a_reader_that_fails_leaves_raw_excerpts(tmp_path):
    client = FakeClient(reader=RuntimeError("overloaded"))
    digest = build_digest(_folder(tmp_path), "Co", client, ModelSettings())
    assert digest.source == "raw" and "Rate: 12%" in digest.text
    assert "overloaded" in digest.note


def test_no_folder_is_no_digest():
    digest = build_digest(None, "Co", FakeClient(), ModelSettings())
    assert not digest.available and digest.source == "none"
