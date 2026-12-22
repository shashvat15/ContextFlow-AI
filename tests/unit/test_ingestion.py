from pathlib import Path

import pytest

from app.ingestion import Chunker, ChunkerConfig, DocumentLoader


def test_loader_assigns_content_version_and_stable_id(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\nUseful content.\n", encoding="utf-8")
    first = DocumentLoader().load(path)
    second = DocumentLoader().load(path)
    assert first.document.version == second.document.version
    assert first.document.document_id == second.document.document_id
    assert first.document.title == "Guide"
    path.write_text("# Guide\n\nChanged content.\n", encoding="utf-8")
    assert DocumentLoader().load(path).document.version != first.document.version


def test_loader_rejects_empty_and_unsupported_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        DocumentLoader().load(empty)
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"not parsed in phase 1 slice")
    with pytest.raises(ValueError, match="unsupported"):
        DocumentLoader().load(pdf)


def test_chunker_preserves_offsets_sections_and_stable_ids(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("# First\n\nAlpha paragraph.\n\n## Second\n\nBeta paragraph.", encoding="utf-8")
    document = DocumentLoader().load(path).document
    chunks = Chunker().split(document)
    assert [chunk.section for chunk in chunks] == ["First", "Second"]
    assert all(document.content[c.start_char:c.end_char] == c.text for c in chunks)
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in Chunker().split(document)]
    assert all(c.document_version == document.version for c in chunks)


def test_long_paragraph_chunks_obey_limit_and_overlap(tmp_path: Path) -> None:
    path = tmp_path / "long.txt"
    body = " ".join(f"term{i}" for i in range(120))
    path.write_text(body, encoding="utf-8")
    doc = DocumentLoader().load(path).document
    chunks = Chunker(ChunkerConfig(max_chars=100, overlap_chars=20)).split(doc)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert chunks[0].end_char > chunks[1].start_char
