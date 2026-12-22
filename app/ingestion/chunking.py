from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID
import re

from .models import Chunk, Document


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    max_chars: int = 1200
    overlap_chars: int = 120

    def __post_init__(self) -> None:
        if self.max_chars < 100:
            raise ValueError("max_chars must be at least 100")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be non-negative and less than max_chars")


_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


class Chunker:
    """Create stable, paragraph-aware chunks with source offsets and Markdown sections."""

    def __init__(self, config: ChunkerConfig | None = None):
        self.config = config or ChunkerConfig()

    def split(self, document: Document) -> list[Chunk]:
        text = document.content
        if not text.strip():
            return []

        paragraphs: list[tuple[int, int, str, str | None]] = []
        section: str | None = None
        cursor = 0
        for line in text.splitlines(keepends=True):
            body = line.rstrip("\r\n")
            heading = _HEADING.match(body)
            if heading:
                section = heading.group(1).strip()
            if body.strip() and not heading:
                left = len(body) - len(body.lstrip())
                right = len(body.rstrip())
                paragraphs.append((cursor + left, cursor + right, body[left:right], section))
            cursor += len(line)

        spans: list[tuple[int, int, str | None]] = []
        start: int | None = None
        end = 0
        current_section: str | None = None
        for para_start, para_end, _, para_section in paragraphs:
            if start is None:
                start, end, current_section = para_start, para_end, para_section
                continue
            if para_end - start <= self.config.max_chars and para_section == current_section:
                end = para_end
            else:
                spans.extend(self._split_span(text, start, end, current_section))
                start, end, current_section = para_start, para_end, para_section
        if start is not None:
            spans.extend(self._split_span(text, start, end, current_section))

        chunks: list[Chunk] = []
        for ordinal, (chunk_start, chunk_end, chunk_section) in enumerate(spans):
            chunk_text = text[chunk_start:chunk_end]
            digest = sha256(f"{document.tenant_id}:{document.document_id}:{document.version}:{ordinal}:{chunk_text}".encode()).hexdigest()[:32]
            chunks.append(Chunk(str(UUID(hex=digest)), document.document_id, document.version, ordinal,
                                chunk_text, chunk_start, chunk_end, chunk_section, document.source_name, document.tenant_id))
        return chunks

    def _split_span(self, text: str, start: int, end: int, section: str | None) -> list[tuple[int, int, str | None]]:
        max_chars = self.config.max_chars
        step = max_chars - self.config.overlap_chars
        spans = []
        pos = start
        while pos < end:
            stop = min(pos + max_chars, end)
            if stop < end:
                # Prefer a nearby whitespace boundary without creating tiny chunks.
                boundary = text.rfind(" ", pos + max_chars // 2, stop)
                if boundary > pos:
                    stop = boundary
            spans.append((pos, stop, section))
            if stop >= end:
                break
            pos = max(pos + 1, min(stop, pos + step))
        return spans


