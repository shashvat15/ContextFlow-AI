from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

from .models import Document


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    document: Document
    path: Path


class DocumentLoader:
    """Load local plain text and Markdown while assigning content-derived versions."""

    SUPPORTED_SUFFIXES: ClassVar[dict[str, str]] = {".md": "text/markdown", ".txt": "text/plain"}

    def load(
        self, path: str | Path, *, document_id: str | None = None, tenant_id: str = "public"
    ) -> LoadedDocument:
        source = Path(path)
        content_type = self.SUPPORTED_SUFFIXES.get(source.suffix.lower())
        if content_type is None:
            supported = ", ".join(sorted(self.SUPPORTED_SUFFIXES))
            raise ValueError(f"unsupported file type {source.suffix!r}; expected one of {supported}")
        content = source.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError("document is empty")
        version = sha256(content.encode("utf-8")).hexdigest()
        title = next((line.lstrip("# ").strip() for line in content.splitlines() if line.strip()), source.stem)
        stable_id = document_id or sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:24]
        return LoadedDocument(
            document=Document(stable_id, version, title, source.name, content, content_type, tenant_id),
            path=source.resolve(),
        )
