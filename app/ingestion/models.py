from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    version: str
    title: str
    source_name: str
    content: str
    content_type: str
    tenant_id: str = "public"


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    document_version: str
    ordinal: int
    text: str
    start_char: int
    end_char: int
    section: str | None
    source_name: str
    tenant_id: str = "public"
