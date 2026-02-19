from dataclasses import dataclass, field
from enum import Enum


class DocumentType(str, Enum):
    SCOTUS_BRIEF_PETITIONER = "scotus_brief_petitioner"
    SCOTUS_BRIEF_AMICUS = "scotus_brief_amicus"
    SCOTUS_OPINION = "scotus_opinion"
    DISTRICT_COURT_OPINION = "district_court_opinion"
    SEC_COMPLAINT = "sec_complaint"


@dataclass
class ChunkMetadata:
    chunk_id: str
    source: str                      # filename only (no full path)
    document_type: DocumentType
    case_name: str
    court: str
    year: int
    page_start: int
    page_end: int
    section: str                     # section heading under which chunk lives
    legal_concepts: list[str]        # extracted legal concepts
    chunk_index: int                 # 0-based position within this document
    total_chunks_in_doc: int
    is_holding: bool = False         # True when chunk contains a court holding

    def to_chroma_dict(self) -> dict[str, str | int | float | bool]:
        """Serialize to Chroma-compatible metadata (flat, primitive values only)."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "document_type": self.document_type.value,
            "case_name": self.case_name,
            "court": self.court,
            "year": self.year,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            # Lists are not supported by Chroma — serialise as comma-separated string
            "legal_concepts": ", ".join(self.legal_concepts) if self.legal_concepts else "",
            "chunk_index": self.chunk_index,
            "total_chunks_in_doc": self.total_chunks_in_doc,
            "is_holding": self.is_holding,
        }
