"""
Section-aware chunker for legal documents.

Strategy:
  1. Each ParsedSection is treated as a candidate chunk.
  2. Sections within token budget → kept as-is.
  3. Sections exceeding max_tokens → sub-split by sentence boundaries first,
     then by hard token count, with a configurable overlap.
  4. Tiny sections (< min_tokens) → merged into the previous chunk to avoid
     degenerate single-sentence chunks.
  5. Full metadata attached to every chunk from the document registry.
"""

import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

from .metadata import ChunkMetadata, DocumentType
from .pdf_parser import ParsedDocument, ParsedSection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Document registry
# Maps a substring of the filename to its fixed document-level metadata.
# Order matters: first match wins.
# ---------------------------------------------------------------------------

_REGISTRY: list[tuple[str, dict]] = [
    (
        "23-980_petbrief",
        {
            "document_type": DocumentType.SCOTUS_BRIEF_PETITIONER,
            "case_name": "Facebook, Inc. v. Amalgamated Bank",
            "court": "SCOTUS",
            "year": 2024,
        },
    ),
    (
        "22-1165_10n2",
        {
            "document_type": DocumentType.SCOTUS_OPINION,
            "case_name": "Macquarie Infrastructure Corp. v. Moab Partners, L.P.",
            "court": "SCOTUS",
            "year": 2023,
        },
    ),
    (
        "23-980bsacus",
        {
            "document_type": DocumentType.SCOTUS_BRIEF_AMICUS,
            "case_name": "Facebook, Inc. v. Amalgamated Bank",
            "court": "SCOTUS",
            "year": 2024,
        },
    ),
    (
        "USCOURTS-ilnd-1_04-cv-00397-5",
        {
            "document_type": DocumentType.DISTRICT_COURT_OPINION,
            "case_name": "Last Atlantis Capital LLC v. AGS Specialist Partners",
            "court": "N.D. Illinois",
            "year": 2010,
        },
    ),
    (
        "comp26286",
        {
            "document_type": DocumentType.SEC_COMPLAINT,
            "case_name": "SEC v. David Yow Shang Chiueh and Upright Financial Corp.",
            "court": "D. New Jersey",
            "year": 2025,
        },
    ),
]

# ---------------------------------------------------------------------------
# Legal concept keyword mapping
# ---------------------------------------------------------------------------

_CONCEPT_KEYWORDS: dict[str, list[str]] = {
    "Rule 10b-5":          ["10b-5", "rule 10b", "10b5"],
    "materiality":         ["material", "materiality", "reasonable investor"],
    "omission liability":  ["omission", "omit", "failure to disclose", "half-truth"],
    "risk disclosure":     ["risk factor", "risk disclosure", "item 105", "item 106"],
    "fiduciary duty":      ["fiduciary", "duty of loyalty", "duty of care", "breach of duty"],
    "scienter":            ["scienter", "reckless", "knowingly", "knowledge of falsity"],
    "concentration policy":["concentration", "fundamental policy", "shareholder vote"],
    "securities fraud":    ["securities fraud", "section 10(b)", "section 17(a)", "exchange act"],
    "safe harbor":         ["safe harbor", "pslra", "forward-looking"],
    "specialist conduct":  ["specialist", "market maker", "bid-ask", "best execution"],
}

# Signals that a chunk contains a court holding
_HOLDING_SIGNALS: list[str] = [
    "we hold", "we conclude", "the court holds", "held that",
    "affirmed", "reversed", "vacated", "remanded",
    "it is ordered", "judgment for",
]


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class LegalChunker:
    """
    Converts a ParsedDocument into a list of Chunks with full metadata.

    Args:
        target_tokens:   Ideal chunk length in tokens.
        max_tokens:      Hard upper bound; sections above this are sub-split.
        overlap_tokens:  Token overlap between adjacent sub-chunks of the same section.
        min_tokens:      Sections shorter than this are merged into the previous chunk.
        encoding_name:   tiktoken BPE encoding to use for token counting.
    """

    def __init__(
        self,
        target_tokens: int = 512,
        max_tokens: int = 768,
        overlap_tokens: int = 51,
        min_tokens: int = 80,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if max_tokens < target_tokens:
            raise ValueError("max_tokens must be >= target_tokens")
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self._enc = tiktoken.get_encoding(encoding_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(self, doc: ParsedDocument) -> list[Chunk]:
        doc_meta = self._resolve_doc_meta(doc.filename)

        raw: list[tuple[str, int, int, str]] = []  # (text, page_start, page_end, heading)

        for section in doc.non_empty_sections:
            text = section.text.strip()
            n_tokens = self._count_tokens(text)

            if n_tokens <= self.max_tokens:
                raw.append((text, section.page_start, section.page_end, section.heading))
            else:
                for sub_text, ps, pe in self._sub_split(section):
                    raw.append((sub_text, ps, pe, section.heading))

        # Merge tiny chunks into their predecessor
        raw = self._merge_tiny(raw)

        total = len(raw)
        chunks: list[Chunk] = []
        for idx, (text, page_start, page_end, heading) in enumerate(raw):
            meta = ChunkMetadata(
                chunk_id=str(uuid.uuid4()),
                source=doc.filename,
                document_type=doc_meta["document_type"],
                case_name=doc_meta["case_name"],
                court=doc_meta["court"],
                year=doc_meta["year"],
                page_start=page_start,
                page_end=page_end,
                section=heading,
                legal_concepts=self._extract_concepts(text),
                chunk_index=idx,
                total_chunks_in_doc=total,
                is_holding=self._is_holding(text, heading),
            )
            chunks.append(Chunk(text=text, metadata=meta))

        logger.info("Chunked %s → %d chunks", doc.filename, len(chunks))
        return chunks

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def _sub_split(
        self, section: ParsedSection
    ) -> list[tuple[str, int, int]]:
        """
        Split a section that exceeds max_tokens.
        Tries sentence-boundary splits first; falls back to hard token slicing.
        Returns (text, page_start, page_end) tuples.
        Page numbers are approximated linearly across sub-chunks.
        """
        text = section.text.strip()
        tokens = self._enc.encode(text)
        results: list[tuple[str, int, int]] = []

        start = 0
        while start < len(tokens):
            end = min(start + self.target_tokens, len(tokens))
            # Try to extend to a sentence boundary within max_tokens
            if end < len(tokens):
                end = self._snap_to_sentence(tokens, start, end)

            chunk_tokens = tokens[start:end]
            chunk_text = self._enc.decode(chunk_tokens).strip()
            if chunk_text:
                # Approximate page range by linear interpolation
                frac_start = start / len(tokens)
                frac_end = end / len(tokens)
                page_range = section.page_end - section.page_start
                ps = section.page_start + round(frac_start * page_range)
                pe = section.page_start + round(frac_end * page_range)
                results.append((chunk_text, ps, pe))

            if end >= len(tokens):
                break
            start = end - self.overlap_tokens

        return results

    def _snap_to_sentence(
        self, tokens: list[int], start: int, end: int
    ) -> int:
        """
        Attempt to extend `end` up to max_tokens by finding the last sentence
        boundary (period/exclamation/question followed by space).  If none found,
        returns the original `end`.
        """
        hard_end = min(start + self.max_tokens, len(tokens))
        window_text = self._enc.decode(tokens[start:hard_end])

        # Find the last sentence-ending position within the window
        matches = list(re.finditer(r"[.!?]\s+", window_text))
        if not matches:
            return end

        # Pick the rightmost boundary that keeps us within target_tokens
        target_text = self._enc.decode(tokens[start:end])
        for m in reversed(matches):
            boundary_text = window_text[: m.end()]
            n = len(self._enc.encode(boundary_text))
            if n <= self.max_tokens:
                return start + n

        return end

    def _merge_tiny(
        self, raw: list[tuple[str, int, int, str]]
    ) -> list[tuple[str, int, int, str]]:
        """Merge chunks below min_tokens into the preceding chunk."""
        if not raw:
            return raw

        merged: list[tuple[str, int, int, str]] = [raw[0]]
        for text, ps, pe, heading in raw[1:]:
            if self._count_tokens(text) < self.min_tokens:
                prev_text, prev_ps, prev_pe, prev_heading = merged[-1]
                merged[-1] = (prev_text + "\n" + text, prev_ps, pe, prev_heading)
                logger.debug("Merged tiny chunk (< %d tokens) into predecessor", self.min_tokens)
            else:
                merged.append((text, ps, pe, heading))

        return merged

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def _resolve_doc_meta(self, filename: str) -> dict:
        for key, meta in _REGISTRY:
            if key in filename:
                return meta
        logger.warning("No registry entry found for '%s'; using fallback metadata", filename)
        return {
            "document_type": DocumentType.SCOTUS_OPINION,
            "case_name": "Unknown",
            "court": "Unknown",
            "year": 0,
        }

    def _extract_concepts(self, text: str) -> list[str]:
        text_lower = text.lower()
        return [
            concept
            for concept, keywords in _CONCEPT_KEYWORDS.items()
            if any(kw in text_lower for kw in keywords)
        ]

    def _is_holding(self, text: str, heading: str) -> bool:
        probe = (heading + " " + text[:300]).lower()
        return any(signal in probe for signal in _HOLDING_SIGNALS)

    def _count_tokens(self, text: str) -> int:
        return len(self._enc.encode(text))
