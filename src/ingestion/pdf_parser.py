"""
PDF Parser — PyMuPDF-based structured extractor.

Extracts text with structural awareness:
  - Font-size-based header detection (relative to modal body text size)
  - Legal section pattern matching (ARGUMENT, Roman numerals, lettered subsections)
  - Page-number tracking per text block
  - Groups text blocks into ParsedSection objects for downstream chunking
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------

# Bold flag in PyMuPDF span flags bitmask
_BOLD_FLAG = 1 << 4

# Minimum character length for a block to be considered a section header
_MIN_HEADER_LEN = 3

# Legal document section patterns (applied to stripped, single-line text)
_SECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(TABLE OF CONTENTS|TABLE OF AUTHORITIES|INTRODUCTION|BACKGROUND"
               r"|ARGUMENT|CONCLUSION|SUMMARY OF ARGUMENT|STATEMENT OF THE CASE"
               r"|STATEMENT OF FACTS|QUESTIONS PRESENTED|RELIEF REQUESTED"
               r"|PRAYER FOR RELIEF|VIOLATIONS|JURISDICTION AND VENUE"
               r"|PARTIES|PRELIMINARY STATEMENT)$"),
    re.compile(r"^[IVX]+\.\s+\S"),          # Roman numeral:  "I.  THE COURT …"
    re.compile(r"^ARGUMENT\s+[IVX]+"),       # "ARGUMENT I"
    re.compile(r"^[A-Z]\.\s+[A-Z\d]"),      # Lettered:       "A.  Background …"
    re.compile(r"^\d{1,2}\.\s+[A-Z]"),      # Numbered:       "1.  Plaintiffs …"
]

# Short lines that look like page numbers — never treat these as headers
_PAGE_NUMBER_RE = re.compile(r"^\s*-?\s*\d{1,4}\s*-?\s*$")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    page_num: int          # 1-indexed
    font_size: float
    is_bold: bool
    is_header: bool


@dataclass
class ParsedSection:
    heading: str
    blocks: list[TextBlock] = field(default_factory=list)
    page_start: int = 0
    page_end: int = 0

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    @property
    def is_empty(self) -> bool:
        return not any(b.text.strip() for b in self.blocks)


@dataclass
class ParsedDocument:
    filename: str
    total_pages: int
    sections: list[ParsedSection]

    @property
    def non_empty_sections(self) -> list[ParsedSection]:
        return [s for s in self.sections if not s.is_empty]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class PDFParser:
    """
    Parses a PDF into a list of ParsedSections using font-size heuristics and
    legal section heading patterns to detect structural boundaries.

    Args:
        header_size_delta: A span is considered a header if its font size
            exceeds the modal body-text size by at least this many points.
    """

    def __init__(self, header_size_delta: float = 1.5) -> None:
        self.header_size_delta = header_size_delta

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, pdf_path: Path) -> ParsedDocument:
        logger.info("Parsing %s", pdf_path.name)

        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)
        modal_size = self._modal_font_size(doc)

        logger.debug("%s — %d pages, modal font size %.1fpt", pdf_path.name, total_pages, modal_size)

        all_blocks: list[TextBlock] = []
        for page_num, page in enumerate(doc, start=1):
            all_blocks.extend(self._extract_blocks(page, page_num, modal_size))

        doc.close()

        sections = self._group_into_sections(all_blocks)
        logger.info(
            "Parsed %s → %d sections (%d non-empty)",
            pdf_path.name,
            len(sections),
            sum(1 for s in sections if not s.is_empty),
        )
        return ParsedDocument(
            filename=pdf_path.name,
            total_pages=total_pages,
            sections=sections,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_blocks(
        self, page: fitz.Page, page_num: int, modal_size: float
    ) -> list[TextBlock]:
        """Extract text blocks from one page, labelling headers."""
        result: list[TextBlock] = []

        raw_blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        for raw_block in raw_blocks:
            if raw_block.get("type") != 0:  # 0 = text; skip images
                continue

            lines_text: list[str] = []
            max_font_size: float = 0.0
            block_is_bold: bool = False

            for line in raw_block.get("lines", []):
                span_texts: list[str] = []
                for span in line.get("spans", []):
                    span_text = span.get("text", "")
                    if span_text.strip():
                        span_texts.append(span_text)
                        size = span.get("size", 0.0)
                        if size > max_font_size:
                            max_font_size = size
                        flags = span.get("flags", 0)
                        font_name: str = span.get("font", "").lower()
                        if (flags & _BOLD_FLAG) or "bold" in font_name:
                            block_is_bold = True

                if span_texts:
                    lines_text.append(" ".join(span_texts))

            block_text = "\n".join(lines_text).strip()
            if not block_text or _PAGE_NUMBER_RE.match(block_text):
                continue

            is_header = self._classify_header(
                block_text, max_font_size, modal_size, block_is_bold
            )
            result.append(
                TextBlock(
                    text=block_text,
                    page_num=page_num,
                    font_size=max_font_size,
                    is_bold=block_is_bold,
                    is_header=is_header,
                )
            )

        return result

    def _classify_header(
        self,
        text: str,
        font_size: float,
        modal_size: float,
        is_bold: bool,
    ) -> bool:
        if len(text) < _MIN_HEADER_LEN:
            return False

        # Font size clearly larger than body text
        if font_size >= modal_size + self.header_size_delta:
            return True

        # Must be on a single visual line to match pattern checks
        first_line = text.split("\n")[0].strip()

        for pattern in _SECTION_PATTERNS:
            if pattern.match(first_line):
                return True

        # Short bold ALL-CAPS line (≤ 10 words) is a strong header signal
        if is_bold and first_line.isupper() and 1 <= len(first_line.split()) <= 10:
            return True

        return False

    def _modal_font_size(self, doc: fitz.Document) -> float:
        """Return the most common (modal) font size across the document."""
        sizes: list[float] = []
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            sizes.append(round(span["size"], 1))

        if not sizes:
            return 10.0

        counter = Counter(sizes)
        return counter.most_common(1)[0][0]

    def _group_into_sections(self, blocks: list[TextBlock]) -> list[ParsedSection]:
        """
        Walk the block list and split on header blocks, yielding one
        ParsedSection per logical section.  Blocks before the first header
        are collected under a synthetic "Preamble" section.
        """
        if not blocks:
            return []

        sections: list[ParsedSection] = []
        current_heading = "Preamble"
        current_blocks: list[TextBlock] = []
        current_page_start: int = blocks[0].page_num

        for block in blocks:
            if block.is_header and current_blocks:
                # Flush current section before starting a new one
                sections.append(
                    ParsedSection(
                        heading=current_heading,
                        blocks=current_blocks,
                        page_start=current_page_start,
                        page_end=current_blocks[-1].page_num,
                    )
                )
                current_heading = block.text.replace("\n", " ").strip()
                current_blocks = []
                current_page_start = block.page_num
            else:
                current_blocks.append(block)

        # Flush the final section
        if current_blocks:
            sections.append(
                ParsedSection(
                    heading=current_heading,
                    blocks=current_blocks,
                    page_start=current_page_start,
                    page_end=current_blocks[-1].page_num,
                )
            )

        return sections
