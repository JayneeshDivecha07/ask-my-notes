"""Turning files into small, citable chunks of text.

Retrieval works on chunks, not whole files: a 40-page PDF is far too long to
hand to a language model for every question, and a short, focused passage
is easier to match to a question than a long one. Every chunk remembers
where it came from (file, page or section), so answers can cite it.
"""
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt", ".rst"}
IGNORED_NAMES = {"README.md"}  # a folder's own README is not a note

# An RST heading is a line of text underlined by a row of = - ~ ^ characters.
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # unique, e.g. "lecture3.pdf#p4-1"
    source: str  # file name
    location: str  # human-readable, e.g. "page 4" or "section 'Rationale'"
    text: str

    def citation(self) -> str:
        return f"{self.source}, {self.location}"


def split_into_windows(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    """Split text into overlapping windows of words.

    The overlap means a sentence that straddles a boundary still appears
    whole in at least one chunk.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    words = text.split()
    if not words:
        return []
    windows, start = [], 0
    while True:
        windows.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            return windows
        start += max_words - overlap


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown or reStructuredText into (heading, body) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [("start", [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        markdown = _MARKDOWN_HEADING.match(line)
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        if markdown:
            sections.append((markdown.group(1).strip(), []))
        elif line.strip() and _RST_UNDERLINE.match(next_line) and len(next_line.strip()) >= len(line.strip()):
            sections.append((line.strip(), []))
            i += 1  # skip the underline
        elif not _RST_UNDERLINE.match(line):
            sections[-1][1].append(line)
        i += 1
    return [(heading, "\n".join(body).strip()) for heading, body in sections if "\n".join(body).strip()]


def load_text_file(path: Path, max_words: int = 180, overlap: int = 40) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for s, (heading, body) in enumerate(split_into_sections(text)):
        for w, window in enumerate(split_into_windows(body, max_words, overlap)):
            location = "beginning" if heading == "start" else f"section '{heading}'"
            # Prefix the heading so a chunk is understandable on its own.
            chunk_text = window if heading == "start" else f"{heading}: {window}"
            chunks.append(Chunk(f"{path.name}#s{s}-{w}", path.name, location, chunk_text))
    return chunks


def load_pdf(path: Path, max_words: int = 180, overlap: int = 40) -> list[Chunk]:
    from pypdf import PdfReader

    chunks = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        for w, window in enumerate(split_into_windows(text, max_words, overlap)):
            chunks.append(Chunk(f"{path.name}#p{page_number}-{w}", path.name, f"page {page_number}", window))
    return chunks


def load_folder(folder: Path, max_words: int = 180, overlap: int = 40) -> list[Chunk]:
    """Load every supported file in a folder (recursively) into chunks."""
    chunks = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or path.name in IGNORED_NAMES or not path.is_file():
            continue
        loader = load_pdf if path.suffix.lower() == ".pdf" else load_text_file
        chunks.extend(loader(path, max_words, overlap))
    return chunks
