"""Bounded, local retrieval for the project's Talon documentation."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

CHUNK_CHARS = 1000
MAX_EXCERPTS = 4
MAX_PDF_PAGES = 250
MAX_DOCUMENT_BYTES = 15 * 1024 * 1024
STOP_WORDS = set(
    "about also and are can could for from have how into its just like make more "
    "need only please should that the their them then they this use want was what "
    "when where which who will with would you your".split()
)


def terms(text: str) -> Counter:
    return Counter(
        word.removesuffix("s") if len(word) > 4 else word
        for word in re.findall(r"[a-z0-9]{2,}", text.casefold())
        if word not in STOP_WORDS
    )


@dataclass(frozen=True)
class Excerpt:
    source: str
    section: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.source} ({self.section})" if self.section else self.source


@dataclass(frozen=True)
class KnowledgeBase:
    excerpts: tuple[Excerpt, ...]
    unreadable: tuple[str, ...]
    index: tuple[Counter, ...]
    frequencies: Counter

    @classmethod
    def load(cls, directory: Path):
        excerpts = []
        unreadable = []
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in {".pdf", ".txt", ".md", ".markdown"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            source = path.relative_to(directory).as_posix()
            try:
                if path.stat().st_size > MAX_DOCUMENT_BYTES:
                    unreadable.append(source)
                    continue
                if path.suffix.lower() == ".pdf":
                    reader = PdfReader(path)
                    sections = [
                        (f"page {i + 1}", page.extract_text())
                        for i, page in enumerate(reader.pages[:MAX_PDF_PAGES])
                    ]
                else:
                    content = path.read_text(encoding="utf-8-sig")
                    sections = []
                    heading = ""
                    for piece in re.split(r"(?m)^(#{1,6} .+)$", content):
                        if piece.startswith("#") and "\n" not in piece:
                            heading = piece.lstrip("# ").strip()[:100]
                        else:
                            sections.append((heading, piece))
                before = len(excerpts)
                for heading, content in sections:
                    content = content.strip()
                    start = 0
                    while start < len(content):
                        end = min(start + CHUNK_CHARS, len(content))
                        if end < len(content):
                            boundary = content.rfind(" ", start + CHUNK_CHARS // 2, end)
                            if boundary != -1:
                                end = boundary
                        chunk = content[start:end].strip()
                        if chunk:
                            excerpts.append(Excerpt(source, heading, chunk))
                        start = end
                if len(excerpts) == before:
                    unreadable.append(source)
            except (OSError, UnicodeError, PdfReadError, ValueError):
                unreadable.append(source)
        index = tuple(terms(f"{e.source} {e.section} {e.text}") for e in excerpts)
        frequencies = Counter(word for entry in index for word in entry)
        return cls(tuple(excerpts), tuple(unreadable), index, frequencies)

    def retrieve(self, query: str, context: str = "") -> list[Excerpt]:
        weights = {
            word: 1 + math.log((len(self.index) + 1) / (count + 1))
            for word, count in self.frequencies.items()
        }
        query_terms = terms(context)
        query_terms.update({word: 3 for word in terms(query)})
        ranked = []
        for index, entry in enumerate(self.index):
            score = sum(
                min(entry[word], 3) * weights[word] * strength
                for word, strength in query_terms.items()
                if word in entry
            ) / math.sqrt(max(len(entry), 1))
            if score:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [self.excerpts[index] for _, index in ranked[:MAX_EXCERPTS]]
