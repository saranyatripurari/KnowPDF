"""Configurable overlapping text chunker preserving exact PDF page numbers."""

from dataclasses import dataclass
from typing import List


@dataclass
class TextChunk:
    """Single overlapping chunk tied strictly to its source page."""

    chunk_index: int
    page_number: int
    text: str


class TextChunker:
    """Splits page text into meaningful overlapping chunks.

    Each chunk stays strictly within its originating page so page citations
    remain 100% accurate and are never blended or guessed.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._separators = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")

    def chunk_page(
        self, text: str, page_number: int, start_chunk_index: int = 0
    ) -> List[TextChunk]:
        """Split a single page's cleaned text into overlapping chunks."""
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        if len(cleaned) <= self.chunk_size:
            return [
                TextChunk(
                    chunk_index=start_chunk_index,
                    page_number=page_number,
                    text=cleaned,
                )
            ]

        chunks: List[TextChunk] = []
        total_len = len(cleaned)
        start = 0
        idx = start_chunk_index

        while start < total_len:
            end = min(start + self.chunk_size, total_len)

            if end < total_len:
                end = self._find_best_split_boundary(cleaned, start, end)

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_index=idx,
                        page_number=page_number,
                        text=piece,
                    )
                )
                idx += 1

            if end >= total_len:
                break

            # Advance with overlap, always making forward progress.
            next_start = max(start + 1, end - self.chunk_overlap)
            # Snap next_start to the beginning of a word when possible.
            if next_start < total_len and not cleaned[next_start - 1].isspace():
                next_space = cleaned.find(" ", next_start, end)
                if next_space != -1 and next_space + 1 < end:
                    next_start = next_space + 1

            start = next_start

        return chunks

    def _find_best_split_boundary(self, text: str, start: int, end: int) -> int:
        """Look backwards from `end` to split cleanly at a paragraph/sentence/word boundary."""
        window_start = start + int((end - start) * 0.5)
        for separator in self._separators:
            pos = text.rfind(separator, window_start, end)
            if pos != -1:
                split_at = pos + len(separator)
                # Keep punctuation/space excluded cleanly after stripping.
                if split_at > window_start:
                    return split_at
        return end
