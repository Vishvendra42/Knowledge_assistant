"""Regex sentence splitting, sentence-aware chunking, and the tokenizer shared by BM25 and extractive answers."""

import re

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
# PDFs of slides/notes use bullet glyphs instead of full stops, so a bullet also starts a new sentence.
_BULLET = re.compile(r"\s*[•▪●◦■►]\s*")
# Split after . ! ? when the next sentence starts with a capital, digit or opening quote/bracket.
# Requiring a capital avoids most false splits on "e.g. the" or "approx. 5"; it still splits after
# "Dr. Smith", which we accept: a wrong split only moves a chunk boundary slightly.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _wrap_long(sentence: str, max_chars: int) -> list[str]:
    """A 'sentence' longer than a whole chunk is almost always a table or an unpunctuated list,
    not prose. Wrap it at word boundaries so one runaway line can't become a 5,000-char chunk."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for word in sentence.split(" "):
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def split_sentences(text: str, max_chars: int = 800) -> list[str]:
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        for piece in _BULLET.split(paragraph):
            piece = " ".join(piece.split())  # collapse PDF line breaks and runs of spaces
            if not piece:
                continue
            for sentence in _SENTENCE_BOUNDARY.split(piece):
                sentences.extend(_wrap_long(sentence, max_chars))
    return sentences


def build_chunks(sentences: list[str], max_chars: int = 800, overlap: int = 1) -> list[str]:
    """Greedily pack whole sentences into chunks of up to ~max_chars.

    Each new chunk starts with the last `overlap` sentences of the previous one, so a fact that
    straddles a boundary is still fully contained in at least one chunk.
    """
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            # Overlap is a nice-to-have: never let it push the next chunk over budget.
            if current and len(" ".join([*current, sentence])) > max_chars:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    pages: list[tuple[int, str]], max_chars: int = 800, overlap: int = 1
) -> list[tuple[int, str]]:
    """Chunk each page separately so every chunk maps to exactly one page number for citations.
    The cost is that a sentence spanning a page break is split in two; that's rare and harmless."""
    out: list[tuple[int, str]] = []
    for page_no, text in pages:
        sentences = split_sentences(text, max_chars)
        out.extend((page_no, chunk) for chunk in build_chunks(sentences, max_chars, overlap))
    return out
