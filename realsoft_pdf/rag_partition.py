"""Model-token constrained segmentation of released Markdown evidence."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from .evidence_chunks import _AMOUNT
from .evidence_text import sentence_spans

if TYPE_CHECKING:
    from tokenizers import Tokenizer


@lru_cache(maxsize=2)
def _load(path: Path, modified: int) -> Tokenizer:
    from tokenizers import Tokenizer

    try:
        encoder = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise ValueError(f"Cannot load RAG tokenizer from {path}") from exc
    # A tokenizer saved with truncation enabled would undercount long inputs.
    encoder.no_truncation()
    encoder.no_padding()
    return encoder


@dataclass(frozen=True)
class RagChunking:
    """Offline tokenizer and final input budget, including special tokens."""

    tokenizer_path: str | Path
    max_tokens: int = 1024
    prefix: str = ""
    merge: bool = True
    parallel_context: bool = True

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not isinstance(self.merge, bool) or not isinstance(self.parallel_context, bool):
            raise ValueError("merge and parallel_context must be booleans")

    @classmethod
    def configured(cls) -> RagChunking | None:
        path = os.environ.get("REALSOFT_PDF_RAG_TOKENIZER")
        if not path:
            return None
        return cls(path, int(os.environ.get("REALSOFT_PDF_RAG_MAX_TOKENS", "1024")))

    def counter(self) -> tuple[Callable[[str], int], int]:
        # Keep the snapshot directory. Cached tokenizer files may be links
        # to content-addressed blobs without their sibling model metadata.
        path = Path(self.tokenizer_path).expanduser().absolute()
        encoder = _load(path, path.stat().st_mtime_ns)
        limit = self.max_tokens
        for file, key in (
            ("tokenizer_config.json", "model_max_length"),
            ("sentence_bert_config.json", "max_seq_length"),
        ):
            metadata = path.with_name(file)
            if metadata.is_file():
                value = json.loads(metadata.read_bytes()).get(key)
                if type(value) is int and value > 0:
                    limit = min(limit, value)

        @lru_cache(maxsize=256)
        def count(text: str) -> int:
            return len(encoder.encode(self.prefix + text, add_special_tokens=True).ids)

        return count, limit


@dataclass(frozen=True)
class Fragment:
    """One independently cited passage with private grouping evidence."""

    text: str
    scope: tuple = ()
    origin: str = ""
    facts: frozenset[str] = frozenset()
    related: frozenset[str] = frozenset()
    entities: frozenset[str] = frozenset()
    row: int | None = None

    def affinity(self, other: Fragment) -> float:
        if not self.scope or self.scope != other.scope:
            return 0.0
        if self.row is not None and other.row is not None and other.row not in (self.row, self.row + 1):
            return 0.0
        if self.origin and self.origin == other.origin:
            return 1.0
        # Fraction of observations directly connected across the boundary.
        hits = (self.related & other.facts) | (other.related & self.facts)
        overlap = self.entities & other.entities
        if not (hits or overlap):
            return 0.0
        coverage = len(hits) / max(1, len(self.facts | other.facts))
        similarity = len(overlap) / max(1, len(self.entities | other.entities))
        return (1 + max(coverage, similarity)) / 2


def _partition(
    parts: list[Fragment], prefix: str, count: Callable[[str], int], limit: int, *, join: str = "\n\n", tail: str = ""
) -> list[str]:
    """Shortest path in a DAG of ordered candidate segments.

    Minimize sum of squared capacity usage, severed relation strengths and
    within-segment dissimilarities. No fixed length, window or overlap.
    An edge with zero evidence of continuity is a mandatory boundary.
    """
    costs = [0.0]
    back = [0]
    links = [0.0] + [a.affinity(b) for a, b in zip(parts, parts[1:])]
    for end in range(1, len(parts) + 1):
        best = (float("inf"), end)
        drift = 0.0
        body = ""
        for start in range(end - 1, -1, -1):
            if body:
                if not links[start + 1]:
                    break
                drift += 1 - links[start + 1]
            body = parts[start].text + (join + body if body else "")
            size = count(prefix + body + tail)
            if size > limit:
                break
            loss = costs[start] + links[start] + drift + (size / limit) ** 2
            best = min(best, (loss, start))
        if best[1] == end:
            raise ValueError("A single RAG evidence unit exceeds the configured token limit")
        costs.append(best[0])
        back.append(best[1])
    chunks = []
    end = len(parts)
    while end:
        start = back[end]
        chunks.append(prefix + join.join(p.text for p in parts[start:end]) + tail)
        end = start
    return chunks[::-1]


def _long_sentence(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Find word boundaries only within a sentence that cannot fit on its own."""
    words = []
    cursor = 0
    non_space = re.compile(r"\S+")
    while word := non_space.search(text, cursor):
        start = word.start()
        amount = _AMOUNT.match(text, start)
        cursor = max(word.end(), amount.end() if amount else start)
        if punctuation := non_space.match(text, cursor):
            cursor = punctuation.end()
        words.append((start, cursor))
    pieces = []
    left = 0
    while left < len(words):
        low, high = left, len(words)
        while low < high:
            mid = (low + high + 1) // 2
            if fits(text[words[left][0] : words[mid - 1][1]]):
                low = mid
            else:
                high = mid - 1
        if low == left:
            raise ValueError("An indivisible word or measurement exceeds the tokenizer budget")
        pieces.append(text[words[left][0] : words[low - 1][1]])
        left = low
    return pieces


def _split(text: str, prefix: str, count: Callable[[str], int], limit: int) -> list[str]:
    """Keep source context on each piece of an oversized row or paragraph."""
    head, _, body = text.partition("\n\n")
    while body.startswith("### "):
        label, _, body = body.partition("\n\n")
        head += "\n\n" + label
    # Preserve all column labels above a table, or the full shared metadata
    # above a list. For narrative passages retain the final PDF locator.
    lines = body.splitlines(keepends=True)
    start = next(
        (i for i, s in enumerate(lines) if s.startswith("- ") or re.fullmatch(r"[-| :]+\n?", s) and "|" in s), None
    )
    tail = ""
    if start is not None:
        start += int(not lines[start].startswith("- "))
        if start:
            head += "\n\n" + "".join(lines[:start]).rstrip()
        units = [s.rstrip("\n") for s in lines[start:] if s.strip()]
        join = "\n"
    else:
        body, sep, cite = body.rpartition("\n\nPDF ")
        if sep:
            tail = sep + cite
        else:
            body = cite
        units = []
        join = " "

        def fits(value: str) -> bool:
            return count(prefix + head + "\n\n" + value + tail) <= limit

        for a, b in sentence_spans(body, ["ar", "en"]):
            sentence = body[a:b]
            units.extend([sentence] if fits(sentence) else _long_sentence(sentence, fits))
    if not units or any(count(prefix + head + "\n\n" + s + tail) > limit for s in units):
        raise ValueError("A RAG label, citation or measurement exceeds the tokenizer budget. Increase max_tokens.")
    # All these units belong to the same passage. Charge shared metadata,
    # including the exact column header, on every candidate in the graph.
    fragments = [Fragment(s, ("continuation",), "same") for s in units]
    return _partition(fragments, head + "\n\n", lambda s: count(prefix + s), limit, join=join, tail=tail)


def plan(
    sections: list[str | Fragment], source: str, protect: Callable[[str], str], settings: RagChunking
) -> list[str]:
    """Optimize final escaped Markdown, with the title charged once per chunk."""
    count, limit = settings.counter()
    prefix = protect(source) + "\n\n" if source else ""
    pending = []
    output = []
    for section in sections:
        part = section if isinstance(section, Fragment) else Fragment(section)
        if not part.text.strip():
            continue
        text = protect(part.text)
        local = "" if text.startswith("# ") else prefix
        if settings.merge and local == prefix and part.scope and count(local + text) <= limit:
            pending.append(replace(part, text=text))
            continue
        if pending:
            output.extend(_partition(pending, prefix, count, limit))
            pending = []
        if count(local + text) > limit:
            output.extend(local + s for s in _split(text, local, count, limit))
        else:
            output.append(local + text)
    if pending:
        output.extend(_partition(pending, prefix, count, limit))
    return output
