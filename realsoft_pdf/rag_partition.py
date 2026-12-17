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

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")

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

    def affinity(self, other: Fragment) -> float:
        if not self.scope or self.scope != other.scope:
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


def _partition(parts: list[Fragment], prefix: str, count: Callable[[str], int], limit: int) -> list[str]:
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
            body = parts[start].text + ("\n\n" + body if body else "")
            size = count(prefix + body)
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
        chunks.append(prefix + "\n\n".join(p.text for p in parts[start:end]))
        end = start
    return chunks[::-1]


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
        head += "\n\n" + "".join(lines[:start]).rstrip()
        units = [s for s in lines[start:] if s.strip()]
    else:
        body, sep, cite = body.rpartition("\n\nPDF ")
        if sep:
            tail = sep + cite
        else:
            body = cite
        units = re.findall(r"\S+\s*", body)

    def fits(value: str) -> bool:
        return count(prefix + head + "\n\n" + value.rstrip() + tail) <= limit

    result = []
    current = ""
    for item in units:
        if not fits(current + item):
            if not current or not fits(item):
                raise ValueError(
                    "A RAG label, citation or measurement exceeds the tokenizer budget. Increase max_tokens."
                )
            result.append(head + "\n\n" + current.rstrip() + tail)
            current = ""
        current += item
    if not current:
        raise ValueError("The RAG heading exceeds the tokenizer budget. Increase max_tokens.")
    return [*result, head + "\n\n" + current.rstrip() + tail]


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
        if local == prefix and part.scope and count(local + text) <= limit:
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
