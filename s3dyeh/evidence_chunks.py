"""Build a retrieval view over immutable passage text and passage-relative offsets."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from .book import normalize_for_search
from .currencies import ARABIC_CURRENCY_NOUNS, CURRENCY_PATTERN
from .evidence_text import sentence_spans
from .partition import optimal_ranges
from .resources import VOCABULARY

_MIN_SECTION_WORDS = 3
_MIN_STANDALONE_WORDS = 6
_MAX_BLOCK_OVERLAP = 3
_MAX_BLOCK_GAP = 36

if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]
_TOKEN = re.compile(r"[+−-]?\d+(?:[.,٫٬]\d+)*[%٪]?|\w+|[^\w\s]")
_PROSE = {"text", "paragraph", "body"}
_END = re.compile(r"""[.!?؟۔…:؛]["'»”’)\]]*$""")
# Keep decimal groups and multi-word units together even for very small targets.
_AMOUNT = re.compile(
    VOCABULARY["amount_pattern"].replace(
        "{currency}", CURRENCY_PATTERN + "|" + "|".join(map(re.escape, sorted(ARABIC_CURRENCY_NOUNS)))
    ),
    re.I,
)


def _count(text: str) -> int:
    return len(_TOKEN.findall(text))


def _long_sentence(text: str, start: int, end: int, target: int) -> Iterator[tuple[int, int, int]]:
    cursor = start
    spans = []
    words = re.compile(r"\S+")
    while word := words.search(text, cursor, end):
        amount = _AMOUNT.match(text, word.start(), end)
        cursor = max(word.end(), amount.end() if amount else word.end())
        # Include any attached punctuation.
        if suffix := words.match(text, cursor, end):
            cursor = suffix.end()
        count = _count(text[word.start() : cursor])
        spans.append((word.start(), cursor, count))
    sizes = [n for _, _, n in spans]
    affinity = [0 if text[b - 1] in "،,؛.!?؟" else 1 for _, b, _ in spans[:-1]]
    for left, right in optimal_ranges(sizes, target, affinity):
        yield spans[left][0], spans[right - 1][1], sum(sizes[left:right])


def _pieces(p: Record, target: int, languages: list[str]) -> Iterator[tuple[int, int, int]]:
    text = p["text"]
    total = _count(text)
    if p["role"] not in _PROSE or total <= target:
        yield 0, len(text), total
        return
    for a, b in sentence_spans(text, languages):
        size = _count(text[a:b])
        if size > target:
            yield from _long_sentence(text, a, b, target)
        else:
            yield a, b, size


def _related(a: Record, b: Record) -> bool:
    if a["id"] == b["id"]:
        return True
    if a["role"] not in _PROSE or a["role"] != b["role"] or a["section_path"] != b["section_path"]:
        return False
    if b["page"] == a["page"] + 1:
        tail = a["text"].rstrip().split("\n")[-1]
        head = b["text"].lstrip()
        # A cover, short label or page number is weak evidence of a continuation.
        words = re.findall(r"[^\W\d_]+", tail)
        if len(words) < (_MIN_SECTION_WORDS if a["section_path"] else _MIN_STANDALONE_WORDS) or _END.search(tail) or tail[-1:].isdigit():
            return False
        if not head or re.match(VOCABULARY["prose_marker_pattern"], head):
            return False
        if re.match(r"^(?:[-(⁽*•]|\d+\s*[-.)])", a["text"].lstrip()):
            return False
        return head[0].isdigit() or bool(re.search("[ء-ي]", words[-1])) == bool(re.match("[ء-ي]", head))
    if a["page"] != b["page"]:
        return False
    if a["locator"] == b["locator"]:
        return True
    left, right = a["bbox"], b["bbox"]
    if left and right:
        overlap = min(left[2], right[2]) - max(left[0], right[0])
        return overlap > 0 and -_MAX_BLOCK_OVERLAP <= right[1] - left[_MAX_BLOCK_OVERLAP] <= _MAX_BLOCK_GAP
    return bool(a["section_path"]) or not _END.search(a["text"].rstrip())


def _groups(passages: list[Record], target: int, languages: list[str]) -> Iterator[list[tuple[Record, int, int]]]:
    run: list[tuple[Record, int, int, int]] = []

    def partition() -> Iterator[list[tuple[Record, int, int]]]:
        affinity = [2 if p is q or not _END.search(p["text"].strip()) else 0 for (p, *_), (q, *_) in zip(run, run[1:])]
        for left, right in optimal_ranges([n for *_, n in run], target, affinity):
            group: list[tuple[Record, int, int]] = []
            for p, a, b, _ in run[left:right]:
                if group and group[-1][0] is p:
                    group[-1] = (p, group[-1][1], b)
                else:
                    group.append((p, a, b))
            yield group

    for p in passages:
        if run and (p.get("requires_review") or not _related(run[-1][0], p)):
            yield from partition()
            run.clear()
        if p.get("requires_review"):
            continue
        for a, b, count in _pieces(p, target, languages):
            run.append((p, a, b, count))
    yield from partition()


def build_sections(out: PreIngestionDocument, key: Callable[..., str]) -> dict[tuple[str, ...], str]:
    """Register document structure independently of whether evidence can be released."""
    sections: dict[tuple[str, ...], str] = {(): out.document["id"]}

    def register(path: tuple[str, ...]) -> str:
        for depth in range(1, len(path) + 1):
            prefix = path[:depth]
            if prefix not in sections:
                sid = "section_" + key(out.document["id"], prefix)
                sections[prefix] = sid
                out.sections.append({"id": sid, "parent_id": sections[prefix[:-1]], "section_path": list(prefix)})
        return sections[path]

    for passage in out.passages:
        register(tuple(passage["section_path"]))
    for table in out.tables:
        table["parent_id"] = register(tuple(table["section_path"]))
    return sections


def build_chunks(out: PreIngestionDocument, key: Callable[..., str]) -> None:
    """Only released passages participate. Navigation never jumps across a held passage."""
    target = out.document["max_chunk_tokens"]
    sections = build_sections(out, key)
    objects = {t["id"]: t for t in [*out.tables, *out.figures]}
    positions = {p["id"]: i for i, p in enumerate(out.passages)}
    sentences = defaultdict(list)
    for sentence in out.sentences:
        sentences[sentence["passage_id"]].append(sentence)
    for group in _groups(out.passages, target, out.document["languages"]):
        first = group[0][0]
        path = tuple(first["section_path"])
        parent = first.get("table_id") or first.get("figure_id") or sections[path]
        if first.get("figure_id") and parent in objects:
            objects[parent]["parent_id"] = sections[path]
        spans = [
            {
                "passage_id": p["id"],
                "start": a,
                "end": b,
                "page": p["page"],
                "source_page": p["source_page"],
                "citation": p["citation"],
            }
            for p, a, b in group
        ]
        cid = "chunk_" + key([(p["id"], a, b) for p, a, b in group])
        text = "\n\n".join(p["text"][a:b] for p, a, b in group)
        kind = "table_row" if "row" in first else "paragraph" if first["role"] in _PROSE else first["role"]
        chunk = {
            "id": cid,
            "parent_id": parent,
            "section_path": list(path),
            "chunk_type": kind,
            "previous_id": None,
            "next_id": None,
            "text": text,
            "normalized_text": normalize_for_search(text),
            "token_count": _count(text),
            "passage_ids": [p["id"] for p, _, _ in group],
            "source_spans": spans,
            "sentence_ids": [],
        }
        if kind == "table_row":
            for index,segment in enumerate(objects.get(parent,{}).get("tableSegments",[])):
                if segment["sourceRowStart"] <= first["row"] < segment["sourceRowEnd"]:
                    chunk["table_segment"] = {"index":index,"sourceRowStart":segment["sourceRowStart"],"sourceRowEnd":segment["sourceRowEnd"]}
                    break
        if chunk["token_count"] > target:
            chunk["oversized"] = True
        if out.chunks:
            prev = out.chunks[-1]
            gap = positions[first["id"]] - positions[prev["passage_ids"][-1]]
            if prev["parent_id"] == parent and gap <= 1 and 0 <= first["page"] - prev["source_spans"][-1]["page"] <= 1:
                prev["next_id"], chunk["previous_id"] = cid, prev["id"]
        out.chunks.append(chunk)
        for p, a, b in group:
            p.setdefault("chunk_ids", []).append(cid)
            for s in sentences[p["id"]]:
                if s["start"] < b and s["end"] > a:
                    chunk["sentence_ids"].append(s["id"])
                    s.setdefault("chunk_ids", []).append(cid)
    rows = {p["id"]: p["chunk_ids"][0] for p in out.retrieval_passages() if "table_id" in p}
    for fact in out.table_facts:
        fact["parent_id"] = rows[fact["passage_id"]]
