"""Released retrieval records. Keep page evidence and review data in the audit export."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .book import normalize_for_search
from .evidence_search import prepare_search_text, row_text
from .relations import COMPONENT, DENOMINATOR, NUMERATOR
from .semantic_facts import _scoped_units, _unit
from .text_merge import merge_released_text

# Extraction tolerances and evidence requirements.
_MIN_IDENTIFIER_ROW_SPAN = 2
_CHART_SCOPE_FIELDS = 3


if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]


def _line(value: str) -> str:
    return " ".join(value.split())


def _pick(item: Record, *keys: str) -> Record:
    return {key: item[key] for key in keys if key in item}


def table_title(t: Record) -> str:
    """Use the dataset title on continuation pages, excluding trailing unit strips."""
    title = _line(t.get("retrieval_metadata", {}).get("title") or "")
    for raw in reversed([*t.get("caption_text", []), *t.get("unit_text", []), t.get("unit_label", "")]):
        if raw and (_unit(raw) or _scoped_units(raw)):
            title = title.removesuffix(_line(raw)).strip()
    return title


def _parents(t: Record) -> dict[int, str]:
    """An explicit dash list ends at the next unmarked row. Dotted numbers require a matching prefix."""
    parents = {}
    numbered = {}
    heading = None
    for q in t.get("row_quality", []):
        i = q["row"]
        if q["status"] != "ready" or q.get("excluded_columns") or "cells" not in t:
            heading = None
            numbered.clear()
            continue
        row = t["cells"][i]
        if not row:
            continue
        labels = [v.strip() for v in (row[0], row[-1]) if re.search(r"[a-zA-Zء-ي]", v)]
        if not labels:
            heading = None
            continue
        if heading and all(v.startswith(("-", "–")) for v in labels):
            parents[i] = heading
            continue
        heading = None
        if all(re.search(r":\s*[-–]?$", v) for v in labels):
            heading = " / ".join(re.sub(r":\s*[-–]?$", "", _line(v)) for v in labels)
        keys = [re.match(r"^(\d+(?:\.\d+)+)\s*[-–]", v) for v in labels]
        if all(keys) and len({m[1] for m in keys}) == 1:
            key = keys[0][1]
            parent = key.rpartition(".")[0]
            if parent in numbered:
                parents[i] = numbered[parent]
            numbered[key] = " / ".join(re.sub(r"^[\d.]+\s*[-–]\s*", "", _line(v)) for v in labels)
        elif not all(re.match(r"^\d+\s*[-–]", v) for v in labels):
            numbered.clear()
    return parents


def prepare_context(tables: list[Record], passages: list[Record], title: str) -> None:
    """Separate row hierarchy from captions, redundant periods and units."""
    if not passages:
        return
    context = {}
    for t in tables:
        caption = table_title(t)
        replace = {_line(s) for s in t.get("caption_text", [])} if caption else set()
        context[t["id"]] = (caption, replace, _parents(t) if not t.get("hierarchy") else {})
    for p in passages:
        if p.get("table_id") not in context or p.get("requires_review"):
            continue
        caption, replaced, parents = context[p["table_id"]]
        parts = [caption] if caption and caption != title else []
        for text in p.get("row_context", []):
            value = _line(text)
            if not value or value in replaced or value == title or value == str(p.get("year", "")):
                continue
            if not _unit(text) and not _scoped_units(text):
                parts.append(value)
        if parent := parents.get(p["row"]):
            parts.append(parent)
        p["retrieval_context"] = list(dict.fromkeys(parts))


def _identifiers(tables: list[Record], labels: dict, rows: dict) -> None:
    """Share a code only across the explicit vertical span of its source cell."""
    for t in tables:
        tid = t["id"]
        for r, c, h, w in t.get("cellSpans", []):
            key = (tid, r, c)
            if w != 1 or h < _MIN_IDENTIFIER_ROW_SPAN or key not in labels or r + h > len(t.get("cells", [])):
                continue
            for i in range(r + 1, r + h):
                if (tid, i) not in rows or c in rows[tid, i].get("excluded_columns", []):
                    break
                if c >= len(t["cells"][i]) or t["cells"][i][c].strip():
                    break
                labels[tid, i, c] = labels[key]
    for (tid, r, c), label in labels.items():
        p = rows[tid, r]
        entry = _pick(label, "row", "column", "value", "column_path")
        p.setdefault("identifiers", []).append(entry)


def _prose(passages: list[Record], tables: list[Record], title: str, notes: set[str], compact: bool) -> list[Record]:
    context = {(t.get("source_page"), loc) for t in tables for loc in t.get("context_locators", [])}
    headings = {s for p in passages if p["role"] != "paragraph_title" and not (compact and p.get("text_recovery")) for s in p.get("section_path", [])}
    links = {p["source_page"] for p in passages if re.fullmatch(r"(?:https?://|www\.)\S+", p["text"].strip(), re.I)}
    repeated = {}
    kept = []
    last = None
    for p in passages:
        previous, last = last, None
        if "table_id" in p:
            kept.append(p)
            continue
        if compact and p.get("text_recovery"):
            kept.append(p)
            continue
        text = _line(p["text"])
        if p["id"] in notes:
            p["context_only"] = True
        elif (
            not text
            or text == title
            or "figure_id" in p
            or p["role"] in {"doc_title", "header", "footer", "page_number", "qr_code"}
            or (p["source_page"], p.get("locator")) in context
            or (
                p["source_page"] in links
                and text.endswith((":", "："))
                and re.search(r"\b(?:data portal|بوابة البيانات)\b", text, re.I)
            )
            or (p["role"] == "paragraph_title" and p["text"] in headings)
            or re.fullmatch(r"(?:https?://|www\.)\S+", text, re.I)
        ):
            continue
        if compact:
            kept.append(p)
            continue
        if (
            p["role"] in {"text", "footnote"}
            and not p.get("context_only")
            and re.match(r"^[⁽(]?[⁰¹²³⁴⁵⁶⁷⁸⁹\d]+[⁾)]", text)
        ):
            key = (tuple(p["section_path"]), text)
            if key in repeated:
                repeated[key].setdefault("also_on", []).append(_pick(p, "id", "source_page", "citation"))
                continue
            repeated[key] = p
        if p["role"] == "text" and not p.get("context_only"):
            if (
                previous
                and previous["source_page"] == p["source_page"]
                and previous["section_path"] == p["section_path"]
                and (
                    previous["text"].endswith(("،", ","))
                    and not text.startswith(("•", "-"))
                    or re.fullmatch(r"\([A-Z]{2,12}\)\.?", text)
                )
            ):
                previous["text"] += " " + text
                previous.setdefault("continuations", []).append(_pick(p, "id", "citation", "locator"))
                previous["normalized_text"] = normalize_for_search(previous["text"])
                continue
            last = p
        kept.append(p)
    return kept


def release(index: PreIngestionDocument, tables: list[Record], *, compact: bool = False) -> dict[str, Record]:
    """Use released passages and cell checks, never the raw table or review appendix."""
    table_ids = {t["id"] for t in tables}
    blocked = set()
    excluded = defaultdict(set)
    for table in tables:
        tid = table["id"]
        if table.get("requires_review") and table.get("review_scope") != "partial":
            blocked.add(tid)
        for row in table.get("row_quality", []):
            key = tid, row["row"]
            if row["status"] == "withheld":
                blocked.add(key)
            excluded[key].update(row.get("excluded_columns", []))
    passages = {}
    for p in index.retrieval_passages():
        tid = p.get("table_id")
        key = tid, p.get("row")
        if tid in blocked or key in blocked:
            continue
        if p.get("review_status") == "withheld":
            continue
        if tid:
            if tid not in table_ids:
                raise ValueError("Missing table for a source passage")
            excluded[key].update(p.get("excluded_columns", []))
        item = {**p, **{k: list(p[k]) for k in ("also_on", "continuations", "identifiers") if k in p}}
        if tid and excluded[key]:
            item["excluded_columns"] = sorted(excluded[key])
        if compact and tid:
            item["retrieval_context"] = item["row_context"]
        passages[p["id"]] = item
    labels = {}
    rows = {(p["table_id"], p["row"]): p for p in passages.values() if "table_id" in p}
    facts = []
    period_labels = {n["id"] for n in index.knowledge_graph["nodes"] if n.get("period_label")}
    for f in index.table_facts:
        p = passages.get(f["passage_id"])
        if not p or f.get("requires_review"):
            continue
        if (f["table_id"], f["row"]) != (p.get("table_id"), p.get("row")):
            raise ValueError("Fact and source passage disagree")
        if f["column"] in excluded[f["table_id"], f["row"]] or f.get("confidence") == 0:
            continue
        if "numeric_value" not in f:
            if f.get("identifier"):
                labels[f["table_id"], f["row"], f["column"]] = f
            continue
        if f.get("source_page") != p["source_page"]:
            raise ValueError("Fact and source page disagree")
        if f.get("status_passage_id") and f["status_passage_id"] not in passages:
            continue
        if not compact and not f.get("embedding_text"):
            raise ValueError("Regenerate the S3dyeh pre-ingestion export with semantic facts enabled")
        if f["id"] not in period_labels:
            facts.append(f)
    title = index.document.get("title", "")
    prepare_context(tables, [p for p in rows.values() if "retrieval_context" not in p], title)
    _identifiers(tables, labels, rows)
    notes = {f["status_passage_id"] for f in facts if f.get("status_passage_id")}
    source_passages = [dict(p) for p in passages.values()] if index.text_reviews else []
    index.passages = _prose(list(passages.values()), tables, title, notes, compact)
    if index.text_reviews and not compact and not index.text_merge:
        index.passages, index.text_merge = merge_released_text(index.passages, source_passages, index.text_reviews, index.document)
    index.table_facts = facts
    if compact:
        for p in index.passages:
            p["normalized_text"] = normalize_for_search(p["text"])
        index.table_facts = [dict(f) for f in facts]
        prepare_search_text(index)
    return {p["id"]: p for p in index.passages}


def _graph(graph: Record, facts: set[str], tables: set[str]) -> Record:
    """Keep only the links consumed by the statistical graph and annual comparisons."""
    direct = {"previous_year", COMPONENT, NUMERATOR, DENOMINATOR}
    edges = []
    ids = set()
    for edge in graph["edges"]:
        src, dst, kind = edge["source"], edge["target"], edge["type"]
        if (
            (kind in direct and src in facts and dst in facts)
            or (kind == "in_series" and src in facts)
            or (kind == "continues" and src in tables and dst in tables)
        ):
            edges.append(edge)
            ids.update((src, dst))
    nodes = [_pick(n, "id", "type") for n in graph["nodes"] if n["id"] in ids]
    return {"nodes": nodes, "edges": edges}


def chart_scopes(figures: list[Record]) -> list[Record]:
    """Describe the labelled time axis only. Estimated chart points never become facts."""
    scopes = []
    for fig in figures:
        kind = fig.get("verification", {}).get("kind")
        if kind not in ("line", "bar", "pie"):
            continue
        lines = fig.get("text", "").splitlines()
        axis = [int(v) for v in lines if re.fullmatch(r"(?:19|20)\d\d", v.strip())]
        if not axis or (len(axis) > 1 and sorted(axis) != list(range(min(axis), max(axis) + 1))):
            continue
        scope = _pick(fig, "id", "source_page", "citation")
        if len(scope) == _CHART_SCOPE_FIELDS:
            scopes.append(dict(scope, kind=kind, title=_line(" ".join(lines[:2])), years=sorted(axis)))
    return scopes


def retrieval_export(doc: PreIngestionDocument) -> Record:
    """A portable released projection with page-text recovery provenance and audit."""
    data = doc.to_dict()
    index = replace(doc)
    passages = release(index, doc.tables)
    fact_ids = {f["id"] for f in index.table_facts}
    numeric_rows = defaultdict(list)
    for f in index.table_facts:
        numeric_rows[f["passage_id"]].append(f)
    numeric_tables = {f["table_id"] for f in doc.table_facts if "numeric_value" in f}
    output = []
    for p in passages.values():
        tid = p.get("table_id")
        numeric = p["id"] in numeric_rows
        if tid and not numeric and (tid in numeric_tables or p.get("excluded_columns")):
            continue
        q = _pick(
            p,
            "id",
            "role",
            "source_page",
            "citation",
            "section_path",
            "table_id",
            "row",
            "confidence",
            "identifiers",
            "context_only",
            "continuations",
            "also_on",
            "excluded_columns",
            "text_recovery",
        )
        if p.get("text_recovery") and p.get("bbox"):
            q["bbox"] = p["bbox"]
        if tid:
            q["row_context"] = p["retrieval_context"]
        q["text"] = row_text(p, numeric_rows[p["id"]]) if numeric else p["text"]
        output.append(q)
    tids = {p["table_id"] for p in output if "table_id" in p}
    tables = []
    for t in doc.tables:
        if t["id"] not in tids:
            continue
        meta = _pick(t.get("retrieval_metadata", {}), "ref", "dataset_id")
        meta["title"] = table_title(t)
        tables.append(dict(_pick(t, "id", "source_page", "citation", "column_paths", "source_recovery"), retrieval_metadata=meta))
    facts = [
        {
            k: v
            for k, v in f.items()
            if k
            not in {
                "row_labels",
                "entity",
                "entity_row",
                "entity_column",
                "parent_id",
                "source_column_path",
                "value_bbox",
                "ascii_value",
                "embedding_text",
                "embedding_text_en",
            }
        }
        for f in index.table_facts
    ]
    analytics = dict(doc.analytics)
    if analytics:
        offsets = defaultdict(list)
        observations = []
        for o in analytics["observations"]:
            if o["fact_id"] in fact_ids:
                offsets[o["measure_id"]].append(len(observations))
                observations.append(o)
        analytics.update(observations=observations, measure_index=dict(offsets))
    # Retain source grids and all model readings, including candidates that did not
    # pass release checks. The RAG stores this appendix as evidence for review.
    visual_audit = {"tables": doc.tables, "figures": doc.figures, "reviews": doc.visual_reviews}
    return {
        **_pick(data, "schema", "schema_version", "document"),
        "profile": "retrieval",
        "chart_scopes": chart_scopes(doc.figures),
        "tables": tables,
        "passages": output,
        "table_facts": facts,
        "analytics": analytics,
        "knowledge_graph": _graph(doc.knowledge_graph, fact_ids, tids),
        **({"text_review_audit": {"reviews": doc.text_reviews, "decisions": index.text_merge}} if doc.text_reviews else {}),
        **({"visual_evidence_audit": visual_audit} if any(visual_audit.values()) else {}),
    }
