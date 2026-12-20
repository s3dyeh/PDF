"""A document-local graph of released evidence. No models or network required."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from decimal import Decimal, localcontext
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from . import defaults
from .book import search_key
from .charts import chart_period
from .relations import COMPONENT, DENOMINATOR, NUMERATOR, RATIO_OPERANDS
from .resources import message
from .statistical_checks import year

# Extraction tolerances and evidence requirements.
_MIN_PERIOD_LABEL_MATCHES = 2
_MIN_GRAPH_PERIOD_MEMBERS = 2


if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]
Graph = dict[str, list[Record]]
Coord = tuple[str, int, int]
_SUMS = {
    "gender_total",
    "nationality_total",
    "monthly_total",
    "column_total",
    "continued_column_total",
    "hierarchical_column_total",
    "airport_total",
    "grouped_column_total",
}
_SHARED = {
    "same_series": "in_series",
    "same_row": "in_row",
    "same_subject": "has_subject",
    "same_measure": "has_measure",
    "same_year": "in_year",
    "same_unit": "has_unit",
    "same_status": "has_status",
}
_FORWARD = {
    "previous_year": "previous_year",
    "components": COMPONENT,
    "numerator": NUMERATOR,
    "denominator": DENOMINATOR,
}
_REVERSE = {
    "next_year": "previous_year",
    "totals": COMPONENT,
    "as_numerator": NUMERATOR,
    "as_denominator": DENOMINATOR,
}


def _fields(item: Record, *keys: str) -> Record:
    return {k: item[k] for k in keys if k in item}


def _series_key(f: Record, row_labels: list[tuple[int, str]]) -> tuple | None:
    """Require one explicit time axis. Caption dates alone do not establish a series."""
    period = f.get("year")
    if not period:
        return None
    headings = [year(re.sub(r"\(\d{1,2}\)$", "", s.strip())) for s in f["column_path"]]
    dates = [y for y in headings if y is not None]
    if dates == [period] and "year_row" not in f:
        axis = (
            "row",
            f["row"],
            tuple(search_key(s) for s, y in zip(f["column_path"], headings, strict=True) if y is None),
        )
    elif not dates and "year_row" in f:
        # A vertical series must retain the column, section and every non-year dimension.
        axis = (
            "column",
            f["column"],
            tuple(row_labels),
            tuple(f.get("ancestor_rows", [])),
            f.get("section_row"),
            f.get("parent_section_row"),
        )
    else:
        return None
    return (
        f["table_id"],
        axis,
        search_key(f.get("subject_ar", "")),
        search_key(f.get("subject_en", "")),
        f.get("gender"),
        f.get("nationality"),
        f.get("age_group"),
        f.get("unit_kind"),
        f.get("unit_en", f.get("unit")),
        f.get("currency"),
        f.get("scale"),
    )


def _period_labels(rows: dict[str, list[Record]], widths: dict[str, int]) -> set[str]:
    """Detect repeated year headers and mirrored year labels using released cells only."""
    marked = set()
    for cells in rows.values():
        matches = [f for f in cells if f.get("year") and year(f["value"]) == f["year"]]
        if len(matches) < _MIN_PERIOD_LABEL_MATCHES:
            continue
        if len(matches) == len(cells) and len({f["year"] for f in matches}) > 1:
            marked.update(f["id"] for f in matches)
        first, last = matches[0], matches[-1]
        if (
            first["column"] == 0
            and last["column"] == widths[first["table_id"]] - 1
            and first.get("year_row") == first["row"]
            and first["year"] == last["year"]
        ):
            marked.update((first["id"], last["id"]))
    return marked


class _Builder:
    def __init__(self, doc: PreIngestionDocument, key: Callable[..., str]) -> None:
        self.doc = doc
        self.key = key
        self.nodes: dict[str, Record] = {}
        self.edges: list[Record] = []
        self.released = {p["id"]: p for p in doc.retrieval_passages()}
        self.cells: dict[Coord, Record] = {}
        self.period_labels: set[str] = set()
        self.series: dict[tuple, list[Record]] = defaultdict(list)

    def node(self, uid: str, kind: str, **data: Any) -> str:
        if uid not in self.nodes:
            self.nodes[uid] = {"id": uid, "type": kind, **data}
        return uid

    def link(self, source: str, relation: str, target: str, **fields: Any) -> None:
        self.edges.append({"source": source, "type": relation, "target": target, **fields})

    def structure(self) -> None:
        doc = self.doc
        self.node(doc.document["id"], "document")
        for section in doc.sections:
            self.node(section["id"], "section", label=section["section_path"][-1])
            self.link(section["id"], "part_of", section["parent_id"])
        released_tables = {p["table_id"] for p in self.released.values() if "table_id" in p}
        for table in doc.tables:
            if table["id"] not in released_tables or "parent_id" not in table:
                continue
            tid = self.node(table["id"], "table", **_fields(table, "source_page", "citation", "locator"))
            self.link(tid, "part_of", table["parent_id"])
            prev = table.get("part", {}).get("previous_table_id")
            if prev in self.nodes:
                self.link(tid, "continues", prev)
        rows = {(p["table_id"], p["row"]): p["chunk_ids"][0] for p in self.released.values() if "row" in p}
        figures = {fig["id"]: fig for fig in doc.figures}
        for chunk in doc.chunks:
            cid = chunk["id"]
            p = self.released[chunk["passage_ids"][0]]
            if "row" in p:
                self.node(cid, "row", row=p["row"], passage_id=p["id"])
                self.link(cid, "part_of", p["table_id"])
                if ancestors := p.get("ancestor_rows"):
                    parent = rows.get((p["table_id"], ancestors[-1]))
                    if parent:
                        self.link(cid, "child_of", parent)
            else:
                self.node(cid, "chunk", chunk_type=chunk["chunk_type"])
                # A figure chunk retains the figure as its direct parent.
                if (fid := p.get("figure_id")) and fid not in self.nodes:
                    figure = figures[fid]
                    self.node(fid, "figure", **_fields(figure, "source_page", "citation", "locator"))
                    self.link(fid, "part_of", figure["parent_id"])
                self.link(cid, "part_of", chunk["parent_id"])

    def dimension(self, fid: str, relation: str, kind: str, identity: Any, **data: Any) -> None:
        uid = kind + "_" + self.key(self.doc.document["id"], identity)
        self.link(fid, relation, self.node(uid, kind, **data))

    def facts(self) -> None:
        scopes = {tid: ds["id"] for ds in self.doc.analytics["datasets"] for tid in ds["table_ids"]}
        labels = defaultdict(list)
        rows = defaultdict(list)
        for f in self.doc.table_facts:
            if f["passage_id"] not in self.released:
                continue
            if "numeric_value" not in f:
                if year(f["value"]) is None:
                    labels[f["passage_id"]].append((f["column"], search_key(f["value"])))
                continue
            self.cells[f["table_id"], f["row"], f["column"]] = f
            rows[f["passage_id"]].append(f)
        widths = {t["id"]: len(t["column_paths"]) for t in self.doc.tables}
        self.period_labels = _period_labels(rows, widths)
        for f in self.cells.values():
            fid = self.node(
                f["id"],
                "fact",
                **_fields(
                    f,
                    "value",
                    "numeric_value",
                    "normalized_value",
                    "confidence",
                    "source_page",
                    "citation",
                    "passage_id",
                    "column",
                    "row",
                ),
            )
            self.link(fid, "in_row", f["parent_id"])
            if fid in self.period_labels:
                self.nodes[fid]["period_label"] = True
                self.dimension(fid, "in_year", "year", f["year"], year=f["year"])
                continue
            if subject := _fields(f, "subject_ar", "subject_en"):
                identity = {k: search_key(v) for k, v in subject.items()}
                self.dimension(fid, "has_subject", "subject", identity, **subject)
            if measure := f.get("measure"):
                scope = scopes.get(f["table_id"], f["table_id"])
                self.dimension(fid, "has_measure", "measure", (scope, search_key(measure)), label=measure)
            if period := f.get("year"):
                self.dimension(fid, "in_year", "year", period, year=period)
            if "unit_kind" in f:
                unit = _fields(f, "unit_kind", "unit_ar", "unit_en", "currency", "scale")
                self.dimension(fid, "has_unit", "unit", unit, **unit)
            if (status := f.get("data_status")) and (note := self.released.get(f.get("status_passage_id"))):
                self.dimension(fid, "has_status", "status", status, label=status)
                for chunk in note["chunk_ids"]:
                    self.link(fid, "supported_by", chunk, passage_id=note["id"], marker=f["status_marker"])
            row_labels = dict(labels[f["passage_id"]])
            for label in f.get("row_labels", []):
                row_labels.setdefault(label["column"], search_key(label["value"]))
            if group := _series_key(f, sorted(row_labels.items())):
                self.series[group].append(f)

    def periods(self) -> None:
        for group, members in self.series.items():
            if len(members) < _MIN_GRAPH_PERIOD_MEMBERS or len({f["year"] for f in members}) != len(members):
                continue
            sid = self.node("series_" + self.key(group), "series")
            ordered = sorted(members, key=lambda f: f["year"])
            for f in ordered:
                self.link(f["id"], "in_series", sid)
            for prior, current in pairwise(ordered):
                if current["year"] != prior["year"] + 1:
                    continue
                change = {}
                if "normalized_value" in current and "normalized_value" in prior:
                    with localcontext() as ctx:
                        ctx.prec = defaults.DECIMAL_PRECISION
                        delta = Decimal(current["normalized_value"]) - Decimal(prior["normalized_value"])
                    change["normalized_change"] = format(delta, "f")
                self.link(current["id"], "previous_year", prior["id"], **change)

    def calculations(self) -> None:
        # Only the table owning a check emits it. Earlier pages may carry
        # linked copies for quarantine purposes. Never publish a partial sum.
        for table in self.doc.tables:
            tid = table["id"]
            for i, check in enumerate(table["checks"]):
                rule = check["rule"]
                if check["status"] not in {"exact", "rounded"} or rule not in _SUMS | {"female_share"}:
                    continue
                target = self.cells.get((tid, *check["target"]))
                sources = [*check.get("prior_operands", []), {"table_id": tid, "operands": check["operands"]}]
                parts = [self.cells.get((src["table_id"], *pos)) for src in sources for pos in src["operands"]]
                if not target or not parts or not all(parts):
                    continue
                if rule == "female_share" and len(parts) != len(RATIO_OPERANDS):
                    continue
                if any(f["id"] in self.period_labels for f in [target, *parts]):
                    continue
                # Arithmetic alone cannot make two currencies or scales comparable.
                amounts = parts if rule == "female_share" else [target, *parts]
                if len({(f.get("unit_kind"), f.get("currency"), f.get("scale")) for f in amounts}) > 1:
                    continue
                for offset, part in enumerate(parts):
                    relation = RATIO_OPERANDS[offset] if rule == "female_share" else COMPONENT
                    self.link(target["id"], relation, part["id"], rule=rule, status=check["status"], check_index=i)

    def dimensions(self) -> None:
        """Reuse fact IDs as observation nodes. Shared members avoid pairwise comparison edges."""
        a = self.doc.analytics
        for ds in a["datasets"]:
            uid = self.node(ds["id"], "dataset", label=ds["label"])
            for tid in ds["table_ids"]:
                if tid in self.nodes:
                    self.link(tid, "part_of_dataset", uid)
        for collection, kind in (("dimensions", "dimension"), ("measures", "metric")):
            for record in a[collection]:
                uid = self.node(record["id"], kind, label=record["label"])
                self.link(uid, "part_of", record["dataset_id"])
        for m in a["dimension_members"]:
            uid = self.node(m["id"], "dimension_member", label=m["label"])
            self.link(uid, "member_of", m["dimension_id"])
            if "parent_id" in m:
                self.link(uid, "child_of", m["parent_id"])
        for obs in a["observations"]:
            if "issue" in obs:
                continue
            fid = obs["fact_id"]
            self.link(fid, "measures", obs["measure_id"])
            for dim, member in obs["dimensions"].items():
                self.link(fid, "has_dimension", member, dimension_id=dim)

    def references(self) -> None:
        """Connect released source contexts, checked figures and exact text mentions."""
        contexts = defaultdict(list)
        for p in self.released.values():
            if "start" in p:
                contexts[p["page"], p["locator"]].extend(p["chunk_ids"])
        for obj in [*self.doc.tables, *self.doc.figures]:
            if obj["id"] not in self.nodes:
                continue
            chunks = dict.fromkeys(cid for loc in obj.get("context_locators", []) for cid in contexts[obj["page"], loc])
            for cid in chunks:
                self.link(obj["id"], "has_context", cid)
        tables = {t["locator"]: t for t in self.doc.tables if t["id"] in self.nodes and not t["requires_review"]}
        for fig in self.doc.figures:
            if fig["id"] not in self.nodes or fig.get("requires_review") or "verification" not in fig:
                continue
            for loc in dict.fromkeys(fig.get("source_tables", [])):
                if loc in tables:
                    self.link(fig["id"], "derived_from", tables[loc]["id"])
            data = fig.get("chart_data", {})
            if fig["role"] == "map" and len(fig.get("source_tables", [])) == 1:
                source = tables.get(fig["source_tables"][0])
                if source:
                    for item in data.get("observations", []):
                        f = self.cells.get((source["id"], item["source_row"], item["source_column"]))
                        if f and f["value"] == item["value"] and f["id"] not in self.period_labels:
                            self.link(fig["id"], "depicts_fact", f["id"], sector=item["sector"])
            for i, series in enumerate(data.get("series", [])):
                if series.get("method") != "source_table":
                    continue
                for ref, period, value in zip(series["sources"], data["categories"], series["values"], strict=True):
                    t = tables.get(ref["locator"])
                    if not t:
                        continue
                    matches = [
                        self.cells.get((t["id"], ref["row"] - 1, c))
                        for c, path in enumerate(t["column_paths"])
                        if any((chart_period(s) or str(year(s))) == period for s in path)
                    ]
                    hits = [f for f in matches if f and f["value"] == value and f["id"] not in self.period_labels]
                    if len(hits) == 1:
                        self.link(fig["id"], "depicts_fact", hits[0]["id"], series=i, period=period)
        sentences = {s["id"]: s for s in self.doc.sentences}
        for entity in self.doc.semantic["entities"]:
            self.node(entity["id"], "term", label=entity["label"])
            for mid in entity["member_candidates"]:
                self.link(entity["id"], "matches_label", mid)

        def ensure_sentence(sid: str) -> None:
            sentence = sentences[sid]
            if sid not in self.nodes:
                self.node(sid, "sentence", passage_id=sentence["passage_id"])
                for cid in sentence["chunk_ids"]:
                    self.link(sid, "part_of", cid)

        for m in self.doc.semantic["mentions"]:
            sid = m["sentence_id"]
            ensure_sentence(sid)
            self.link(sid, "mentions", m["entity_id"], start=m["start"], end=m["end"])
        for claim in self.doc.semantic["claims"]:
            uid = self.node(claim["id"], "candidate_claim")
            for sid in claim["sentence_ids"]:
                ensure_sentence(sid)
                self.link(uid, "cites", sid)
        references = dict.fromkeys(
            (e["claim_id"], role, e[role])
            for e in self.doc.semantic["candidate_edges"]
            for role in ("source", "target")
        )
        for claim_id, role, term in references:
            self.link(claim_id, "references_term", term, role=role)

    def build(self) -> Graph:
        self.structure()
        self.facts()
        self.periods()
        self.calculations()
        self.dimensions()
        self.references()
        return {"nodes": list(self.nodes.values()), "edges": self.edges}


def build_knowledge_graph(doc: PreIngestionDocument, key: Callable[..., str]) -> Graph:
    return _Builder(doc, key).build()


def related_facts(
    doc: PreIngestionDocument, fact_id: str, relation: str, rule: str | None, limit: int | None
) -> list[Record]:
    """Traverse one direct link or a single shared dimension. Return full source facts."""
    if relation not in _SHARED and relation not in _FORWARD and relation not in _REVERSE:
        raise ValueError(message("error.unknown_fact_relation_relation", relation=relation))
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(message("error.limit_must_be_a_positive_integer"))
    if rule is not None and (relation not in {"components", "totals"} or rule not in _SUMS):
        raise ValueError(message("error.invalid_total_relation"))
    eligible = {p["id"] for p in doc.retrieval_passages()}
    facts = {f["id"]: f for f in doc.table_facts if "numeric_value" in f and f["passage_id"] in eligible}
    if fact_id not in facts:
        return []
    edges = doc.knowledge_graph["edges"]
    if not edges:
        return []
    if relation in _SHARED:
        kind = _SHARED[relation]
        targets = {e["target"] for e in edges if e["source"] == fact_id and e["type"] == kind}
        ids = {e["source"] for e in edges if e["type"] == kind and e["target"] in targets}
    elif relation in _FORWARD:
        ids = {
            e["target"]
            for e in edges
            if e["source"] == fact_id and e["type"] == _FORWARD[relation] and (rule is None or rule == e["rule"])
        }
    else:
        ids = {
            e["source"]
            for e in edges
            if e["target"] == fact_id and e["type"] == _REVERSE[relation] and (rule is None or rule == e["rule"])
        }
    result = [f for uid, f in facts.items() if uid != fact_id and uid in ids]
    if relation == "same_series":
        result.sort(key=lambda f: f["year"])
    return result[:limit]
