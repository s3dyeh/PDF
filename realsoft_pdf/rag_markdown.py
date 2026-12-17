"""Self-contained Markdown for retrievers that ingest plain text only."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, localcontext
from html import escape
from itertools import groupby, pairwise
from typing import Any

from .evidence_chunks import _count, _pieces
from .partition import optimal_ranges
from .semantic_facts import _scoped_units, _unit
from .table_metadata import table_profiles

Record = dict[str, Any]
SEPARATOR = "%%%%%%%%%%%%%%"


def _separate(chunks: list[str], separator: str) -> str:
    if not isinstance(separator, str) or not separator.strip() or separator.splitlines() != [separator]:
        raise ValueError("Choose a nonempty, single-line separator")
    # Split on a literal line. Escape collisions in the source, including symbols
    # that also occur in Markdown headings, without treating them as a regex.
    marker = separator.strip()
    encoded = "".join(f"&#{ord(ch)};" for ch in marker)

    def protect(chunk: str) -> str:
        if marker not in chunk:
            return chunk
        if len(marker) >= 3 and marker not in ("###", "---", "***") and not any(c.isalnum() for c in marker):
            return chunk.replace(marker, encoded)
        return "\n".join(encoded if line.strip() == marker else line for line in chunk.split("\n"))

    return ("\n\n" + marker + "\n\n").join(protect(c) for c in chunks if c.strip()) + "\n"


def _plain(text: str) -> str:
    # Source strings are data. Keep markup, image links and headings out of the index.
    text = escape(" ".join(text.split()).replace("ـ", ""), quote=False).replace("&amp;", "&")
    if text.startswith("#"):
        text = "\\" + text
    return re.sub(r"([\\\[\]*\x60_])", r"\\\1", text)


def _join(items: list[str], separator: str = " · ") -> str:
    return separator.join(dict.fromkeys(s for s in items if s))


def _value(f: Record) -> str:
    value = _plain(f["value"])
    if status := f.get("data_status"):
        value += f" ({_plain(status)})"
    return value


def _units(f: Record) -> str:
    return _join([_plain(f.get(k, "")) for k in ("unit_ar", "unit_en")], " / ") or _plain(f.get("unit", ""))


class _Markdown:
    def __init__(self, data: Record) -> None:
        self.data = data
        self.passages = {p["id"]: p for p in data["passages"] if not p.get("requires_review")}
        self.ar = any(re.search("[ء-ي]", p["text"]) for p in self.passages.values())
        self.budget = data["document"].get("max_chunk_tokens", 256)
        self.source = ""
        self.rows = defaultdict(list)
        self.facts = {}
        for f in data["table_facts"]:
            if f["passage_id"] in self.passages:
                self.rows[f["passage_id"]].append(f)
                self.facts[f["id"]] = f
        self.tables = {t["id"]: t for t in data["tables"]}
        # Recheck eligibility when reading a saved export, including older files
        # or records whose review flags have changed since preparation.
        self.profiles = table_profiles(data)
        self.inherited = defaultdict(list)
        cells = {(f["table_id"], f["row"], f["column"]): f for f in self.facts.values()}
        for tid, t in self.tables.items():
            for start, col, height, width in t.get("cellSpans", []):
                label = cells.get((tid, start, col))
                if width == 1 and height > 1 and label and "numeric_value" not in label:
                    for row in range(start + 1, min(start + height, len(t["cells"]))):
                        if (tid, row, col) not in cells:
                            self.inherited[tid, row].append(label)
        self.figures = {f["id"]: f for f in data["figures"]}
        self.analytics = data.get("analytics", {})
        self.members = {m["id"]: m for m in self.analytics.get("dimension_members", [])}
        self.dims = {d["id"]: d for d in self.analytics.get("dimensions", [])}
        self.captions = self.nearby_labels()
        self.dataset_titles = {}
        self.deltas = {}
        self.measures = {m["id"]: m for m in self.analytics.get("measures", [])}
        self.groups = defaultdict(list)
        self.shared = defaultdict(dict)
        self.member_tables = defaultdict(dict)
        self.rules = defaultdict(dict)
        self.entities = {e["id"]: e for e in data.get("semantic", {}).get("entities", [])}
        for tid, profile in self.profiles.items():
            for equation in profile.get("relations", {}).get("calculations", []):
                if equation["status"] in {"exact", "rounded"}:
                    self.rules[equation["target_id"]][equation["rule"]] = None
                    for operand in equation["operands"]:
                        self.rules[operand["fact_id"]][equation["rule"]] = None
            for link in profile.get("relations", {}).get("shared_labels", []):
                for eid in link["entity_ids"]:
                    for mid in self.entities[eid]["member_candidates"]:
                        self.shared[tid, mid][self.profiles[link["table_id"]]["ref"]] = None
        for ds in self.analytics.get("datasets", []):
            root = self.tables[ds["table_ids"][0]]
            parts = root.get("caption_text", [])
            if parts and ds["label"] == " ".join(" ".join(x.split()) for x in parts):
                title = _join([_plain(x) for x in parts if not _unit(x) and not _scoped_units(x)])
            else:
                title = _plain(ds["label"])
            if not parts and root["id"] in self.captions:
                title = self.captions[root["id"]]
            self.dataset_titles[ds["id"]] = title
            for tid in ds["table_ids"]:
                self.captions[tid] = title
        self.coordinates = {}
        self.ambiguous = set()
        for o in self.analytics.get("observations", []):
            if o.get("issue"):
                self.ambiguous.add(o["fact_id"])
            elif o["fact_id"] in self.facts:
                if self.facts[o["fact_id"]]["numeric_value"] != o["value"]:
                    raise ValueError("Observation differs from its source fact")
                self.coordinates[o["fact_id"]] = o["dimensions"]
                coords = o["dimensions"]
                for mid in coords.values():
                    self.member_tables[mid][self.facts[o["fact_id"]]["table_id"]] = None
                for axis in self.measures[o["measure_id"]]["varying_dimensions"]:
                    mid = coords[axis]
                    fixed = tuple(sorted((d, v) for d, v in coords.items() if d != axis))
                    key = o["measure_id"], axis, self.members[mid]["level"], fixed
                    self.groups[key].append((mid, self.facts[o["fact_id"]]))
        self.comparisons = defaultdict(dict)
        for (_, axis, level, _), items in self.groups.items():
            if len(items) < 2 or self.dims[axis]["kind"] == "time" or level < 0:
                continue
            # A sibling is a witnessed alternative for this exact metric and slice.
            # Keep one neighbour per axis, without computing a Cartesian product.
            siblings = defaultdict(list)
            for mid, fact in items:
                siblings[self.members[mid].get("parent_id")].append((mid, fact))
            for group in siblings.values():
                if len(group) > 1:
                    for i, (_, fact) in enumerate(group):
                        self.comparisons[fact["id"]][axis] = group[i - 1 if i else 1]
        self.sources = defaultdict(list)
        self.calculations = defaultdict(list)
        self.context = defaultdict(dict)
        self.continues = {}
        self.notes = defaultdict(set)
        self.terms = defaultdict(set)
        self.sentences = defaultdict(list)
        for sentence in data.get("sentences", []):
            self.sentences[sentence["passage_id"]].append(sentence)
        chunks = {c["id"]: c for c in data.get("chunks", [])}
        for mention in data.get("semantic", {}).get("mentions", []):
            self.terms[mention["sentence_id"]].add(mention["entity_id"])
        for edge in data.get("knowledge_graph", {}).get("edges", []):
            source, relation, target = edge["source"], edge["type"], edge["target"]
            if relation == "derived_from" and target in self.tables:
                if self.profiles[target]["status"] != "withheld":
                    self.sources[source].append(target)
            elif relation == "continues" and target in self.tables:
                self.continues[source] = self.tables[target]["source_page"]
            elif relation == "has_context" and target in chunks:
                for pid in chunks[target]["passage_ids"]:
                    if pid in self.passages and self.passages[pid]["role"] in {"footnote", "unit"}:
                        self.context[source][pid] = self.passages[pid]
            elif relation == "supported_by" and edge["passage_id"] in self.passages:
                self.notes[source].add(edge["passage_id"])
            elif relation in {"has_component", "has_numerator", "has_denominator"}:
                self.calculations[source, edge["check_index"], edge["rule"]].append(edge)

    def tr(self, ar: str, en: str) -> str:
        return ar if self.ar else en

    def nearby_labels(self) -> dict[str, str]:
        """Keep adjacent source headings for grids without an explicit caption.

        Treat this as local text only. Never infer a measure, period or join from it.
        """
        above = []
        labels = {}
        for p in self.data["passages"]:
            if p["id"] not in self.passages or not p.get("bbox"):
                above.clear()
                continue
            if "table_id" not in p and p["role"] in {"text", "paragraph_title"}:
                above.append(p)
                continue
            table = self.tables.get(p.get("table_id"))
            if above and table and not table.get("caption_text") and table.get("bbox"):
                left, top, right, _ = table["bbox"]
                lines = []
                for candidate in reversed(above):
                    x, y, end, bottom = candidate["bbox"]
                    if candidate["page"] != p["page"] or end <= left or x >= right:
                        break
                    if not 0 <= top - bottom <= bottom - y:
                        break
                    line = _plain(candidate["text"])
                    if _count(line) > self.budget // 6 or re.search(r"[.!?؟]$", line):
                        break
                    if any(ch.isalpha() for ch in line) or re.fullmatch(r"\d{4}", line):
                        lines.append(line)
                    top = y
                if any(ch.isalpha() for line in lines for ch in line):
                    labels[table["id"]] = self.tr("نص فوق الجدول", "Text above table") + " · " + _join(lines[::-1])
            above.clear()
        return labels

    def pack(self, header: str, lines: list[str], keys: list[set[str]] | None = None, *, join: str = "\n") -> list[str]:
        """Minimize fragmentation after charging the repeated document and local context."""
        if not lines:
            return [header]
        capacity = self.budget - _count(self.source) - _count(header) - _count("## Page 1")
        affinity = [len(a & b) for a, b in pairwise(keys)] if keys else []
        ranges = optimal_ranges([_count(s) for s in lines], capacity, affinity)
        if len(ranges) == 1:
            return [header + "\n\n" + join.join(lines)]
        part = self.tr("جزء", "Part")
        ranges = optimal_ranges([_count(s) for s in lines], capacity - _count(f"{part} 1/2"), affinity)
        return [
            f"{header}\n\n{part} {i}/{len(ranges)}\n\n" + join.join(lines[a:b]) for i, (a, b) in enumerate(ranges, 1)
        ]

    def cite(self, p: Record) -> str:
        bits = [f"PDF {p['source_page']}"]
        if p.get("printed_page") and p["printed_page"] != p["source_page"]:
            bits.append(self.tr("المطبوع", "printed") + f" {p['printed_page']}")
        if "/block:" in p["citation"]:
            bits.append(self.tr("مقطع", "block") + " " + p["citation"].rsplit("/block:", 1)[1])
        if "row" in p:
            bits.append(self.tr("صف", "row") + f" {p['row'] + 1}")
        return _join(bits)

    def member(self, mid: str) -> str:
        m = self.members[mid]
        names = [m["label"], *(s for s in m.get("aliases", []) if s not in m["label"])]
        return _join([_plain(s) for s in names], " / ")

    def lineage(self, mid: str) -> str:
        path = []
        seen = set()
        while mid in self.members and mid not in seen:
            seen.add(mid)
            path.append(self.member(mid))
            mid = self.members[mid].get("parent_id")
        return " › ".join(reversed(path))

    def fact_cite(self, fact: Record) -> str:
        return self.cite(self.passages[fact["passage_id"]]) + " · " + self.profiles[fact["table_id"]]["ref"]

    def context_label(self, p: Record) -> list[str]:
        title = self.captions.get(p["table_id"], "")
        context = [title]
        captions = set(p.get("caption_text", []))
        for line in p.get("row_context", []):
            if title and line in captions:
                continue
            value = _plain(line)
            if value and value not in title:
                context.append(value)
        return context

    def table_guide(self, tid: str) -> list[str]:
        """A searchable companion to the source rows, with one witnessed comparison."""
        profile = self.profiles[tid]
        if profile["status"] == "withheld":
            return []
        # A currency label must not leak into an energy or percentage example.
        units = defaultdict(list)
        for measure in profile["measures"]:
            units[tuple(sorted(measure["unit"].items()))].append(measure)
        if not units:
            return self.guide_for_unit(tid, [])
        return [chunk for group in units.values() for chunk in self.guide_for_unit(tid, group)]

    def axis_label(self, dim: Record) -> str:
        if dim["kind"] == "time":
            return self.tr("الفترات", "Periods")
        if dim["label"].startswith("header "):
            return self.tr("فئات الأعمدة", "Column groups")
        return _plain(dim["label"])

    def guide_for_unit(self, tid: str, measures: list[Record]) -> list[str]:
        table = self.tables[tid]
        profile = self.profiles[tid]
        selected = {m["measure_id"] for m in measures}
        fact_ids = {fid for m in measures for fid in m["fact_ids"]}
        local = {mid for fid in fact_ids for mid in self.coordinates[fid].values()}
        heading = self.tr("دليل الجدول", "Table guide") + " " + profile["ref"]
        caption = self.captions.get(tid) or _join([_plain(s) for s in table.get("section_path", [])])
        header = f"### {heading} · PDF {table['source_page']}"
        if measures:
            unit = _units(self.facts[measures[0]["fact_ids"][0]])
            if unit:
                header += " · " + unit
        if caption:
            header += "\n\n" + caption
        lines = []

        def add(label: str, value: str) -> None:
            if value:
                lines.append(f"- **{label}** · {value}")

        parts = profile["dataset_table_ids"]
        if len(parts) > 1:
            add(self.tr("أجزاء الجدول", "Dataset parts"), _join([self.profiles[k]["ref"] for k in parts]))
        if profile["status"] == "partial":
            lines.append(
                "- " + self.tr("تغطية جزئية، حُجبت بيانات للمراجعة.", "Partial coverage. Some data was withheld.")
            )
        metrics = [" / ".join(_plain(s) for s in m["header"] if not _unit(s)) for m in measures]
        if not measures:
            metrics = [" / ".join(map(_plain, path)) for path in table.get("column_paths", []) if path]
        add(self.tr("المقاييس", "Measures") if measures else self.tr("الأعمدة", "Columns"), self.preview(metrics))
        for axis in profile["dimensions"]:
            names = [self.member(mid) for mid in axis["member_ids"] if mid in local]
            add(self.axis_label(axis), self.preview(names))
        comparisons = [c for c in profile["comparisons"] if c["measure_id"] in selected]
        if comparisons:
            directions = _join([self.axis_label(self.dims[c["by"]]) for c in comparisons])
            add(
                self.tr("محاور المقارنة مع تثبيت بقية الأبعاد", "Compare while holding other dimensions fixed"),
                directions,
            )
            # Prefer a time series with broad coverage, then a categorical pair.
            chosen = max(comparisons, key=lambda c: (self.dims[c["by"]]["kind"] == "time", c["group_count"]))
            example = chosen["example"]
            metric = next(m for m in profile["measures"] if m["measure_id"] == chosen["measure_id"])
            fixed = _join([self.lineage(mid) for mid in example["fixed"].values()])
            measure = " / ".join(_plain(s) for s in metric["header"] if not _unit(s))
            pair = []
            for fid in example["fact_ids"]:
                f = self.facts[fid]
                label = self.lineage(self.coordinates[fid][chosen["by"]])
                row = self.tr("صف", "row") + f" {f['row'] + 1}"
                pair.append(f"{label} = {_value(f)} ({row})")
            if "percentage_points" in example:
                pair.append(
                    self.tr("الفرق المحسوب", "Calculated difference")
                    + " = "
                    + example["percentage_points"]
                    + self.tr(" نقطة مئوية", " percentage points")
                )
            elif "difference" in example:
                pair.append(self.tr("الفرق المحسوب", "Calculated difference") + " = " + example["difference"])
            add(self.tr("مثال من الجدول", "Source example"), _join([fixed, measure, *pair]))
        relations = profile["relations"]
        # Restrict cross-table suggestions to names present in this unit's slice.
        matches = []
        for related in relations["shared_labels"]:
            labels = [
                _plain(self.entities[eid]["label"])
                for eid in related["entity_ids"]
                if local.intersection(self.entities[eid]["member_candidates"])
            ]
            if labels:
                matches.append((len(labels), self.profiles[related["table_id"]]["ref"], labels))
        if matches:
            _, ref, names = max(matches, key=lambda match: match[0])
            add(self.tr("أسماء مشتركة مع", "Shared labels with") + " " + ref, self.preview(names))
        if link := next((v for v in relations["member_parents"] if v["child"] in local), None):
            add(
                self.tr("مثال على التسلسل الهرمي", "Hierarchy example"),
                self.lineage(link["child"]),
            )
        if relations["calculations"]:
            rules = _join(
                [_plain(v["rule"].replace("_", " ")) for v in relations["calculations"] if v["target_id"] in fact_ids]
            )
            add(self.tr("علاقات حسابية مدقّقة", "Checked relationships"), rules)
        if relations["figure_ids"]:
            add(
                self.tr("رسوم مرتبطة", "Linked figures"),
                _join([f"PDF {self.figures[f]['source_page']}" for f in relations["figure_ids"]]),
            )
        if relations["note_passage_ids"]:
            notes = sorted({pid for fid in fact_ids for pid in self.notes.get(fid, ())})
            add(self.tr("حواشٍ", "Notes"), _join([self.cite(self.passages[k]) for k in notes]))
        return self.pack(header, lines)

    def preview(self, values: list[str]) -> str:
        """Keep an overview concise. All entity IDs stay available in the JSON."""
        unique = list(dict.fromkeys(v for v in values if v))
        shown = []
        for value in unique:
            if shown and _count(_join([*shown, value])) > self.budget // 10:
                break
            shown.append(value)
        if len(shown) < len(unique):
            shown.append(f"+{len(unique) - len(shown)}")
        return _join(shown, "، " if self.ar else ", ")

    def metric_label(self, metric: Record) -> str:
        title = self.dataset_titles[metric["dataset_id"]]
        labels = [_plain(s) for s in metric["header"] if not _unit(s)]
        return _join([title, *labels]) or _plain(metric["label"])

    def row_links(self, tid: str, facts: list[Record], available: int) -> list[str]:
        """Only refer to dimensions, equations and shared labels witnessed by this row."""
        links = []
        matches = defaultdict(dict)
        peers = defaultdict(dict)
        rules = []
        for f in facts:
            fid = f["id"]
            for dim, mid in self.coordinates.get(fid, {}).items():
                if self.dims[dim]["origin"].startswith("header:"):
                    continue
                for ref in self.shared.get((tid, mid), ()):
                    matches[mid][ref] = None
            for axis, (mid, _) in self.comparisons.get(fid, {}).items():
                peers[axis][mid] = None
            for rule in self.rules.get(fid, ()):
                rules.append(_plain(rule.replace("_", " ")))
        # Common header labels are poor navigation clues. Prefer a specific
        # row entity, and keep the full reference list in the JSON profile.
        if matches:
            mid = min(matches, key=lambda m: len(matches[m]))
            refs = matches[mid]
            ref = next(iter(refs))
            if len(refs) > 1:
                ref += f" (+{len(refs) - 1})"
            links.append(self.tr("اسم مشترك", "Shared label") + f" · {self.member(mid)} ↔ " + ref)
        column_axes = []
        for axis, mids in peers.items():
            label = self.axis_label(self.dims[axis])
            if self.dims[axis]["origin"].startswith("header:"):
                column_axes.append(label)
                continue
            names = self.preview([self.member(mid) for mid in mids])
            hint = self.tr("مقارنة حسب", "Compare by") + " " + label
            if _count(names) <= self.budget // 10:
                hint += " · " + names
            links.append(hint)
        if column_axes:
            links.append(self.tr("مقارنة حسب", "Compare by") + " " + _join(column_axes))
        if rules:
            links.append(self.tr("علاقات حسابية", "Checked relationships") + " · " + _join(rules))
        selected = []
        for link in links:
            size = _count("- " + link)
            if size <= available:
                selected.append(link)
                available -= size
        return selected

    def row(self, p: Record) -> list[str]:
        facts = self.rows[p["id"]]
        t = self.tables[p["table_id"]]
        context = self.context_label(p)
        profile = self.profiles[t["id"]]
        context.insert(0, profile["ref"])
        if t["id"] in self.continues:
            context.append(self.tr("تكملة جدول صفحة", "Continues table on page") + f" PDF {self.continues[t['id']]}")
        numeric = [f for f in facts if "numeric_value" in f]
        units = {_units(f) for f in numeric}
        shared_unit = next(iter(units)) if len(units) == 1 else ""
        if shared_unit:
            context = [s for s in context if not _unit(s)]
            context.append(self.tr("الوحدة", "Unit") + " · " + shared_unit)
        for note in self.context[t["id"]].values():
            if note["role"] != "unit" or not shared_unit:
                context.append(_plain(note["text"]))
        details = []
        ancestors = set()
        numbers = []
        keys = []
        inherited = [f for f in self.inherited[t["id"], p["row"]] if f["column"] not in p.get("excluded_columns", [])]
        printed = {f["column"] for f in [*facts, *inherited]}
        for f in [*inherited, *facts]:
            label = " / ".join(_plain(x) for x in f["column_path"])
            field = f"{label} = {_value(f)}" if label else _value(f)
            if "numeric_value" not in f and any(c.isalnum() for c in f["value"]):
                if f["column"] in t.get("year_columns", []):
                    context = [s for s in context if s != str(f.get("year", "")) and s != str(f["value"]).split("⁽")[0]]
                details.append(field)
                continue
            coord = self.coordinates.get(f["id"], {})
            links = set(coord.values())
            if f.get("year"):
                links.add(str(f["year"]))
            if f["column_path"]:
                links.add(f["column_path"][0])
            keys.append(links)
            for dim, mid in coord.items():
                axis = self.dims[dim]["origin"]
                if axis.startswith("group:"):
                    context.append(self.member(mid))
                if axis.startswith("column:") and int(axis.split(":")[1]) not in printed:
                    context.append(self.member(mid))
                if self.members[mid].get("parent_id"):
                    path = self.lineage(mid)
                    ancestors.update(path.split(" › ")[:-1])
                    context.append(path)
            if f.get("year") and str(f["year"]) not in label and str(f["year"]) not in context:
                field = f"{f['year']} · {field}"
            unit = _units(f)
            if unit and not shared_unit and unit not in field and not f["value"].endswith(("%", "٪")):
                field += " " + unit
            if f["id"] in self.deltas:
                summary, ref = self.deltas[f["id"]]
                field += " · " + summary
                if ref:
                    field += self.tr(" · مرجع المقارنة ", " · Baseline ") + ref
            elif matches := self.comparisons.get(f["id"]):
                # Keep both original operands together even if the row is split.
                mid, peer = min(matches.values(), key=lambda item: _count(self.member(item[0])))
                field += self.tr(" · مقابل ", " · versus ") + self.member(mid) + " = " + _value(peer)
                if peer["passage_id"] != f["passage_id"]:
                    field += " (" + self.fact_cite(peer) + ")"
            for pid in sorted(self.notes[f["id"]]):
                note = self.passages[pid]
                context.append(f"{_plain(note['text'])} ({self.cite(note)})")
            numbers.append(field)
        if p.get("review_status") == "partial":
            context.append(self.tr("صف جزئي، حُجبت خلايا للمراجعة", "Partial row with cells withheld for review"))
            labels = [
                " / ".join(map(_plain, t["column_paths"][col]))
                for col in p.get("excluded_columns", [])
                if col < len(t["column_paths"])
            ]
            context.append(_join(labels))
        if any(f["id"] in self.ambiguous for f in facts):
            context.append(
                self.tr(
                    "توجد قيم متكررة أو متعارضة، راجع الصف الأصلي قبل المقارنة",
                    "Repeated or conflicting coordinates. Check this row before comparing.",
                )
            )
        # Do not reconstruct a row from the raw matrix, which includes withheld cells.
        if not facts:
            return [self.block(p, self.tr("جدول", "Table") + " " + profile["ref"], _plain(p["text"]))]
        title = _join(details) or self.tr("جدول", "Table")
        context = [s for s in context if s not in ancestors]
        header = self.block(p, title, _join(context))
        lines = ["- " + s for s in numbers]
        # Reserve room for the widest evidence unit and the partition labels.
        # Optional navigation hints must never force a source cell over budget.
        capacity = self.budget - _count(self.source) - _count(header) - _count("## Page 1 Part 1/2")
        available = min(capacity // 3, capacity - max(map(_count, lines), default=0))
        hints = self.row_links(t["id"], facts, available)
        if hints:
            header += "\n\n" + "\n".join("- " + s for s in hints)
        return self.pack(header, lines, keys)

    def block(self, p: Record, title: str, body: str) -> str:
        path = " › ".join(_plain(s) for s in p.get("section_path", []))
        return f"### {title}\n\n{_join([path, self.cite(p)])}\n\n{body.strip()}".strip()

    def passage(self, p: Record) -> list[str]:
        if "table_id" in p:
            return self.row(p)
        if fid := p.get("figure_id"):
            fig = self.figures[fid]
            if fig.get("requires_review"):
                return []
            title = self.tr("شكل", "Figure")
            if fig["role"] in {"chart", "map"} and fig.get("visual_rows"):
                rows = fig["visual_rows"]
                title = _plain(next((s for s in fig["text"].splitlines() if s.strip()), title))
                sources = _join(
                    [self.profiles[k]["ref"] + f" PDF {self.tables[k]['source_page']}" for k in self.sources[fid]]
                )
                if sources:
                    title += self.tr(" · جداول المصدر ", " · Source tables ") + sources
                records = [_join([_plain(h) + " = " + _plain(v) for h, v in zip(rows[0], r) if v]) for r in rows[1:]]
                if records and all(len(r) == len(rows[0]) for r in rows):
                    return self.pack(self.block(p, title, ""), ["- " + s for s in records])
        else:
            title = self.tr("نص", "Text")
            if p["role"] in {"paragraph_title", "doc_title"}:
                return [self.block(p, _plain(p["text"]), "")]
            if p["role"] == "footnote":
                title = self.tr("حاشية", "Footnote")
        return [self.block(p, title, _plain(p["text"]))]

    def changes(self) -> list[str]:
        """Generate annual comparisons only for exact, released coordinates with adjacent years."""
        output = []
        for (mid, axis, _, fixed), items in self.groups.items():
            if self.dims[axis]["origin"] != "period:year" or any(self.dims[d]["kind"] == "time" for d, _ in fixed):
                continue
            values = {int(self.members[m]["label"]): f for m, f in items}
            metric = self.measures[mid]
            pairs = [(a, b) for a, b in pairwise(sorted(values)) if a + 1 == b]
            if not pairs:
                continue
            labels = [
                self.lineage(member) for _, member in sorted(fixed, key=lambda item: self.dims[item[0]]["origin"])
            ]
            title = _join(labels) or self.metric_label(metric)
            percent = metric["unit"].get("unit_kind") == "percent"
            lines = []
            for a, b in pairs:
                old, new = values[a], values[b]
                x, y = Decimal(old["numeric_value"]), Decimal(new["numeric_value"])
                delta = y - x
                change = f"{delta:+,f}"
                if percent:
                    change += self.tr(" نقطة مئوية", " percentage points")
                elif x > 0:
                    change += f" ({delta * 100 / x:+.2f}%)"
                summary = self.tr("التغيّر عن", "change from") + f" {a} ({_value(old)}) = {change}"
                ref = self.fact_cite(old) if old["passage_id"] != new["passage_id"] else ""
                self.deltas[new["id"]] = summary, ref
                if self.detailed:
                    refs = _join([self.fact_cite(f) for f in (old, new)])
                    lines.append(f"- {a} ({_value(old)}) → {b} ({_value(new)}) · {change} · {refs}")
            if not lines:
                continue
            context = _join([self.metric_label(metric), _units(values[pairs[0][0]])])
            label = self.tr("التغيّر المحسوب", "Calculated change")
            output.extend(self.pack(f"### {label} · {title}\n\n{context}", lines))
        return output

    def peers(self) -> list[str]:
        """Vary one axis at a time. Keep every other coordinate, level and metric fixed."""
        result = []
        for (metric, axis, level, fixed), items in self.groups.items():
            if len(items) < 2:
                continue
            dimension = self.dims[axis]
            temporal = dimension["kind"] == "time"
            if temporal:
                items.sort(key=lambda item: self.members[item[0]]["label"])
            label = _join([self.lineage(m) for _, m in fixed])
            title = _join([self.metric_label(self.measures[metric]), _units(items[0][1])])
            lines = []
            keys = []
            for mid, f in items:
                parent = self.members[mid].get("parent_id")
                lines.append(f"- {self.lineage(mid)} = {_value(f)} · {self.fact_cite(f)}")
                keys.append({parent} if parent else set())
            if temporal:
                kind = self.tr("سلسلة زمنية", "Time series")
            elif level > 0:
                kind = self.tr("مقارنة الفئات الفرعية", "Subgroup comparison")
            else:
                kind = self.tr("مقارنة حسب", "Compare by") + " " + self.axis_label(dimension)
            heading = _join([label, kind])
            result.extend(self.pack(f"### {heading}\n\n{title}", lines, keys))
        return result

    def fact_label(self, f: Record) -> str:
        p = self.passages[f["passage_id"]]
        subjects = [_plain(x["value"]) for x in self.rows[p["id"]] if "numeric_value" not in x]
        for mid in self.coordinates.get(f["id"], {}).values():
            if parent := self.members[mid].get("parent_id"):
                subjects.insert(0, self.lineage(parent))
        column = " / ".join(_plain(s) for s in f["column_path"])
        name = _join([*subjects, str(f.get("year", "")), column])
        amount = _join([_value(f), _units(f)], " ")
        return f"{name} = {amount} · {self.fact_cite(f)}"

    def relationships(self) -> list[str]:
        """Only complete checked operand groups may supply arithmetic evidence."""
        result = []
        for (fid, _, rule), edges in self.calculations.items():
            if fid not in self.facts or any(e["target"] not in self.facts for e in edges):
                continue
            target = self.facts[fid]
            p = self.passages[target["passage_id"]]
            labels = self.tr("مكوّنات المجموع", "Components of total")
            ratio = any(e["type"] != "has_component" for e in edges)
            if ratio:
                if sorted(e["type"] for e in edges) != ["has_denominator", "has_numerator"]:
                    continue
                labels = self.tr("البسط والمقام", "Ratio operands")
            if any(e["status"] not in {"exact", "rounded"} for e in edges):
                continue
            rounded = any(e["status"] == "rounded" for e in edges)
            status = self.tr("متوافق مع التقريب", "Rounding compatible") if rounded else self.tr("تطابق حسابي", "Exact")
            title = _join(self.context_label(p))
            header = f"### {labels} · {status}\n\n{title}\n\n{self.fact_label(target)}"
            lines = []
            for e in edges:
                f = self.facts[e["target"]]
                role = ""
                if ratio:
                    role = (
                        self.tr("البسط", "Numerator")
                        if e["type"] == "has_numerator"
                        else self.tr("المقام", "Denominator")
                    )
                    role += " · "
                lines.append("- " + role + self.fact_label(f))
            if ratio:
                result.append(header + "\n\n" + "\n".join(lines))
                continue
            label = self.tr("عدد المكوّنات", "Component count") + f" {len(lines)} · {_plain(rule.replace('_', ' '))}"
            result.extend(self.pack(header + "\n\n" + label, lines))
        return result

    def mentions(self) -> list[str]:
        """Link term occurrences to table pages without asserting entity equivalence."""
        references = defaultdict(dict)
        for pid, sentences in self.sentences.items():
            if pid not in self.passages:
                continue
            for sentence in sentences:
                for term in sorted(self.terms[sentence["id"]]):
                    references[term][pid] = self.passages[pid]
        blocks = []
        for term, passages in references.items():
            entity = self.entities[term]
            members = entity["member_candidates"]
            matches = sorted(
                {
                    (self.tables[k]["source_page"], self.profiles[k]["ref"])
                    for mid in members
                    for k in self.member_tables.get(mid, ())
                }
            )
            if not matches:
                continue
            # The term is quoted, not interpreted. The same spelling can refer to different entities.
            heading = self.tr("تطابق لفظي بين النص والجداول", "Text and table label match")
            label = self.tr("ورد في النص", "Mentioned in text")
            locations = sorted({p["source_page"] for p in passages.values()})
            title = f"### {heading} · {_plain(entity['label'])}"
            table_label = self.tr("جداول تحمل اللفظ نفسه", "Table pages with this label")
            rows = [f"- {label} · PDF {page}" for page in locations]
            rows.extend(f"- {table_label} · PDF {page} · {ref}" for page, ref in matches)
            blocks.extend(self.pack(title, rows))
        return blocks

    def review_rows(self) -> list[str]:
        """Transcribe quarantined table cells only on explicit request, outside all indexes and calculations."""
        blocks = []
        warning = self.tr("للمراجعة فقط · لا تستخدم في الحسابات", "Review only · excluded from calculations")
        for tid, table in self.tables.items():
            ref = self.profiles[tid]["ref"]
            caption = self.captions.get(tid)
            captions = table.get("caption_text", [])
            caption = _join([caption or "", *[_plain(s) for s in captions if not caption or _plain(s) not in caption]])
            paths = table.get("column_paths", [])
            quality = {r["row"]: r for r in table.get("row_quality", [])}
            for index, cells in enumerate(table["cells"]):
                row = quality.get(index, {})
                held = row.get("status") == "withheld" or (not quality and table.get("requires_review"))
                excluded = set(row.get("excluded_columns", []))
                if not held and not excluded:
                    continue
                reasons = row.get("review_reasons") or table.get("review_reasons", [])
                reason = _join([_plain(r.replace("_", " ")) for r in reasons])
                scores = row.get("cell_confidence", [])
                fields = []
                labels = []
                for col, value in enumerate(cells):
                    if not value.strip():
                        continue
                    name = " / ".join(map(_plain, paths[col])) if col < len(paths) else ""
                    if not held and col not in excluded:
                        if col in table.get("label_columns", []) or any(c.isalpha() for c in value):
                            labels.append(_plain(value))
                        continue
                    key = _join([self.tr("عمود", "column") + f" {col + 1}", name])
                    field = f"- {key} = {_plain(value)}"
                    if col < len(scores) and scores[col] is not None:
                        field += self.tr(" · درجة الثقة ", " · confidence score ") + str(scores[col])
                    fields.append(field)
                if fields:
                    location = f"{ref} · PDF {table['source_page']} · " + self.tr("صف", "row") + f" {index + 1}"
                    header = _join([location, caption, *labels, reason])
                    blocks.extend(self.pack(f"### {warning}\n\n{header}", fields))
        return blocks

    def render(self, title: str, separator: str, detailed: bool, include_review: bool) -> str:
        doc = self.data["document"]
        self.detailed = detailed
        name = title.strip() or doc.get("title")
        self.source = "# " + _plain(name) if name else ""
        with localcontext() as ctx:
            ctx.prec = 100
            changes = self.changes()
        report = self.data["quality_report"]
        overview = [
            self.source or self.tr("# مصادر البيانات", "# Source coverage"),
            self.tr("صفحات المصدر", "Source pages") + f" · {len(doc['pages'])} / {doc['total_pages']}",
        ]
        overview.append(
            self.tr(
                "يشير PDF إلى ترتيب الصفحة في الملف. يبدأ عدّ الصفوف من 1 ويشمل رؤوس الجدول. "
                "القيم الناقصة أو المحجوبة لا تعني صفراً. تعرض السلاسل الزمنية القيم المنشورة. "
                "تستخدم الفروق المحسوبة سنوات متتالية، وتُحسب نسبة التغيّر لخط أساس موجب فقط. "
                "تُقاس فروق النسب المئوية بالنقاط المئوية. قد تُعرض مكوّنات المجموع الواحد في عدة أجزاء.",
                "PDF numbers follow file order. Row numbers start at one and include headers. "
                "Missing or withheld cells do not imply zero. Time series list published values. "
                "Annual differences use adjacent years and relative changes require a positive baseline. "
                "Percentages use percentage points. One total may have multiple parts.",
            )
        )
        if report.get("unresolved_pages"):
            overview.append(
                self.tr("صفحات لم يكتمل استخراجها", "Unresolved pages")
                + " · "
                + ", ".join(map(str, report["unresolved_pages"]))
            )
        sections = ["\n\n".join(overview)] if detailed or report.get("unresolved_pages") else []
        introduced = set()
        for page, passages in groupby(self.data["passages"], key=lambda p: p["page"]):
            head = "## " + self.tr("صفحة", "Page") + f" {page}"
            prose = []
            blocks = []
            page_items = list(passages)
            for i, p in enumerate(page_items):
                held = p["id"] not in self.passages
                is_prose = (
                    p["role"] in {"text", "paragraph", "body", "caption", "unit", "footnote"}
                    and "table_id" not in p
                    and "figure_id" not in p
                )
                if prose and (held or not is_prose or p.get("section_path") != prose[-1].get("section_path")):
                    blocks.extend(self.prose(prose))
                    prose = []
                if held:
                    continue
                if p["role"] in {"paragraph_title", "doc_title"} and i + 1 < len(page_items):
                    following = page_items[i + 1]
                    if (
                        following["id"] in self.passages
                        and following["role"] in {"text", "paragraph", "body"}
                        and p["text"].strip() in following.get("section_path", [])
                    ):
                        continue
                if is_prose:
                    prose.append(p)
                else:
                    if (tid := p.get("table_id")) and tid not in introduced:
                        blocks.extend(self.table_guide(tid))
                        introduced.add(tid)
                    blocks.extend(self.passage(p))
            if prose:
                blocks.extend(self.prose(prose))
            if blocks:
                blocks[0] = head + "\n\n" + blocks[0]
            sections.extend(blocks)
        with localcontext() as ctx:
            ctx.prec = 100
            appendices = [
                (self.tr("فهرس الروابط اللفظية", "Text and table references"), self.mentions),
                (self.tr("العلاقات الحسابية الموثّقة", "Checked arithmetic relationships"), self.relationships),
                (self.tr("مقارنة الفئات حسب السنة", "Category comparisons by year"), self.peers),
                (self.tr("المقارنات السنوية المحسوبة", "Calculated annual comparisons"), lambda: changes),
            ]
            for label, build in appendices if detailed else []:
                blocks = build()
                if blocks:
                    blocks[0] = f"## {label}\n\n" + blocks[0]
                    sections.extend(blocks)
        if include_review:
            sections.extend(self.review_rows())
        # A literal delimiter in the input must never introduce a second boundary.
        chunks = [
            self.source + "\n\n" + section if self.source and not section.startswith("# ") else section
            for section in sections
        ]
        return _separate(chunks or ["\n\n".join(overview)], separator)

    def prose(self, passages: list[Record]) -> list[str]:
        first = passages[0]
        title = " › ".join(map(_plain, first.get("section_path", [])))
        if not title:
            if any(p["role"] == "caption" for p in passages):
                title = self.tr("عنوان الجدول ووحدات القياس", "Table caption and units")
            elif any(p["role"] == "footnote" for p in passages):
                title = self.tr("حاشية", "Footnote")
            else:
                title = self.tr("نص", "Text")
        header = "### " + title
        lines = []
        cites = []
        keys = []
        for p in passages:
            citation = self.cite(p)
            available = max(1, self.budget - _count(self.source + header + citation))
            for start, end, _ in _pieces(p, available, self.data["document"]["languages"]):
                links = {p["id"]}
                for sentence in self.sentences[p["id"]]:
                    if sentence["start"] < end and sentence["end"] > start:
                        links.add(sentence["id"])
                        links.update(self.terms[sentence["id"]])
                keys.append(links)
                lines.append(_plain(p["text"][start:end]))
                cites.append(citation)
        cap = self.budget - _count(self.source) - _count(header) - 2 * max(map(_count, cites), default=0)
        affinities = [len(x & y) + int(not re.search(r"[.!?؟]$", s)) for s, (x, y) in zip(lines, pairwise(keys))]
        results = []
        # The combined citation adds a comma and a number for each new block.
        sizes = [_count(s) + (2 if i and cites[i] != cites[i - 1] else 0) for i, s in enumerate(lines)]
        for left, right in optimal_ranges(sizes, cap, affinities):
            loc = self.cite(passages[0]).split(" · " + self.tr("مقطع", "block"))[0]
            blocks = [s.rsplit(" ", 1)[-1] for s in cites[left:right] if s != loc]
            if blocks:
                loc += " · " + self.tr("مقطع", "block") + " " + ", ".join(dict.fromkeys(blocks))
            body = lines[left]
            for s in lines[left + 1 : right]:
                continuation = (
                    not re.search(r"[.!?؟]$", body) and not re.match(r"[-•▪●]", s) and first["role"] != "caption"
                )
                body += (" " if continuation else "\n\n") + s
            # Attach only exact terms still visible after sentence/word splitting.
            # A spelling match is navigation evidence, never a numeric join.
            refs = []
            for term in sorted(set().union(*keys[left:right]).intersection(self.entities)):
                entity = self.entities[term]
                label = _plain(entity["label"])
                if not label or label.casefold() not in body.casefold():
                    continue
                tables = [
                    self.profiles[tid]["ref"]
                    for mid in entity["member_candidates"]
                    for tid in self.member_tables.get(mid, ())
                ]
                if tables:
                    refs.append(label + " ↔ " + self.preview(tables))
            chunk = f"{header}\n\n{body}\n\n{loc}"
            if refs:
                hint = self.tr("تطابق لفظي", "Matching labels") + " · " + self.preview(refs)
                if _count(self.source + "\n" + chunk + "\n" + hint) + _count("## Page 1") <= self.budget:
                    chunk += "\n\n" + hint
            results.append(chunk)
        return results


def rag_markdown(
    evidence: Record,
    *,
    title: str = "",
    separator: str = SEPARATOR,
    detailed: bool = True,
    include_review: bool = False,
) -> str:
    """Render the pre-ingestion JSON as one text-only document without a model or the PDF."""
    return _Markdown(evidence).render(title, separator, detailed, include_review)
