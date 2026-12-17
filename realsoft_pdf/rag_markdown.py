"""Self-contained Markdown for retrievers that ingest plain text only."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal, localcontext
from html import escape
from itertools import groupby, pairwise
from typing import Any

from .analytics import period_labels
from .book import search_key
from .evidence_chunks import _count, _pieces
from .partition import optimal_ranges
from .rag_grids import annual_grids, period_panels, rank_changes, series_grid
from .rag_partition import Fragment, RagChunking, plan
from .semantic_facts import _PATTERN, _scoped_units, _unit
from .statistical_checks import _role
from .table_metadata import table_profiles

Record = dict[str, Any]
SEPARATOR = "%%%%%%%%%%%%%%"
_RESIDUAL = re.compile(r"others?(?:\s+\w+)?|[أا]خر[ىي]|(?:ال)?دول (?:ال)?[أا]خر[ىي]", re.I)
_ABBREVIATION = re.compile(r"(?<!\w)(?:[A-Z](?:\.[A-Z])+|[A-Z]{2,})(?!\w)")
_UNIT_MENTION = re.compile(_PATTERN.pattern, re.I)


def _separate(
    sections: list[str | Fragment], separator: str, chunking: RagChunking | None = None
) -> str:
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

    if chunking:
        chunks = plan(sections, "", protect, chunking)
    else:
        chunks = []
        for section in sections:
            text = section.text if isinstance(section, Fragment) else section
            if text.strip():
                chunks.append(protect(text))
    return ("\n\n" + marker + "\n\n").join(chunks) + "\n"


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
        self.book = search_key(data["document"].get("title") or "")
        self.local_metadata = self.chunk_metadata(data.get("chunks", []))
        self.rows = defaultdict(list)
        self.facts = {}
        for f in data["table_facts"]:
            if f["passage_id"] in self.passages:
                self.rows[f["passage_id"]].append(f)
                self.facts[f["id"]] = f
        self.currency_names = self.currency_labels()
        self.tables = {t["id"]: t for t in data["tables"]}
        # Recheck eligibility when reading a saved export, including older files
        # or records whose review flags have changed since preparation.
        self.profiles = table_profiles(data)
        self.inherited = defaultdict(list)
        self.period_labels = {}
        table_rows = defaultdict(lambda: defaultdict(dict))
        for f in self.facts.values():
            table_rows[f["table_id"]][f["row"]][f["column"]] = f
        cells = {(f["table_id"], f["row"], f["column"]): f for f in self.facts.values()}
        for tid, t in self.tables.items():
            self.period_labels[tid] = period_labels(t, table_rows[tid])
            for start, col, height, width in t.get("cellSpans", []):
                label = cells.get((tid, start, col))
                if height > 1 and label and "numeric_value" not in label:
                    for row in range(start + 1, min(start + height, len(t["cells"]))):
                        if not any((tid, row, j) in cells for j in range(col, col + width)):
                            self.inherited[tid, row].append(label)
        self.figures = {f["id"]: f for f in data["figures"]}
        self.table_notes = defaultdict(list)
        preceding = None
        for p in data["passages"]:
            if preceding and preceding["page"] == p["page"] and p["id"] in self.passages and "table_id" not in p:
                if p["role"] == "footnote" or re.search(r"(?im)^\s*(?:note|ملاحظة)\s*[:：]", p["text"]):
                    self.table_notes[preceding["table_id"]].append(p)
            preceding = p if p.get("table_id") and p["id"] in self.passages else None
        self.analytics = data.get("analytics", {})
        self.members = {m["id"]: m for m in self.analytics.get("dimension_members", [])}
        self.parents = {m["parent_id"] for m in self.members.values() if m.get("parent_id")}
        self.dims = {d["id"]: d for d in self.analytics.get("dimensions", [])}
        self.captions = self.nearby_labels()
        self.dataset_titles = {}
        self.deltas = {}
        self.previous = {}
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
                if ds["label"] == " / ".join(root.get("section_path", [])):
                    title = self.local_path(root)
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
        self.spellings = defaultdict(set)
        for mid in self.member_tables:
            member = self.members[mid]
            for alias in member.get("aliases", ()):
                self.spellings[member["label"].casefold(), alias.replace("ة", "ه")].add(alias)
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

    def currency_labels(self) -> dict[str, str]:
        """Use a spelled-out name only if the text and a released cell agree on its code."""
        names = {}
        currencies = {f["currency"] for f in self.facts.values() if f.get("currency")}
        for p in self.passages.values():
            if not currencies:
                break
            if p["role"] not in {"text", "body", "paragraph"} or "table_id" in p or "figure_id" in p:
                continue
            for match in _UNIT_MENTION.finditer(p["text"]):
                name = match[0]
                if " " in name and name.isascii() and (u := _unit(name)) and u.code in currencies:
                    names[u.code] = _plain(name)
                    currencies.remove(u.code)
        return names

    def tr(self, ar: str, en: str) -> str:
        return ar if self.ar else en

    def chunk_metadata(self, chunks: list[Record]) -> dict[str, str]:
        """Only attach metadata attributable to the entire released source passage."""
        result = {}
        seen = set()
        for chunk in chunks:
            ids = chunk.get("passage_ids", [])
            if not ids or chunk.get("requires_review") or any(pid not in self.passages for pid in ids):
                continue
            metadata = chunk.get("metadata")
            fields = []
            if isinstance(metadata, dict):
                for key, value in metadata.items():
                    if key in {"book_title", "document_title", "source_title"} or not isinstance(value, (str, int, float)):
                        continue
                    if str(value).strip() and search_key(str(value)) != self.book:
                        fields.append(f"{_plain(str(key))} = {_plain(str(value))}")
            for pid in ids:
                if pid in seen:
                    # Markdown may split or combine prose differently from the JSON export.
                    result.pop(pid, None)
                elif fields:
                    result[pid] = _join(fields)
                seen.add(pid)
        return result

    def local_path(self, p: Record) -> str:
        # Saved exports can contain the book title as the first outline entry.
        return " › ".join(_plain(s) for s in p.get("section_path", []) if s.strip() and search_key(s) != self.book)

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
        """Minimize fragmentation after charging the local header."""
        if not lines:
            return [header]
        capacity = self.budget - _count(header) - _count("## Page 1")
        affinity = [len(a & b) for a, b in pairwise(keys)] if keys else []
        ranges = optimal_ranges([_count(s) for s in lines], capacity, affinity)
        if len(ranges) == 1:
            return [header + "\n\n" + join.join(lines)]
        if self.chunking and keys is None and len(ranges) > 1:
            # One analytical view (a ranking, series or calculation) has a
            # shared key, unlike neighbouring physical rows. Keep it intact
            # when the target tokenizer can fit all the cited operands.
            whole = header + "\n\n" + join.join(lines)
            if self.model_count(whole) <= self.model_limit:
                return [whole]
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
        caption = self.captions.get(tid) or self.local_path(table)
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
            if self.dims[axis["dimension_id"]]["origin"] == "period:year" and names:
                dates = sorted({int(v) for v in names})
                periods = []
                for _, group in groupby(enumerate(dates), key=lambda item: item[1] - item[0]):
                    span = [n for _, n in group]
                    periods.append(f"{span[0]}–{span[-1]}" if len(span) > 2 else ", ".join(map(str, span)))
                add(self.tr("سنوات البيانات في هذا الجزء · ", "") + "Annual coverage in this part", _join(periods))
            else:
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

    def breakdowns(self) -> list[str]:
        """Put a published denominator and its direct children in the same retrieval unit."""
        panels = defaultdict(dict)
        for obs in self.analytics.get("observations", []):
            fid = obs["fact_id"]
            coords = self.coordinates.get(fid)
            if not coords:
                continue
            f = self.facts[fid]
            tid = f["table_id"]
            if not f.get("year") or f.get("unit_kind") == "percent" or self.profiles[tid]["status"] != "released":
                continue
            axes = {self.dims[d]["origin"]: m for d, m in coords.items()}
            member = axes.pop("column:0", None)
            if not member:
                continue
            # A bilingual outer label can be a separate coordinate if some rows
            # lack translations. Keep it on display, never mix interior axes.
            right = "column:" + str(len(self.tables[tid]["column_paths"]) - 1)
            alias = axes.get(right)
            if alias:
                left_text, right_text = self.member(member), self.member(alias)
                if re.search("[A-Za-z]", left_text) and re.search("[ء-ي]", right_text):
                    axes.pop(right)
                else:
                    alias = None
            key = tid, obs["measure_id"], f["year"], f["column"], tuple(sorted(axes.items()))
            panels[key].setdefault(member, []).append((f, alias))

        output = []
        overviews = []
        series = defaultdict(dict)
        for (tid, metric, year, _, fixed), entries in panels.items():
            if any(len(items) != 1 for items in entries.values()):
                continue
            children = defaultdict(list)
            roots, totals = [], []
            for mid in entries:
                member = self.members[mid]
                if parent := member.get("parent_id"):
                    children[parent].append(mid)
                elif member["level"] == 0:
                    roots.append(mid)
                elif member["level"] == -1:
                    totals.append(mid)
            if len(totals) == 1 and roots and all(mid in children for mid in roots):
                children[totals[0]] = roots
            elif children and roots and totals and all(k.startswith("period:") for k, _ in fixed):
                primary = sorted([*roots, *totals], key=lambda mid: entries[mid][0][0]["row"])
                points = []
                labels = []
                for mid in primary:
                    fact, alias = entries[mid][0]
                    name = _join([self.member(mid), self.member(alias) if alias else ""])
                    labels.append(name)
                    line = f"- {name} = {_value(fact)}"
                    if fact["id"] in self.deltas:
                        delta, ref = self.deltas[fact["id"]]
                        line += " · " + _join([delta, ref])
                    points.append(line + " · " + self.tr("صف", "row") + f" {fact['row'] + 1}")
                title = self.tr("المؤشرات السنوية والتغيّر · ", "") + "Annual totals and change"
                ref = self.profiles[tid]["ref"] + f" PDF {self.tables[tid]['source_page']}"
                header = _join([self.metric_label(self.measures[metric]), _units(entries[primary[0]][0][0]), ref])
                if len(primary) >= 2:
                    if all(origin == "period:year" for origin, _ in fixed):
                        row = {m: entries[m][0] for m in sorted(entries, key=lambda k: entries[k][0][0]["row"])}
                        series[metric, tuple(primary)].setdefault(year, []).append(row)
                    # Use spare capacity for whole child groups, shortest first.
                    # Never let extra detail separate the main indicators.
                    pending = []
                    for index, parent in enumerate(primary):
                        more = []
                        for child in children.get(parent, ()):
                            part, alt = entries[child][0]
                            name = _join([self.member(child), self.member(alt) if alt else ""])
                            more.append(
                                f"  - {name} = {_value(part)} · " + self.tr("صف", "row") + f" {part['row'] + 1}"
                            )
                        if more:
                            pending.append((sum(map(_count, more)), index, more))
                    dates = (
                        f"{year - 1} → {year}"
                        if all(entries[m][0][0]["id"] in self.previous for m in primary)
                        else str(year)
                    )
                    heading = f"### {dates} · {title} · " + (
                        _join(labels) if _count(_join(labels)) <= self.budget // 5 else self.preview(labels)
                    )
                    head = heading + "\n\n" + header
                    capacity = (
                        self.budget
                        - _count(head)
                        - _count("## Page 1")
                        - sum(map(_count, points))
                    )
                    for cost, index, more in sorted(pending):
                        if cost <= capacity:
                            points[index] += "\n" + "\n".join(more)
                            capacity -= cost
                    output.extend(self.pack(head, points))
            for parent, mids in children.items():
                if parent not in entries or len(mids) < 2:
                    continue
                group = [(mid, *entries[mid][0]) for mid in [parent, *mids]]
                values = [Decimal(f["numeric_value"]) for _, f, _ in group]
                base = values[0]
                if base <= 0 or any(x < 0 or x > base for x in values[1:]):
                    continue
                gap = sum(values[1:]) - base
                # A small rounding gap is disclosed. Never adjust a printed value.
                precision = min(x.as_tuple().exponent for x in values)
                if abs(gap) > Decimal(1).scaleb(precision) * len(values) / 2 or abs(gap) * 100 > base:
                    continue
                ordered = sorted(zip(group[1:], values[1:]), key=lambda item: item[1], reverse=True)
                _, target, alias = group[0]
                label = _join([self.lineage(parent), self.member(alias) if alias else ""])
                context = _join(
                    [
                        self.metric_label(self.measures[metric]),
                        _units(target),
                        *[self.member(m) for origin, m in fixed if not origin.startswith("period:")],
                    ]
                )
                heading = self.tr("الحصة المحسوبة من الإجمالي · نسبة كل بند · ", "") + "Calculated share of total"
                names = [_join([self.member(m), self.member(a) if a else ""]) for (m, _, a), _ in ordered]
                if _count(_join(names)) <= self.budget // 5:
                    # Keep the verbatim member names on the lines below.
                    # In the prose heading use a natural Arabic enumeration.
                    arabic = [self.member(a).lstrip("- ") for (_, _, a), _ in ordered if a]
                    if len(arabic) == len(ordered) and all(re.match("[ء-ي]", s) for s in arabic):
                        heading += " · " + _join([self.member(m) for (m, _, _), _ in ordered], ", ")
                        heading += " · " + "، ".join(arabic[:-1]) + " و" + arabic[-1]
                    else:
                        heading += " · " + _join(names)
                elif len(ordered) > 1:
                    heading += " · " + self.tr("أكبر قيمة · ", "") + "Highest value · " + self.preview(names[:1])
                display = _value(target)
                for pct_col, amount_col in self.tables[tid].get("percentage_pairs", []):
                    if amount_col == target["column"]:
                        pct = next(
                            (
                                f
                                for f in self.rows[target["passage_id"]]
                                if f["column"] == pct_col and f["id"] in self.coordinates
                            ),
                            None,
                        )
                        if pct:
                            display += self.tr(" · حصة البند المنشورة ", " · Published parent share ") + _value(pct)
                            if not pct["value"].endswith(("%", "٪")):
                                display += "%"
                if self.members[parent]["level"] == -1:
                    heading += " · " + context
                    context = ""
                date = (self.tr("عام ", "") if not self.members[parent].get("parent_id") else "") + str(year)
                header = f"### {label} · {date} · {heading}\n\n" + _join([context, display, self.fact_cite(target)])
                if gap:
                    header += self.tr(" · فرق مجموع البنود عن الإجمالي ", " · Sum minus total ") + f"{gap:+,f}"
                lines = []
                for (mid, fact, alias), value in ordered:
                    name = _join([self.member(mid), self.member(alias) if alias else ""])
                    row = self.tr("صف", "row") + f" {fact['row'] + 1}"
                    lines.append(f"- {name} = {_value(fact)} · {value * 100 / base:.2f}% · {row}")
                if self.members[parent]["level"] == 0 and not self.tables[tid].get("percentage_pairs"):
                    intro = self.opening([label, context])
                    if (
                        intro
                        and _count(header) + sum(map(_count, lines)) + _count(intro) + 4
                        <= self.budget
                    ):
                        header += "\n\n" + intro
                parts = self.pack(header, lines)
                # A leader is already named in the initial heading. Do not
                # promote it on pages of lower-ranked observations.
                if len(parts) > 1 and _count(_join(names)) > self.budget // 5:
                    subheading = heading.split(self.tr("أكبر قيمة · ", "") + "Highest value · ")[0].rstrip(" ·")
                    parts[1:] = [part.replace(heading, subheading, 1) for part in parts[1:]]
                (overviews if self.members[parent]["level"] == -1 else output).extend(parts)
        grids = []
        for (metric, primary), periods in series.items():
            if all(len(rows) == 1 for rows in periods.values()):
                grids.extend(
                    series_grid(
                        self,
                        primary,
                        {year: rows[0] for year, rows in periods.items()},
                        self.metric_label(self.measures[metric]),
                    )
                )
        return grids + overviews + output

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

    def residual_row(self, p: Record) -> bool:
        """Keep top-level residuals searchable separately from named members."""
        tid = p.get("table_id")
        if not tid or not self.tables[tid].get("percentage_pairs"):
            return False
        facts = self.rows[p["id"]]
        return any(
            f["column"] == 0 and _RESIDUAL.fullmatch(re.sub(r"^\d+\s*[.)-]?\s*", "", f["value"].strip())) for f in facts
        ) and not any(
            self.members[mid].get("parent_id") for f in facts for mid in self.coordinates.get(f["id"], {}).values()
        )

    def row(self, p: Record) -> list[str | Fragment]:
        facts = self.rows[p["id"]]
        t = self.tables[p["table_id"]]
        context = self.context_label(p)
        profile = self.profiles[t["id"]]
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
        originals = []
        keys = []
        inherited = [f for f in self.inherited[t["id"], p["row"]] if f["column"] not in p.get("excluded_columns", [])]
        printed = {f["column"] for f in [*facts, *inherited]}
        baselines = [self.deltas[f["id"]][1] for f in numeric if f["id"] in self.deltas]
        common = baselines[0] if len(baselines) > 1 and len(set(baselines)) == 1 else ""
        if common:
            context.append(self.tr("مرجع المقارنة", "Baseline") + " · " + common)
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
            originals.append("- " + field)
            if f["id"] in self.deltas:
                summary, ref = self.deltas[f["id"]]
                field += " · " + summary
                if ref and ref != common:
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
        if numeric and all(f["id"] in self.ambiguous for f in numeric):
            context.append(title)
            title = self.tr("صف ملتبس", "Ambiguous row") + " · " + profile["ref"]
        if t.get("percentage_pairs") and numeric:
            context.append(self.tr("القيمة والحصة المنشورة", "Published value and share"))
            if self.residual_row(p):
                dates = sorted({f["year"] for f in numeric if f.get("year")})
                title += self.tr(" · بند مجمّع · القيمة والحصة", "") + " · Listed aggregate value and share"
                title += " · " + ", ".join(map(str, dates))
                if caption := self.captions.get(t["id"]):
                    title += " · " + caption
                    context = [s for s in context if s != caption]
        if any(_role(f["value"]) == "total" for f in [*inherited, *facts] if "numeric_value" not in f):
            title += self.tr(" · الإجمالي", " · Total")
            if t.get("year_columns") and shared_unit and (caption := self.captions.get(t["id"])):
                title += " · " + caption
                context = [s for s in context if s != caption]
        if re.search(r"\d\s*\+\s*\d", title):
            years = sorted({f["year"] for f in numeric if f.get("year")})
            if len(years) > 1 and _count(title) + len(years) < self.budget // 4:
                title += " · " + " ".join(map(str, years))
        if labels := self.period_labels[t["id"]].get(p["row"]):
            title = _join([title, *[_plain(s) for s in labels if _plain(s) not in title]])
        if re.search(r"\(\s*[-−]\s*\)", title) and re.search(r"\(\s*\+\s*\)", title):
            context.append(self.tr("دلالة الإشارة الموجبة والسالبة · ", "") + "plus sign (+) / minus sign (-)")
            for tid in profile["dataset_table_ids"]:
                for note in self.table_notes.get(tid, ()):
                    quote = _plain(note["text"]) + " (" + self.cite(note) + ")"
                    if _count(quote) <= self.budget // 4:
                        context.append(quote)
        # A total across rows can still have a series of peer columns. Report
        # the largest printed entry separately from the published total.
        if (
            shared_unit
            and len(numeric) >= 3
            and any(_role(f["value"]) == "total" for f in [*inherited, *facts] if "numeric_value" not in f)
        ):
            totals = [f for f in numeric if any(_role(label) == "total" for label in f["column_path"])]
            candidates = [f for f in numeric if f not in totals]
            if (
                len(totals) == 1
                and len({f.get("year") for f in numeric}) == 1
                and all(len(f["column_path"]) == 1 and f["id"] not in self.ambiguous for f in numeric)
                and p.get("review_status") != "partial"
            ):
                peak = max(Decimal(f["numeric_value"]) for f in candidates)
                winners = [f for f in candidates if Decimal(f["numeric_value"]) == peak]
                names = _join([_plain(f["column_path"][0]) for f in winners])
                labels = _join([_plain(f["column_path"][0]) for f in candidates])
                if (
                    _count(labels) <= self.budget // 6
                    and _count(_join(context) + title + labels) + sum(map(_count, numbers))
                    < self.budget - 30
                ):
                    title += " · " + labels
                context.append(
                    self.tr("أعلى قيمة معروضة باستثناء الإجمالي · ", "")
                    + f"Highest listed value excluding total · {names} = {_value(winners[0])}"
                )
        # A single-period breakdown can share its codes with unrelated tables.
        if (
            shared_unit
            and len(numeric) > 1
            and t.get("year_columns")
            and any(_role(label) == "total" for f in numeric for label in f["column_path"])
            and (caption := self.captions.get(t["id"]))
            and caption in context
        ):
            codes = _ABBREVIATION.findall(caption)
            if codes and _count(_join(codes)) <= self.budget // 20:
                title = _join([title, *codes, self.tr("قيمة كل بند حسب العام", "Value by item and year")])
        context = [s for s in context if s not in ancestors]
        header = self.block(p, title, _join(context))
        lines = ["- " + s for s in numbers]
        # Reserve room for the widest evidence unit and the partition labels.
        # Optional navigation hints must never force a source cell over budget.
        capacity = self.budget - _count(header) - _count("## Page 1 Part 1/2")
        sizes = list(map(_count, lines))
        # Keep an entire row together when only optional hints would split it.
        reserved = sum(sizes) if sum(sizes) <= capacity + _count("Part 1/2") else max(sizes, default=0)
        available = min(capacity // 3, capacity - reserved)
        hints = self.row_links(t["id"], facts, available)
        if hints:
            header += "\n\n" + "\n".join("- " + s for s in hints)
        chunks = self.pack(header, lines, keys)
        # Long comparison annotations may separate sibling measures. Keep a
        # compact source view whenever all measurements fit without the deltas.
        if (
            len(chunks) > 1
            and len(originals) > 1
            and len({f.get("year") for f in numeric}) == 1
            and any(f["id"] in self.deltas or f["id"] in self.comparisons for f in numeric)
        ):
            heading = _join([self.tr("قارن القيم المنشورة · ", "") + "Compare values", title])
            summary = self.block(p, heading, _join(context))
            raw = self.pack(summary, originals, keys)
            if len(raw) == 1:
                # This view intentionally isolates the printed measurements
                # from deltas. A second packing pass must preserve that boundary.
                return [*raw, *self.source_parts(p, chunks)] if self.chunking else raw + chunks
        return self.source_parts(p, chunks) if self.chunking else chunks

    def block(self, p: Record, title: str, body: str) -> str:
        path = self.local_path(p)
        ref = self.profiles[p["table_id"]]["ref"] if "table_id" in p else ""
        header = _join([path if path != title else "", self.cite(p), ref, self.local_metadata.get(p["id"], "")])
        return f"# {header}\n\n### {title}\n\n{body.strip()}".strip()

    def passage(self, p: Record) -> list[str | Fragment]:
        if "table_id" in p:
            return self.row(p)
        if fid := p.get("figure_id"):
            fig = self.figures[fid]
            if fig.get("requires_review"):
                return []
            title = self.tr("شكل", "Figure")
            if fig["role"] in {"chart", "map"} and fig.get("visual_rows"):
                rows = fig["visual_rows"]
                lines = [_plain(s) for s in fig["text"].splitlines() if s.strip()]
                title = lines[0] if lines else title
                # Keep a bilingual heading and single explicit year above a
                # categorical legend. Axis ticks must never become a date.
                years = [i for i, s in enumerate(lines) if re.fullmatch(r"(?:19|20)\d{2}", s)]
                if len(years) == 1 and not any(re.fullmatch(r"[\d,.]+", s) for s in lines[: years[0]]):
                    prefix = _join(lines[: years[0] + 1])
                    if _count(prefix) <= self.budget // 3:
                        title = prefix
                sources = _join(
                    [self.profiles[k]["ref"] + f" PDF {self.tables[k]['source_page']}" for k in self.sources[fid]]
                )
                if sources:
                    title += self.tr(" · جداول المصدر ", " · Source tables ") + sources
                if any("%" in h or "٪" in h for h in rows[0]):
                    title += self.tr(" · حصص الفئات", " · Category shares")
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
                self.previous[new["id"]] = old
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

    def annual_views(self) -> tuple[list[str], list[str], list[str]]:
        """Index sibling values, time comparisons and same-label evidence without joins."""
        result = []
        linked = defaultdict(list)
        summaries = []
        leaders = []
        paired = {}
        for tid, table in self.tables.items():
            pairs = dict((amount, pct) for pct, amount in table.get("percentage_pairs", []))
            if not pairs:
                continue
            for pid in table["passage_ids"]:
                row = {f["column"]: f for f in self.rows.get(pid, ()) if f["id"] in self.coordinates}
                for amount, pct in pairs.items():
                    if amount in row and pct in row and row[pct].get("unit_kind") == "percent":
                        paired[row[amount]["id"]] = row[pct]

        for (metric, axis, level, fixed), items in self.groups.items():
            if level < 0 or self.dims[axis]["origin"] != "column:0" or len(fixed) != 1:
                continue
            dim, period = fixed[0]
            measure = self.measures[metric]
            if self.dims[dim]["origin"] != "period:year" or measure["unit"].get("unit_kind") == "percent":
                continue
            year = self.member(period)
            if level == 0:
                result.extend(self.numbered_sums(items, measure, year))
            totals = self.groups.get((metric, axis, -1, fixed), [])
            siblings = defaultdict(list)
            residuals = defaultdict(list)
            for mid, fact in items:
                m = self.members[mid]
                name = re.sub(r"^\s*\d+\s*[.)-]?\s*", "", m["label"]).strip()
                parent = m.get("parent_id")
                # Aggregated residuals are valid observations, not individual entities.
                if _RESIDUAL.fullmatch(name):
                    residuals[parent].append((mid, fact))
                    continue
                siblings[parent].append((mid, fact))
                if fact["id"] in paired and name and any(c.isalpha() for c in name):
                    linked[name.casefold(), year, _units(fact)].append((mid, fact, measure))
            for parent, group in siblings.items():
                if not parent and len(totals) != 1:
                    continue
                if len(group) < 2 or len({mid for mid, _ in group}) != len(group):
                    continue
                total = None
                if not parent and len(totals) == 1 and len(group) == len(items):
                    target = totals[0][1]
                    amount = Decimal(target["numeric_value"])
                    parts = [Decimal(f["numeric_value"]) for _, f in group]
                    difference = abs(sum(parts) - amount)
                    precision = min(x.as_tuple().exponent for x in [amount, *parts])
                    if (
                        amount > 0
                        and min(parts) >= 0
                        and max(parts) <= amount
                        and difference * 100 <= amount
                        and difference <= Decimal(1).scaleb(precision) * (len(parts) + 1) / 2
                    ):
                        total = target
                # A reported subtotal can be used even when neighbouring rows
                # are withheld. Never infer a share from an incomplete set.
                reported = None
                if parent:
                    candidates = [
                        f
                        for m, f in self.groups.get((metric, axis, self.members[parent]["level"], fixed), ())
                        if m == parent
                    ]
                    if len(candidates) == 1 and _units(candidates[0]) == _units(group[0][1]):
                        reported = candidates[0]
                blocks = self.rank_group(group, measure, parent, year, paired, total, reported, residuals[parent])
                if reported or not parent and residuals[parent] and all(f["id"] in paired for _, f in group):
                    (summaries if reported else leaders).extend(blocks[:1])
                    blocks = blocks[1:]
                result.extend(blocks)

        lookups = []
        for (_, year, unit), matches in linked.items():
            # Matching spellings are retrieval clues. Keep source scopes and
            # conflicting amounts visible. Never add them or infer identity.
            if len(matches) < 2 or len({m["dataset_id"] for _, _, m in matches}) != len(matches):
                continue
            mid = matches[0][0]
            name = re.sub(r"^\s*\d+\s*[.)-]?\s*", "", self.members[mid]["label"])
            aliases = [re.sub(r"^\s*\d+\s*[.)-]?\s*", "", s) for s in self.members[mid].get("aliases", [])]
            words = name.split()
            if len(words) >= 3 and all(w.istitle() for w in words):
                aliases.append("".join(w[0] for w in words))
            heading = _join([_plain(name), *map(_plain, aliases), self.tr("عام ", "") + year, unit])
            warning = self.tr(
                "نفس الاسم في جداول مختلفة. لا تجمع القيم تلقائياً.",
                "Matching label across tables. Do not sum these values automatically.",
            )
            lines = []
            for member, f, measure in matches:
                context = self.metric_label(measure)
                if parent := self.members[member].get("parent_id"):
                    context += " · " + self.member(parent)
                pct = paired[f["id"]]
                suffix = "" if pct["value"].endswith(("%", "٪")) else "%"
                lines.append(f"- {context} · {year} = {_value(f)} · {_value(pct)}{suffix} · {self.fact_cite(f)}")
            header = f"### {heading}\n\n{warning}"
            intro = self.opening(lines)
            if intro and len(self.pack(header + "\n\n" + intro, lines)) == 1:
                header += "\n\n" + intro
            lookups.extend(self.pack(header, lines))
        return summaries, lookups, leaders + result

    def numbered_sums(self, items: list[tuple[str, Record]], measure: Record, year: str) -> list[str]:
        """Follow explicit numbered sums within a dataset, including continued tables."""
        labels = [self.members[mid]["label"] for mid, _ in items]
        output = []
        for i, (mid, target) in enumerate(items):
            formula = re.search(r"\((\d+(?:\.\d+)*(?:\s*\+\s*\d+(?:\.\d+)*)+)\)", labels[i])
            if not formula:
                continue
            codes = re.split(r"\s*\+\s*", formula[1])
            if len(set(codes)) != len(codes):
                continue
            # Walk in print order. A repeated number inside a deeper section
            # is not its parent. Require a unique match or a matching sub-code.
            candidates = defaultdict(list)
            for j in range(i + 1, len(labels)):
                if re.match(r"^[A-Za-z]\.\s", labels[j]):
                    break
                if found := re.match(r"^(\d+(?:\.\d+)*)\s*[-–]\s*", labels[j]):
                    candidates[found[1]].append(j)
            positions = []
            for code in codes:
                choices = candidates[code]
                if len(choices) > 1:
                    choices = [j for j in choices if j + 1 < len(labels) and labels[j + 1].startswith(code + ".")]
                if len(choices) != 1:
                    break
                positions.append(choices[0])
            if len(positions) != len(codes) or positions != sorted(positions):
                continue
            parts = [items[j] for j in positions]
            amounts = [Decimal(f["numeric_value"]) for _, f in parts]
            value = Decimal(target["numeric_value"])
            difference = sum(amounts) - value
            scale = min(n.as_tuple().exponent for n in [value, *amounts])
            if abs(difference) > Decimal(1).scaleb(scale) * (len(parts) + 1) / 2:
                continue
            heading = self.tr("تفصيل المكونات · ", "") + "Component breakdown"
            title = _join([self.member(mid), year, heading])
            context = _join([self.metric_label(measure), _units(target), self.fact_cite(target)])
            header = (
                f"### {title}\n\n{context}\n\n" + self.tr("الرصيد المنشور", "Published total") + f" = {_value(target)}"
            )
            if difference:
                header += (
                    self.tr(" · فرق مجموع البنود عن المنشور ", " · Sum minus published total ") + f"{difference:+,f}"
                )
            lines = [f"- {self.member(m)} = {_value(f)} · {self.fact_cite(f)}" for m, f in parts]
            for j in positions:
                nested = re.search(r"\((\d+(?:\.\d+)+(?:\s*\+\s*\d+(?:\.\d+)+)+)\)", labels[j])
                if not nested:
                    continue
                children = [candidates[k] for k in re.split(r"\s*\+\s*", nested[1])]
                if any(len(v) != 1 or v[0] <= j for v in children):
                    continue
                members = [items[v[0]] for v in children]
                if sum(Decimal(f["numeric_value"]) for _, f in members) != Decimal(items[j][1]["numeric_value"]):
                    continue
                lines.extend(f"- {self.member(m)} = {_value(f)} · {self.fact_cite(f)}" for m, f in members)
            output.extend(self.pack(header, lines))
        return output

    def rank_group(
        self,
        group: list[tuple[str, Record]],
        measure: Record,
        parent: str | None,
        year: str,
        paired: dict[str, Record],
        total: Record | None,
        reported: Record | None,
        residuals: list[tuple[str, Record]],
    ) -> list[str]:
        """Rank within an observed category and year. Retain original row references."""
        unit = _units(group[0][1])
        if not unit or any(_units(f) != unit for _, f in group) or (total and _units(total) != unit):
            return []
        scope = self.lineage(parent) if parent else ""
        if parent:
            member = self.members[parent]
            for alias in member.get("aliases", ()):
                for other in sorted(self.spellings[member["label"].casefold(), alias.replace("ة", "ه")]):
                    if other != alias:
                        scope += " · " + self.tr("تهجئة أخرى", "Alternate spelling") + " · " + _plain(other)
        caption = self.metric_label(measure)
        tables = list(dict.fromkeys(f["table_id"] for _, f in group))
        refs = _join([self.profiles[k]["ref"] + f" PDF {self.tables[k]['source_page']}" for k in tables])
        context = _join([caption, unit, refs])
        if any(self.profiles[k]["status"] == "partial" for k in tables):
            context += self.tr(" · تغطية جزئية", " · Partial coverage")
        row = self.tr("صف", "row")

        def place(f: Record) -> str:
            ref = self.profiles[f["table_id"]]["ref"] + " " if len(tables) > 1 else ""
            return f"{ref}{row} {f['row'] + 1}"

        def label(mid: str) -> str:
            # Suppress leading list ordinals only when there is a space before
            # the stop. Preserve classification codes in the original label.
            return re.sub(r"^\d+\s+\.\s*", "", self.member(mid))

        lines = []
        title = self.tr("ترتيب أكبر القيم المسماة · ", "") + "Largest listed values"
        change_context = context
        if reported:
            title = self.tr("ترتيب البنود · ", "") + "Ranked items"
            context += "\n\n" + self.tr("الإجمالي المنشور", "Published total") + " = " + _value(reported)
            if share := paired.get(reported["id"]):
                context += " · " + _value(share) + ("" if share["value"].endswith(("%", "٪")) else "%")
            context += " · " + self.fact_cite(reported)
            # Compare the printed parent with the displayed lines only. A
            # rounding discrepancy must never replace the reported amount.
            if not residuals and all(f["id"] in paired for _, f in group):
                values = [Decimal(f["numeric_value"]) for _, f in group]
                target = Decimal(reported["numeric_value"])
                gap = sum(values) - target
                resolution = min(v.as_tuple().exponent for v in [*values, target])
                if (
                    target > 0
                    and min(values) >= 0
                    and abs(gap) * 100 <= target
                    and abs(gap) <= Decimal(1).scaleb(resolution) * (len(values) + 1) / 2
                ):
                    context += (
                        "\n\n"
                        + self.tr("القيمة المجمعة للبنود المدرجة · ", "")
                        + "Combined listed value = "
                        + f"{sum(values):,f}"
                    )
                    context += self.tr(" · الفرق عن المنشور ", " · Difference from reported ") + f"{gap:+,f}"
        if all(f["id"] in paired for _, f in group):
            title += self.tr(" · القيمة والحصة", "") + " · Value and share"
        column = _join([_plain(s) for s in measure["header"] if not _unit(s)])
        if column:
            title += " · " + column
        if not parent:
            title += " · " + self.axis_label(self.dims[self.members[group[0][0]]["dimension_id"]])
        if total and not paired.get(group[0][1]["id"]):
            title += self.tr(" · الحصص المحسوبة", "") + " · Calculated shares"
            context += self.tr(" · الإجمالي ", " · Total ") + _value(total) + " · " + self.fact_cite(total)
            gap = sum(Decimal(f["numeric_value"]) for _, f in group) - Decimal(total["numeric_value"])
            if gap:
                context += self.tr(" · فرق مجموع البنود عن الإجمالي ", " · Sum minus total ") + f"{gap:+,f}"
        # Keep each amount and its published share anchored to their year
        # even when a reader indexes an individual line from a parent group.
        for mid, f in sorted(group, key=lambda item: Decimal(item[1]["numeric_value"]), reverse=True):
            key = _join([label(mid), year]) if reported and f["id"] in paired else label(mid)
            line = f"- {key} = {_value(f)}"
            if pct := paired.get(f["id"]):
                line += " · " + _value(pct) + ("" if pct["value"].endswith(("%", "٪")) else "%")
            elif total:
                share = Decimal(f["numeric_value"]) * 100 / Decimal(total["numeric_value"])
                line += f" · {share:.2f}%"
            lines.append(line + " · " + place(f))
        published_shares = all(f["id"] in paired for _, f in group)
        nested_partial = (
            reported
            and self.members[parent].get("parent_id")
            and any(self.profiles[k]["status"] == "partial" for k in tables)
        )
        date = (
            self.tr("عام ", "") + year
            if (total and not published_shares) or nested_partial or (not parent and published_shares and residuals)
            else year
        )
        heading = _join([scope, date, title])
        detail = context
        if not parent and published_shares:
            scope_label = (
                self.tr("نسبة كل مجموعة · حصص المجموعات · ", "") + "Percentage by group"
                if any(m in self.parents for m, _ in group)
                else self.tr("نسب المساهمة · ", "") + "Percentage distribution"
            )
            heading = _join([date, caption, title, scope_label])
            if residuals:
                heading += self.tr(" · حصة أكبر بند مسمى", " · Largest named share")
            detail = context.removeprefix(caption + " · ")
        elif nested_partial:
            heading = _join([scope, date, title, self.tr("المجموع · ", "") + "Total"])
        elif total or (reported and residuals):
            heading = _join([scope, date, title, caption])
            detail = context.removeprefix(caption + " · ")
            if reported:
                heading += self.tr(" · أكبر القيم · ", " · ") + "Largest values"
        header = "### " + heading + "\n\n" + detail
        if parent and residuals and all(_units(f) == unit for _, f in residuals):
            other = self.tr("بند مجمع خارج الترتيب", "Aggregate excluded from ranking")
            unranked = [f"- {other} · {label(m)} = {_value(f)} · {self.fact_cite(f)}" for m, f in residuals]
            # Keep the aggregate with the named leaders when they fit together.
            if len(self.pack(header, lines + unranked)) == 1:
                lines.extend(unranked)
        output = self.pack(header, lines)
        changes = []
        for mid, f in group:
            old = self.previous.get(f["id"])
            if not old or old["table_id"] != f["table_id"] or _units(old) != unit:
                continue
            change = Decimal(f["numeric_value"]) - Decimal(old["numeric_value"])
            where = _join([place(old), place(f)])
            line = f"- {label(mid)} · {_value(old)} → {_value(f)} · {change:+,f} · {where}"
            changes.append((change, line))
        if len(changes) == len(group):
            title = self.tr("ترتيب التغيّر من أكبر زيادة · ", "") + "Change ranked by increase"
            period = f"{int(year) - 1} → {year}"
            lines = [line for _, line in sorted(changes, key=lambda item: item[0], reverse=True)]
            output.extend(self.pack("### " + _join([scope, period, title, column]) + "\n\n" + change_context, lines))
            if not parent and published_shares:
                if not any(mid in self.parents for mid, _ in group):
                    title = self.tr("تغير ترتيب أكبر القيم · ", "") + "Top values by year · Rank change"
                    header = (
                        "### " + _join([period, caption, title]) + "\n\n" + change_context.removeprefix(caption + " · ")
                    )
                    header += " · " + self.tr(
                        "كل سطر لنفس مركز الترتيب (الجدول والصف)", "One rank per line (table and row)"
                    )
                    output = rank_changes(self, group, header) + output
                lines = []
                for mid, f in group:
                    pct = paired[f["id"]]
                    old = self.previous.get(pct["id"])
                    if not old or old["passage_id"] != pct["passage_id"]:
                        continue
                    diff = Decimal(pct["numeric_value"]) - Decimal(old["numeric_value"])
                    lines.append(f"- {label(mid)} · {_value(old)} → {_value(pct)} · {diff:+f} · {place(f)}")
                if len(lines) == len(group):
                    title = self.tr("تغير الحصص بالنقاط المئوية · ", "") + "Composition change in percentage points"
                    if any(mid in self.parents for mid, _ in group):
                        title += self.tr(" · تغير تركيب المجموعات", " · Group composition")
                    output.extend(self.pack(f"### {period} · {title} · {caption}\n\n% · {refs}", lines))
        return output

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

    def opening(self, lines: list[str], page: int | None = None) -> str:
        """Short, verbatim document context for isolated cross-table references."""
        for p in self.passages.values():
            if p["role"] in {"text", "paragraph", "body"} and "table_id" not in p and "figure_id" not in p:
                if page is not None and p["page"] != page:
                    return ""
                if page is None:
                    words = set(re.findall(r"[^\W\d_]{5,}", p["text"].casefold()))
                    if not words.intersection(re.findall(r"[^\W\d_]{5,}", " ".join(lines).casefold())):
                        return ""
                first = _plain(p["text"].partition("\n")[0])
                if not re.search(r"\d", first) and 5 <= _count(first) <= self.budget // 10:
                    opening = self.tr("بداية النص", "Opening text") + " · " + self.cite(p) + " · " + first
                    if self.chunking:
                        opening += self.parallel_context(p, first, lines, page is not None)
                    return opening
                break
        return ""

    def parallel_context(self, source: Record, first: str, lines: list[str], same_page: bool) -> str:
        """Carry the other script's opening clause when it shares the lookup topic."""
        words = set(re.findall(r"[^\W\d_]{5,}", " ".join(lines).casefold()))
        for other in self.passages.values():
            if other["page"] != source["page"]:
                break
            if other["role"] not in {"text", "paragraph", "body"} or "table_id" in other or "figure_id" in other:
                continue
            clause = _plain(re.split(r"[,،؛.!?؟]", other["text"], maxsplit=1)[0])
            if not 5 <= _count(clause) <= self.budget // 10 or re.search(r"\d", clause):
                continue
            if not (
                re.match("[ء-ي]", first)
                and re.match("[A-Za-z]", clause)
                or re.match("[A-Za-z]", first)
                and re.match("[ء-ي]", clause)
            ):
                continue
            if not same_page and len(words.intersection(re.findall(r"[^\W\d_]{5,}", other["text"].casefold()))) < 2:
                continue
            return "\n\n" + self.cite(other) + " · " + clause
        return ""

    def parallel_lists(self, items: list[Record]) -> list[str]:
        """Retain short, same-page lists in both scripts, without pairing individual entries."""
        groups = defaultdict(list)
        current = []

        def record() -> None:
            if not current:
                return
            first = current[0]
            lines = [s.strip() for p in current for s in p["text"].splitlines() if s.strip()]
            heading = " › ".join(s for s in first.get("section_path", []) if search_key(s) != self.book)
            if len(lines) > 1 and not re.match(r"^[-•▪●]\s", lines[0]) and re.match(r"^[-•▪●]\s", lines[1]):
                heading = lines.pop(0)
            bullets = [s[0] for s in lines if re.match(r"^[-•▪●]\s", s)]
            if not heading or len(bullets) < 2 or len(set(bullets)) != 1 or not lines[0].startswith(bullets[0]):
                return
            cite = _join([self.cite(p) for p in current])
            groups[bullets[0], len(bullets)].append(
                (_plain(heading), "### " + _plain(heading) + "\n\n" + "\n".join(map(_plain, lines)) + "\n\n" + cite)
            )

        for p in items:
            if (
                p["id"] not in self.passages
                or p["role"] not in {"text", "paragraph", "body"}
                or "table_id" in p
                or "figure_id" in p
            ):
                record()
                current = []
                continue
            if current and (
                p.get("section_path") != current[-1].get("section_path")
                or re.search(r"^[^\n]+\n[-•▪●]\s", p["text"])
                and not re.match("[-•▪●]", p["text"])
            ):
                record()
                current = []
            current.append(p)
        record()
        output = []
        for pairs in groups.values():
            if (
                len(pairs) != 2
                or sum(bool(re.search("[ء-ي]", h)) for h, _ in pairs) != 1
                or not any(re.search("[A-Za-z]", h) for h, _ in pairs)
            ):
                continue
            block = "\n\n".join(s for _, s in pairs)
            intro = self.opening([], page=items[0]["page"])
            if intro and _count("\n".join([block, intro])) <= self.budget:
                block += "\n\n" + intro
            if _count(block) <= self.budget:
                output.append(block)
        return output

    def terminology(self) -> dict[int, list[str]]:
        """Bring definitions and table usages of the same abbreviations together."""
        usages = defaultdict(dict)
        headings = {}
        eligible = [t for t in self.tables if self.profiles[t]["status"] != "withheld"]
        # Prefer a caption explaining the scope over an isolated column name.
        for captions in (True, False):
            for tid in eligible:
                texts = (
                    [self.captions.get(tid, "")]
                    if captions
                    else [_plain(" ".join(path)) for path in self.tables[tid]["column_paths"]]
                )
                for text in texts:
                    for code in _ABBREVIATION.findall(text):
                        headings.setdefault(code.replace(".", ""), (text, tid))
        for f in self.facts.values():
            if f["column"] or "numeric_value" in f:
                continue
            for code in _ABBREVIATION.findall(f["value"]):
                usages[code.replace(".", "")].setdefault(f["value"], f)
        result = defaultdict(list)
        pages = defaultdict(list)
        for other in self.passages.values():
            if other["role"] == "text" and "table_id" not in other and "figure_id" not in other:
                pages[other["page"]].append(other)
        for p in self.passages.values():
            if p["role"] not in {"text", "body", "paragraph"} or "table_id" in p or "figure_id" in p:
                continue
            body = _plain(p["text"])
            codes = list(dict.fromkeys(s.replace(".", "") for s in _ABBREVIATION.findall(body)))
            if not codes or not any(code in headings or code in usages for code in codes):
                continue
            title = _join(codes)
            source_codes = list(codes)
            terms = []
            # Only surface an initialism from the document's own headings.
            words = re.findall(r"[A-Za-z]{3,}(?:\s+[A-Za-z]{3,})+", body)
            for run in words:
                tokens = run.split()
                for left, right in pairwise(tokens):
                    code = (left[0] + right[0]).upper()
                    if (
                        code in headings
                        and code not in codes
                        and re.search(r"\b" + code[0] + r"\." + code[1] + r"\b", headings[code][0])
                    ):
                        terms.append(f"{code} · {left} {right}")
                        source_codes.append(code)
            if terms:
                title += self.tr(" · تطابق الأحرف الأولى · ", " · Initials match · ") + self.preview(terms)
            header = f"### {title} · {self.tr('مصطلحات النص والجداول', 'Terminology')} · {self.cite(p)}"
            lines = [body]
            topics = []
            for code in dict.fromkeys(source_codes):
                if code in headings:
                    name, tid = headings[code]
                    topics.append(f"{name} · {self.profiles[tid]['ref']} · PDF {self.tables[tid]['source_page']}")
                for f in usages.get(code, {}).values():
                    lines.append(
                        "- " + _join([self.captions.get(f["table_id"], ""), _plain(f["value"]), self.fact_cite(f)])
                    )
            if topics:
                # Use the printed context of parenthesized abbreviations as
                # retrieval hints. These are quotations, not inferred expansions.
                phrases = re.findall(r"\((?:[A-Z]\.)+[A-Z]\.?\)\s+[A-Za-z]+(?: [A-Za-z]+){0,2}", body)
                hints = _join(phrases)
                context = _join([header, hints, *topics])
                block = context + "\n\n" + body + "\n\n" + "\n".join(lines[1:])
                if _count(block) <= self.budget:
                    result[p["page"]].append(block)
                    continue
                indexed_topics = False
                if len(topics) > 1:
                    block = _join([header, *topics]) + "\n\n" + body
                    for other in pages[p["page"]]:
                        if other["id"] == p["id"]:
                            continue
                        quote = _plain(other["text"])
                        if not (set(re.findall(r"\b\d{4}\b", body)) & set(re.findall(r"\b\d{4}\b", quote))):
                            continue
                        if not any(s.replace(".", "") in codes for s in _ABBREVIATION.findall(quote)):
                            continue
                        for sentence in re.split(r"(?<=\.)\s+", quote):
                            if not any(s.replace(".", "") in codes for s in _ABBREVIATION.findall(sentence)):
                                continue
                            extra = "\n\n" + sentence + " · " + self.cite(other)
                            if _count(block + extra) <= self.budget:
                                block += extra
                    if _count(block) <= self.budget:
                        result[p["page"]].append(block)
                        indexed_topics = True
                if len(lines) > 1:
                    for topic in topics:
                        block = _join([header, hints, topic]) + "\n\n" + body + "\n\n" + "\n".join(lines[1:])
                        if _count(block) <= self.budget:
                            result[p["page"]].append(block)
                            lines = [body]
                            break
                if indexed_topics and len(lines) == 1:
                    continue
                lines.extend("- " + s for s in topics)
                if (
                    _count(header + hints + body) + max(map(_count, lines[1:]), default=0) + 12
                    <= self.budget
                ):
                    header = _join([header, hints])
            if len(lines) > 1 and _count(body) + _count(header) <= self.budget:
                # Keep source wording with each cited use, including split panels.
                result[p["page"]].extend(self.pack(header + "\n\n" + body, lines[1:]))
        return result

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

    def source_parts(self, p: Record, blocks: list[str]) -> list[Fragment]:
        """Build relation boundaries from released observations before serializing."""
        tid = p.get("table_id")
        rows = self.rows.get(p["id"], ())
        facts = [f for f in rows if "numeric_value" in f]
        if not tid or not facts or p.get("review_status") == "partial" or any(f["id"] in self.ambiguous for f in facts):
            return [Fragment(s) for s in blocks]
        # Same hierarchy and measurement scheme are necessary but insufficient.
        # Require a direct time, comparison or checked calculation edge as well.
        ids = frozenset(f["id"] for f in facts)
        units = tuple((f["column"], _units(f)) for f in facts)
        lineage = set()
        related = set()
        for fid in ids:
            if old := self.previous.get(fid):
                related.add(old["id"])
            # Bare neighbours on a flat axis are alternatives, but can be
            # unrelated topics. Require a common parent for a sibling edge.
            related.update(
                f["id"] for mid, f in self.comparisons.get(fid, {}).values() if self.members[mid].get("parent_id")
            )
            related.update(self.arithmetic.get(fid, ()))
            for axis, member in self.coordinates.get(fid, {}).items():
                if self.dims[axis]["kind"] != "time":
                    m = self.members[member]
                    lineage.add((axis, m["level"], m.get("parent_id")))
        scope = ("row", tid, units, frozenset(lineage))
        return [Fragment(s, scope, p["id"], ids, frozenset(related)) for s in blocks]

    def render(
        self, separator: str, detailed: bool, include_review: bool, chunking: RagChunking | None = None
    ) -> str:
        doc = self.data["document"]
        self.detailed = detailed
        self.chunking = chunking
        if chunking:
            self.model_count, self.model_limit = chunking.counter()
        self.arithmetic = defaultdict(set)
        if chunking:
            for (target, _, _), edges in self.calculations.items():
                if target in self.facts:
                    self.arithmetic[target].update(edge["target"] for edge in edges if edge["target"] in self.facts)
        with localcontext() as ctx:
            ctx.prec = 100
            changes = self.changes()
        report = self.data["quality_report"]
        overview = [
            self.tr("# مصادر البيانات", "# Source coverage"),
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
        sections: list[str | Fragment] = ["\n\n".join(overview)] if detailed or report.get("unresolved_pages") else []
        introduced = set()
        terminology = self.terminology()
        highlights = []
        pages = []
        # In focused exports lead with compact evidence, then the source
        # pages. Readers with uniform term weights often return ties in file
        # order. A summary retains its own page and table references.
        for page, passages in groupby(self.data["passages"], key=lambda p: p["page"]):
            head = "## " + self.tr("صفحة", "Page") + f" {page}"
            prose = []
            blocks: list[str | Fragment] = []
            page_items = list(passages)
            for i, p in enumerate(page_items):
                held = p["id"] not in self.passages
                is_prose = (
                    p["role"] in {"text", "paragraph", "body", "caption", "unit", "footnote"}
                    and "table_id" not in p
                    and "figure_id" not in p
                )
                if prose and (
                    held or not is_prose or self.local_path(p) != self.local_path(prose[-1])
                    or self.local_metadata.get(p["id"]) != self.local_metadata.get(prose[-1]["id"])
                ):
                    blocks.extend(self.prose(prose))
                    prose = []
                if held:
                    continue
                if p["role"] in {"doc_title", "paragraph_title"} and search_key(p["text"]) == self.book:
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
                    if not detailed and (self.residual_row(p) or p.get("figure_id")):
                        highlights.extend(self.passage(p))
                    else:
                        blocks.extend(self.passage(p))
            if prose:
                blocks.extend(self.prose(prose))
            if blocks and not (blocks[0].text if isinstance(blocks[0], Fragment) else blocks[0]).startswith("# "):
                first = blocks[0]
                blocks[0] = (
                    replace(first, text=head + "\n\n" + first.text)
                    if isinstance(first, Fragment)
                    else head + "\n\n" + first
                )
            pages.extend(blocks)
            if self.ar:
                pages.extend(self.parallel_lists(page_items))
            if detailed:
                pages.extend(terminology.get(page, ()))
        with localcontext() as ctx:
            ctx.prec = 100
            totals, details = period_panels(self)
            summaries, lookups, ranks = self.annual_views()
            if detailed:
                sections.extend(pages)
                sections.extend(self.breakdowns())
                sections.extend(totals)
                sections.extend(details)
                sections.extend(annual_grids(self))
                sections.extend(summaries)
                sections.extend(lookups)
                sections.extend(ranks)
            else:
                for blocks in terminology.values():
                    sections.extend(reversed(blocks))
                sections.extend(highlights)
                sections.extend(self.breakdowns())
                sections.extend(annual_grids(self))
                sections.extend(totals)
                sections.extend(lookups)
                sections.extend(summaries)
                sections.extend(details)
                sections.extend(ranks)
                sections.extend(pages)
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
        return _separate(sections or ["\n\n".join(overview)], separator, chunking)

    def prose(self, passages: list[Record]) -> list[str | Fragment]:
        first = passages[0]
        title = self.local_path(first)
        if not title:
            if any(p["role"] == "caption" for p in passages):
                title = self.tr("عنوان الجدول ووحدات القياس", "Table caption and units")
            elif any(p["role"] == "footnote" for p in passages):
                title = self.tr("حاشية", "Footnote")
        header = _join([title, self.local_metadata.get(first["id"], "")])
        lines = []
        cites = []
        keys = []
        for p in passages:
            citation = self.cite(p)
            available = max(1, self.budget - _count(header + citation))
            for start, end, _ in _pieces(p, available, self.data["document"]["languages"]):
                links = {p["id"]}
                for sentence in self.sentences[p["id"]]:
                    if sentence["start"] < end and sentence["end"] > start:
                        links.add(sentence["id"])
                        links.update(self.terms[sentence["id"]])
                keys.append(links)
                lines.append(_plain(p["text"][start:end]))
                cites.append(citation)
        cap = self.budget - _count(header) - 2 * max(map(_count, cites), default=0)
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
            heading = "# " + _join([header, loc])
            chunk = f"{heading}\n\n{body}"
            if sum(s.startswith(("•", "▪", "●", "- ")) for s in lines[left:right]) >= 2:
                dates = sorted(set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", body)))
                if dates:
                    extra = " · " + " · ".join(dates)
                    if _count(chunk + extra) + 4 <= self.budget:
                        chunk = heading + extra + chunk[len(heading) :]
            if refs:
                hint = self.tr("تطابق لفظي", "Matching labels") + " · " + self.preview(refs)
                if _count(chunk + "\n" + hint) + _count("## Page 1") <= self.budget:
                    chunk += "\n\n" + hint
            if self.chunking and all(p["role"] in {"text", "body", "paragraph"} for p in passages):
                members = frozenset().union(*keys[left:right])
                scope = ("prose", first["page"], tuple(first.get("section_path", ())), first["id"])
                results.append(Fragment(chunk, scope, entities=members))
            else:
                results.append(chunk)
        return results


def rag_markdown(
    evidence: Record,
    *,
    title: str = "",
    separator: str = SEPARATOR,
    detailed: bool = True,
    include_review: bool = False,
    chunking: RagChunking | None = None,
) -> str:
    """Render local evidence. The legacy title argument no longer prefixes retrieval chunks."""
    return _Markdown(evidence).render(separator, detailed, include_review, chunking or RagChunking.configured())
