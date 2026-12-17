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

Record = dict[str, Any]
SEPARATOR = "%%%%%%%%%%%%%%"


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
        self.figures = {f["id"]: f for f in data["figures"]}
        self.analytics = data.get("analytics", {})
        self.members = {m["id"]: m for m in self.analytics.get("dimension_members", [])}
        self.dims = {d["id"]: d for d in self.analytics.get("dimensions", [])}
        self.captions = {tid: ds["label"] for ds in self.analytics.get("datasets", []) for tid in ds["table_ids"]}
        self.coordinates = {}
        self.ambiguous = set()
        for o in self.analytics.get("observations", []):
            if o.get("issue"):
                self.ambiguous.add(o["fact_id"])
            elif o["fact_id"] in self.facts:
                if self.facts[o["fact_id"]]["numeric_value"] != o["value"]:
                    raise ValueError("Observation differs from its source fact")
                self.coordinates[o["fact_id"]] = o["dimensions"]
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
        self.entities = {e["id"]: e for e in data.get("semantic", {}).get("entities", [])}
        for mention in data.get("semantic", {}).get("mentions", []):
            self.terms[mention["sentence_id"]].add(mention["entity_id"])
        for edge in data.get("knowledge_graph", {}).get("edges", []):
            source, relation, target = edge["source"], edge["type"], edge["target"]
            if relation == "derived_from" and target in self.tables:
                self.sources[source].append(self.tables[target]["source_page"])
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

    def row(self, p: Record) -> list[str]:
        facts = self.rows[p["id"]]
        t = self.tables[p["table_id"]]
        caption = self.captions.get(t["id"], "")
        context = [_plain(caption), *map(_plain, p.get("row_context", []))]
        if t["id"] in self.continues:
            context.append(self.tr("تكملة جدول صفحة", "Continues table on page") + f" PDF {self.continues[t['id']]}")
        for note in self.context[t["id"]].values():
            context.append(_plain(note["text"]))
        details = []
        numbers = []
        keys = []
        printed = {f["column"] for f in facts}
        for f in facts:
            label = " / ".join(_plain(x) for x in f["column_path"])
            field = f"{label} = {_value(f)}" if label else _value(f)
            if "numeric_value" not in f and any(c.isalnum() for c in f["value"]):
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
                if parent := self.members[mid].get("parent_id"):
                    context.append(self.member(parent))
            if f.get("year") and str(f["year"]) not in label:
                field = f"{f['year']} · {field}"
            unit = _units(f)
            if unit and unit not in field and not f["value"].endswith(("%", "٪")):
                field += " " + unit
            for pid in sorted(self.notes[f["id"]]):
                note = self.passages[pid]
                field += f" · {_plain(note['text'])} ({self.cite(note)})"
            numbers.append(field)
        if p.get("review_status") == "partial":
            context.append(self.tr("صف جزئي، حُجبت خلايا للمراجعة", "Partial row with cells withheld for review"))
        if any(f["id"] in self.ambiguous for f in facts):
            context.append(
                self.tr(
                    "توجد قيم متكررة أو متعارضة، راجع الصف الأصلي قبل المقارنة",
                    "Repeated or conflicting coordinates. Check this row before comparing.",
                )
            )
        # Do not reconstruct a row from the raw matrix, which includes withheld cells.
        if not facts:
            return [self.block(p, self.tr("جدول", "Table"), _plain(p["text"]))]
        title = _join(details) or self.tr("جدول", "Table")
        header = _join(context)
        return self.pack(self.block(p, title, header), ["- " + s for s in numbers], keys)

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
                sources = _join([f"PDF {page}" for page in self.sources[fid]])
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
        series = defaultdict(dict)
        measures = {m["id"]: m for m in self.analytics.get("measures", [])}
        for o in self.analytics.get("observations", []):
            fid = o["fact_id"]
            if fid not in self.coordinates:
                continue
            coords = self.coordinates[fid]
            times = [k for k in coords if self.dims[k]["kind"] == "time"]
            if len(times) != 1 or self.dims[times[0]]["origin"] != "period:year":
                continue
            fixed = tuple(sorted((k, v) for k, v in coords.items() if k != times[0]))
            period = int(self.members[coords[times[0]]]["label"])
            series[o["measure_id"], fixed][period] = self.facts[fid]
        output = []
        for (mid, fixed), values in series.items():
            metric = measures[mid]
            pairs = [(a, b) for a, b in pairwise(sorted(values)) if a + 1 == b]
            if not pairs:
                continue
            labels = []
            for dim, member in sorted(fixed, key=lambda item: self.dims[item[0]]["origin"]):
                if parent := self.members[member].get("parent_id"):
                    labels.append(self.member(parent))
                labels.append(self.member(member))
            title = _join(labels) or _plain(metric["label"])
            percent = metric["unit"].get("unit_kind") == "percent"
            lines = []
            for a, b in pairs:
                old, new = values[a], values[b]
                refs = _join([self.cite(self.passages[f["passage_id"]]) for f in (old, new)])
                x, y = Decimal(old["numeric_value"]), Decimal(new["numeric_value"])
                delta = y - x
                change = f"{delta:+,f}"
                if percent:
                    change += self.tr(" نقطة مئوية", " percentage points")
                elif x > 0:
                    change += f" ({delta * 100 / x:+.2f}%)"
                lines.append(f"- {a} ({_value(old)}) → {b} ({_value(new)}) · {change} · {refs}")
            context = _join([_plain(metric["label"]), _units(values[pairs[0][0]])])
            label = self.tr("التغيّر المحسوب", "Calculated change")
            output.extend(self.pack(f"### {label} · {title}\n\n{context}", lines))
        return output

    def peers(self) -> list[str]:
        """Vary one axis at a time. Keep every other coordinate, level and metric fixed."""
        groups = defaultdict(list)
        measures = {m["id"]: m for m in self.analytics.get("measures", [])}
        for o in self.analytics.get("observations", []):
            fid = o["fact_id"]
            if fid not in self.coordinates:
                continue
            coords = self.coordinates[fid]
            metric = measures[o["measure_id"]]
            for k in metric["varying_dimensions"]:
                mid = coords[k]
                m = self.members[mid]
                fixed = tuple(sorted((d, v) for d, v in coords.items() if d != k))
                groups[metric["id"], k, m["level"], fixed].append((mid, self.facts[fid]))
        result = []
        for (metric, axis, level, fixed), items in groups.items():
            if len(items) < 2:
                continue
            dimension = self.dims[axis]
            temporal = dimension["kind"] == "time"
            if temporal:
                items.sort(key=lambda item: self.members[item[0]]["label"])
            label = _join([self.member(m) for _, m in fixed])
            title = _join([_plain(measures[metric]["label"]), _units(items[0][1])])
            lines = []
            keys = []
            for mid, f in items:
                parent = self.members[mid].get("parent_id")
                path = self.member(parent) + " › " if parent else ""
                cite = self.cite(self.passages[f["passage_id"]])
                lines.append(f"- {path}{self.member(mid)} = {_value(f)} · {cite}")
                keys.append({parent} if parent else set())
            if temporal:
                kind = self.tr("سلسلة زمنية", "Time series")
            elif level > 0:
                kind = self.tr("مقارنة الفئات الفرعية", "Subgroup comparison")
            else:
                kind = self.tr("مقارنة حسب", "Compare by") + " " + _plain(dimension["label"])
            heading = _join([label, kind])
            result.extend(self.pack(f"### {heading}\n\n{title}", lines, keys))
        return result

    def fact_label(self, f: Record) -> str:
        p = self.passages[f["passage_id"]]
        subjects = [_plain(x["value"]) for x in self.rows[p["id"]] if "numeric_value" not in x]
        column = " / ".join(_plain(s) for s in f["column_path"])
        name = _join([*subjects, str(f.get("year", "")), column])
        amount = _join([_value(f), _units(f)], " ")
        return f"{name} = {amount} · {self.cite(p)}"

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
            title = _join([_plain(self.captions.get(target["table_id"], "")), *map(_plain, p.get("row_context", []))])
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
        pages = defaultdict(set)
        for fid, coords in self.coordinates.items():
            for member in coords.values():
                pages[member].add(self.facts[fid]["source_page"])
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
            matches = sorted({page for mid in members for page in pages[mid]})
            if not matches:
                continue
            # The term is quoted, not interpreted. The same spelling can refer to different entities.
            heading = self.tr("تطابق لفظي بين النص والجداول", "Text and table label match")
            label = self.tr("ورد في النص", "Mentioned in text")
            locations = sorted({p["source_page"] for p in passages.values()})
            title = f"### {heading} · {_plain(entity['label'])}"
            table_label = self.tr("جداول تحمل اللفظ نفسه", "Table pages with this label")
            rows = [f"- {label} · PDF {page}" for page in locations]
            rows.extend(f"- {table_label} · PDF {page}" for page in matches)
            blocks.extend(self.pack(title, rows))
        return blocks

    def render(self, title: str) -> str:
        doc = self.data["document"]
        name = title or doc.get("title") or self.tr("محتوى المستند", "Document evidence")
        self.source = "# " + _plain(name)
        report = self.data["quality_report"]
        overview = [
            self.source,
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
        sections = ["\n\n".join(overview)]
        for page, passages in groupby(self.data["passages"], key=lambda p: p["page"]):
            head = "## " + self.tr("صفحة", "Page") + f" {page}"
            prose = []
            blocks = []
            for p in passages:
                held = p["id"] not in self.passages
                is_prose = p["role"] in {"text", "paragraph", "body"} and "table_id" not in p and "figure_id" not in p
                if prose and (held or not is_prose or p.get("section_path") != prose[-1].get("section_path")):
                    blocks.extend(self.prose(prose))
                    prose = []
                if held:
                    continue
                if is_prose:
                    prose.append(p)
                else:
                    blocks.extend(self.passage(p))
            if prose:
                blocks.extend(self.prose(prose))
            if blocks:
                blocks[0] = head + "\n\n" + blocks[0]
            sections.extend(blocks)
        with localcontext() as ctx:
            ctx.prec = 100
            for label, build in [
                (self.tr("فهرس الروابط اللفظية", "Text and table references"), self.mentions),
                (self.tr("العلاقات الحسابية الموثّقة", "Checked arithmetic relationships"), self.relationships),
                (self.tr("مقارنة الفئات حسب السنة", "Category comparisons by year"), self.peers),
                (self.tr("المقارنات السنوية المحسوبة", "Calculated annual comparisons"), self.changes),
            ]:
                blocks = build()
                if blocks:
                    blocks[0] = f"## {label}\n\n" + blocks[0]
                    sections.extend(blocks)
        # A literal delimiter in the input must never introduce a second boundary.
        chunks = [section if i == 0 else self.source + "\n\n" + section for i, section in enumerate(sections)]
        return ("\n\n" + SEPARATOR + "\n\n").join(c.replace(SEPARATOR, "&#37;" * len(SEPARATOR)) for c in chunks) + "\n"

    def prose(self, passages: list[Record]) -> list[str]:
        title = " › ".join(map(_plain, passages[0].get("section_path", []))) or self.tr("نص", "Text")
        header = "### " + title
        lines = []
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
                lines.append(f"{_plain(p['text'][start:end])}  \n{citation}")
        return self.pack(header, lines, keys, join="\n\n")


def rag_markdown(evidence: Record, *, title: str = "") -> str:
    """Render the pre-ingestion JSON as one text-only document without a model or the PDF."""
    return _Markdown(evidence).render(title)
