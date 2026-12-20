"""Discover axes from released cell evidence. No document-specific schemas or value lists."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .book import search_key
from .digits import normalize_digits
from .knowledge_graph import _period_labels
from .statistical_checks import _role, column_context, year

# Extraction tolerances and evidence requirements.
_MIN_CONTINUATION_LABEL_ROWS = 2
_MIN_WIDE_LABEL_ROW_SPAN = 2
_MIN_WIDE_LABEL_COLUMN_SPAN = 2
_MIN_MIRRORED_LABEL_LAST_COLUMN_INDEX = 2
_MIN_PROFILE_AXES = 2
_MIN_REPEATED_GROUP_OFFSETS = 2
_MIN_DISTINCT_PERIOD_GROUPS = 2
_MIN_GROUP_HEADINGS = 2
_BILINGUAL_HEADER_LINES = 2
_MIN_IDENTITY_GROUP_SIZE = 3
_MIN_IDENTITY_LABELS = 6


if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]
Key = Callable[..., str]
Rows = dict[int, dict[int, Record]]


def _text(label: str) -> str:
    return " ".join(normalize_digits(label).split())


def _period(label: str) -> tuple[str, str] | None:
    """Recognize explicit time values, never treat arbitrary amounts as dates."""
    label = normalize_digits(label)
    if y := year(label):
        return "year", str(y)
    match = re.fullmatch(r"(?i)(?:Q([1-4])\s*[-/]?\s*(\d{4})|(\d{4})\s*[-/]?\s*Q([1-4]))", label.strip())
    if match:
        a, b, c, d = match.groups()
        return "quarter", f"{b or c}-Q{a or d}"
    if re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", label.strip()):
        return "month", label.strip()
    return None


def _horizontal(previous: Record, current: Record, data: dict[str, Rows]) -> bool:
    """Allow an explicit continued panel with disjoint year columns and identical label sequences."""
    if not current.get("part", {}).get("continued") or current["page"] != previous["page"] + 1:
        return False
    if current.get("part", {}).get("number") != previous.get("part", {}).get("number"):
        return False

    def signature(t: Record) -> tuple:
        paths = t["column_paths"]
        labels = [c for c, path in enumerate(paths) if len(path) != 1 or not year(path[0])]
        dates = [year(p[0]) for c, p in enumerate(paths) if c not in labels]
        rows = data[t["id"]]
        names = [
            tuple(search_key(row[c]["value"]) for c in labels if c in row and "numeric_value" not in row[c])
            for row in rows.values()
            if any("numeric_value" in f for f in row.values())
        ]
        return dates, ([paths[c] for c in labels], names, t.get("unit_label"))

    a, left = signature(previous)
    b, right = signature(current)
    return bool(a and b and set(a).isdisjoint(b) and len(left[1]) >= _MIN_CONTINUATION_LABEL_ROWS and all(left[1]) and left == right)


def wide_label_origins(table: Record) -> dict[tuple[int, int], tuple[int, int]]:
    """Explicit multi-column row headers on the margins of a vertical time series."""
    origins = {}
    cells = table["cells"]
    width = len(table["column_paths"])
    years = table.get("year_columns", [])
    if len(years) != 1:
        return origins
    ready = {q["row"] for q in table["row_quality"] if q["status"] == "ready" and not q["excluded_columns"]}
    for r, c, h, w in table.get("cellSpans", []):
        if h < _MIN_WIDE_LABEL_ROW_SPAN or w < _MIN_WIDE_LABEL_COLUMN_SPAN or c < 0 or c + w > width or (c != 0 and c + w != width):
            continue
        if r < 0 or r + h > len(cells) or c <= years[0] < c + w:
            continue
        rows = range(r, r + h)
        if not all(i in ready and len(cells[i]) == width and year(cells[i][years[0]]) for i in rows):
            continue
        block = [(i, j) for i in rows for j in range(c, c + w)]
        if not any(ch.isalpha() for ch in cells[r][c]) or any(cells[i][j].strip() for i, j in block[1:]):
            continue
        for coord in block:
            origins[coord] = (r, c)
    return origins


def _profile(rows: Rows, paths: list[list[str]]) -> tuple[list[int], bool, dict[int, str]]:
    columns = defaultdict(list)
    for row in rows.values():
        for c, f in row.items():
            columns[c].append(f)
    last = len(paths) - 1
    # Identical mirrored numeric labels (for example an ordinal) between bilingual labels
    # are row coordinates, even if the original parser emitted them as numbers.
    pairs = {(row[0]["value"], row[last]["value"]) for row in rows.values() if 0 in row and last in row}

    def script(s: str) -> tuple[bool, bool]:
        return bool(re.search("[a-zA-Z]", s)), bool(re.search("[ء-ي]", s))

    different = [(a, b) for a, b in pairs if a != b]
    paired = (
        last >= _MIN_MIRRORED_LABEL_LAST_COLUMN_INDEX
        and bool(different)
        and all((0 in row) == (last in row) for row in rows.values())
        and all({script(a), script(b)} == {(True, False), (False, True)} for a, b in different)
    )
    axes = []
    periods = {}
    for c, values in sorted(columns.items()):
        if any("numeric_value" in f for f in values) and not (paired and c in (0, last)):
            continue
        samples = [f["value"] for f in values]
        times = {p[0] if (p := _period(s)) else None for s in samples}
        if len(times) == 1 and None not in times:
            periods[c] = times.pop()
        elif any(any(ch.isalnum() for ch in s) for s in samples):
            axes.append(c)

    # Repeated labels can have different translations or numbering in different
    # branches. Only fold pairs that are one-to-one within their source hierarchy.
    mirrored = False
    if len(axes) >= _MIN_PROFILE_AXES and axes[0] == 0 and axes[-1] == last:
        scoped = {
            (tuple(row[0].get("ancestor_rows", [])), row[0]["value"], row[last]["value"])
            for row in rows.values()
            if 0 in row and last in row
        }
        mirrored = paired and len({(p, a) for p, a, b in scoped}) == len(scoped) == len({(p, b) for p, a, b in scoped})
        if mirrored:
            axes.pop()
    return axes, mirrored, periods


def _repeated_groups(rows: Rows, axis: int) -> dict[int, int]:
    """Require complete blocks with distinct headings and the same ordered child labels."""
    labels = [(r, _text(row[axis]["value"])) for r, row in sorted(rows.items()) if axis in row]
    if len(labels) < _MIN_IDENTITY_LABELS or len(labels) != len(rows):
        return {}
    first = labels[1][1]
    offsets = [i for i, (_, v) in enumerate(labels) if v == first]
    if len(offsets) < _MIN_REPEATED_GROUP_OFFSETS:
        return {}
    size = offsets[1] - offsets[0]
    if size < _MIN_IDENTITY_GROUP_SIZE or len(labels) % size or offsets != list(range(1, len(labels), size)):
        return {}
    headings = {v for _, v in labels[::size]}
    children = [v for _, v in labels[1:size]]
    if len(headings) != len(offsets) or headings.intersection(children) or len(set(children)) != len(children):
        return {}
    if any([v for _, v in labels[i + 1 : i + size]] != children for i in range(0, len(labels), size)):
        return {}
    return {r: labels[i - i % size][0] for i, (r, _) in enumerate(labels)}


def _header_axes(paths: list[list[str]], numeric: set[int]) -> dict[tuple[int, int], str]:
    """Pivot repeated header levels. Keep unclassified leaf measures distinct."""
    roles = {}
    for c in sorted(numeric):
        for i, label in enumerate(paths[c]):
            if _period(label):
                continue
            tags = [k for k in column_context([label]) if k != "unit"]
            if len(tags) == 1:
                roles[c, i] = tags[0]
            elif i + 1 < len(paths[c]) and not any(_period(x) for x in paths[c][i + 1 :]):
                # A repeated inner heading under distinct parents establishes a pivot.
                siblings = {
                    paths[j][i]
                    for j in numeric
                    if len(paths[j]) > i + 1 and paths[j][:i] == paths[c][:i] and paths[j][i + 1 :] == paths[c][i + 1 :]
                }
                if len(siblings) > 1 and all(not _period(x) for x in siblings):
                    roles[c, i] = f"header {i + 1}"
    return roles


def period_labels(table: Record, rows: Rows) -> dict[int, tuple[str, ...]]:
    """Recover a repeated code + description split over the first two years of each block.

    Require the same period sequence and matching codes at both edges. Read
    released labels only, leaving physical cell values and coordinates intact.
    """
    years = table.get("year_columns", [])
    if len(years) != 1:
        return {}
    last = len(table["column_paths"]) - 1
    spans = {(r, c, h) for r, c, h, w in table.get("cellSpans", []) if h > 1 and w == 1}
    patterns = defaultdict(list)
    for start, col, height in sorted(spans):
        if col or (start, last, height) not in spans:
            continue
        block = range(start - 1, start + height)
        if not all(years[0] in rows.get(i, {}) for i in block):
            continue
        dates = tuple(year(rows[i][years[0]]["value"]) for i in block)
        if None in dates or len(set(dates)) != len(dates):
            continue
        if not all(c in rows[i] and "numeric_value" not in rows[i][c] for i in (start - 1, start) for c in (0, last)):
            continue
        labels = [_text(rows[start - 1][c]["value"]) for c in (0, last)]
        matches = [re.fullmatch(r"([^\d]+?)\s+(\d+)", label) for label in labels]
        if not all(matches) or matches[0][2] != matches[1][2]:
            continue
        names = tuple([*labels, *[_text(rows[start][c]["value"]) for c in (0, last)]])
        patterns[dates, matches[0][1], matches[1][1]].append((block, names))
    result = {}
    for groups in patterns.values():
        if len({names[0] for _, names in groups}) < _MIN_DISTINCT_PERIOD_GROUPS:
            continue
        for block, names in groups:
            result.update(dict.fromkeys(block, names))
    return result


class _Discovery:
    def __init__(self, key: Key) -> None:
        self.key = key
        self.datasets: dict[str, Record] = {}
        self.dimensions: dict[str, Record] = {}
        self.members: dict[str, Record] = {}
        self.measures: dict[str, Record] = {}
        self.observations: list[Record] = []
        self.excluded = Counter()
        self.index: dict[str, list[int]] = defaultdict(list)

    def discover(self, t: Record, rows: Rows, root: str, caption: str, skip: set[str]) -> None:
        paths = t["column_paths"]
        axes, mirrored, periods = _profile(rows, paths)
        numeric = {c for row in rows.values() for c, f in row.items() if "numeric_value" in f}
        if not numeric:
            return
        roles = _header_axes(paths, numeric)
        ds = "ds_" + self.key(root)
        dataset = self.datasets.setdefault(
            ds, dict(id=ds, label=caption, table_ids=[], measure_ids=[], dimension_ids=[])
        )
        dataset["table_ids"].append(t["id"])
        merged = {
            coord: rows[i][j]
            for coord, (i, j) in wide_label_origins(t).items()
            if coord[1] in axes and j in rows.get(i, {}) and "numeric_value" not in rows[i][j]
        }
        for r, c, h, w in t.get("cellSpans", []):
            if w == 1 and h > 1 and c in axes and c in rows.get(r, {}):
                for rr in range(r + 1, min(r + h, len(t["cells"]))):
                    if rr in rows:
                        merged[rr, c] = rows[r][c]

        def member(
            axis: str,
            label: str,
            value: str,
            kind: str = "categorical",
            *,
            aliases: tuple = (),
            parent: str | None = None,
            level: int = 0,
        ) -> tuple[str, str]:
            dim = "dim_" + self.key(ds, axis)
            if dim not in self.dimensions:
                self.dimensions[dim] = dict(id=dim, dataset_id=ds, label=label, kind=kind, origin=axis)
                dataset["dimension_ids"].append(dim)
            name = _text(value)
            mid = "mem_" + self.key(dim, name, level, parent)
            m = self.members.setdefault(mid, dict(id=mid, dimension_id=dim, label=name, level=level))
            if parent:
                m["parent_id"] = parent
            for alias in aliases:
                if alias and alias != name and alias not in m.setdefault("aliases", []):
                    m["aliases"].append(alias)
            return dim, mid

        # Group delimiters are evidence of depth, never of a specific administrative level.
        def heading(row: dict[int, Record]) -> bool:
            return bool(axes) and any(
                re.search(r":\s*[-–]?$", row[c]["value"].strip())
                for c in ([axes[0], len(paths) - 1] if mirrored else [axes[0]])
                if c in row
            )

        # Punctuation inside multi-year labels does not start a parent group.
        grouped = not periods and sum(heading(row) for row in rows.values()) >= _MIN_GROUP_HEADINGS
        combined = period_labels(t, rows) if mirrored else {}
        repeats = _repeated_groups(rows, axes[0]) if len(axes) == 1 and not periods and not grouped else {}
        active = None
        parents = {}
        for r, row in sorted(rows.items()):
            coords = {}
            incomplete = False
            for c in axes:
                cell = row.get(c) or merged.get((r, c))
                if not cell:
                    incomplete = True
                    continue
                label = " / ".join(map(_text, paths[c])) or f"Column {c + 1}"
                # A repeated group heading is a separate dimension. Never sum a
                # printed parent together with its children.
                if r in repeats:
                    root_row = rows[repeats[r]]
                    dim, mid = member(
                        "group:" + str(c),
                        label + " (group)",
                        root_row[c]["value"],
                        aliases=(root_row[len(paths) - 1]["value"],) if mirrored else (),
                    )
                    coords[dim] = mid
                    if repeats[r] == r:
                        continue
                names = [cell["value"]]
                if mirrored and c == 0 and len(paths) - 1 in row:
                    names.append(row[len(paths) - 1]["value"])
                if c == 0 and r in combined:
                    names = list(combined[r])
                if grouped and c == axes[0] and heading(row):
                    names = [re.sub(r"\s*:\s*[-–]?$", "", s.strip()) for s in names]
                    active = None
                ancestor = cell.get("ancestor_rows", [])
                parent = parents.get(ancestor[-1]) if ancestor else active
                is_total = any(_role(s) == "total" for s in names)
                if is_total:
                    parent = None
                dim, mid = member(
                    f"column:{c}",
                    label,
                    names[0],
                    aliases=tuple(names[1:]),
                    parent=parent if c == axes[0] else None,
                    level=-1 if is_total else (len(ancestor) or int(bool(parent))) if c == axes[0] else 0,
                )
                coords[dim] = mid
                if c == axes[0]:
                    parents[r] = mid
                    if grouped and heading(row):
                        active = mid
                    elif is_total:
                        # A total ends the preceding block. Later independent
                        # indicators must not become children of that block.
                        active = None
            for c, kind in periods.items():
                if c not in row:
                    incomplete = True
                    continue
                _, period = _period(row[c]["value"])
                dim, mid = member("period:" + kind, kind, period, "time")
                if dim in coords and coords[dim] != mid:
                    incomplete = True
                coords[dim] = mid
            for c, f in row.items():
                if "numeric_value" not in f:
                    continue
                if f["id"] in skip:
                    self.excluded["period_label"] += 1
                    continue
                if c in axes or (mirrored and c == len(paths) - 1):
                    self.excluded["row_label"] += 1
                    continue
                if incomplete:
                    self.excluded["missing_dimension"] += 1
                    continue
                dims = coords.copy()
                residual = []
                conflict = False
                for i, label in enumerate(paths[c]):
                    period = _period(label)
                    if period:
                        kind, value = period
                        dim, mid = member("period:" + kind, kind, value, "time")
                    elif (c, i) in roles:
                        role = roles[c, i]
                        lines = tuple(map(_text, label.splitlines()))
                        dim, mid = member("header:" + role, role, label, aliases=lines if len(lines) == _BILINGUAL_HEADER_LINES else ())
                    else:
                        residual.append(_text(label))
                        continue
                    if dim in dims and dims[dim] != mid:
                        conflict = True
                    dims[dim] = mid
                if f.get("year"):
                    dim, mid = member("period:year", "year", str(f["year"]), "time")
                    if dim in dims and dims[dim] != mid:
                        conflict = True
                    dims[dim] = mid
                for key in ("parent_section_row", "section_row"):
                    if key in f:
                        labels = [v["value"] for v in rows.get(f[key], {}).values() if "numeric_value" not in v]
                        if not labels:
                            conflict = True
                            continue
                        dim, mid = member(key, key.replace("_", " "), " / ".join(labels))
                        dims[dim] = mid
                if conflict:
                    self.excluded["conflicting_context"] += 1
                    continue
                unit = {k: f[k] for k in ("unit_kind", "currency", "scale", "unit_en", "unit") if k in f}
                label = " / ".join(residual)
                measure = "metric_" + self.key(ds, residual, unit, sorted(dims))
                if measure not in self.measures:
                    self.measures[measure] = dict(
                        id=measure,
                        dataset_id=ds,
                        label=" · ".join(filter(None, [dataset["label"], label])) or "Value",
                        header=residual,
                        unit=unit,
                        dimension_ids=list(dims),
                    )
                    dataset["measure_ids"].append(measure)
                obs = dict(fact_id=f["id"], measure_id=measure, dimensions=dims, value=f["numeric_value"])
                self.index[measure].append(len(self.observations))
                self.observations.append(obs)

    def export(self) -> Record:
        for measure, offsets in self.index.items():
            metric = self.measures[measure]
            groups = defaultdict(list)
            for i in offsets:
                obs = self.observations[i]
                groups[tuple(sorted(obs["dimensions"].items()))].append(obs)
            slices = defaultdict(set)
            varying = set()
            for group in groups.values():
                if len(group) > 1:
                    issue = "duplicate" if len({o["value"] for o in group}) == 1 else "conflicting_values"
                    self.excluded[issue] += len(group)
                    for obs in group:
                        obs["issue"] = issue
                    continue
                coords = group[0]["dimensions"]
                for dim, mid in coords.items():
                    if dim in varying:
                        continue
                    fixed = tuple(coords[k] for k in metric["dimension_ids"] if k != dim)
                    bucket = (dim, self.members[mid]["level"], fixed)
                    slices[bucket].add(mid)
                    if len(slices[bucket]) > 1:
                        varying.add(dim)
            metric["varying_dimensions"] = [dim for dim in metric["dimension_ids"] if dim in varying]
            metric["operations"] = ["filter"]
            if metric["varying_dimensions"]:
                metric["operations"] += ["compare", "rank"]
                if metric["unit"].get("unit_kind") == "percent":
                    metric["operations"].append("percentage_points")
                else:
                    metric["operations"] += ["difference", "percent_change"]
        return dict(
            schema_version="1.0",
            datasets=list(self.datasets.values()),
            dimensions=list(self.dimensions.values()),
            dimension_members=list(self.members.values()),
            measures=list(self.measures.values()),
            observations=self.observations,
            measure_index=dict(self.index),
            issues=dict(self.excluded),
        )


def discover(doc: PreIngestionDocument, key: Key) -> Record:
    released = {p["id"]: p for p in doc.retrieval_passages()}
    data = defaultdict(lambda: defaultdict(dict))
    nums = defaultdict(list)
    for f in doc.table_facts:
        if f["passage_id"] in released:
            data[f["table_id"]][f["row"]][f["column"]] = f
            if "numeric_value" in f:
                nums[f["passage_id"]].append(f)
    skip = _period_labels(nums, {t["id"]: len(t["column_paths"]) for t in doc.tables})
    captions = {(p["page"], p["locator"]) for p in released.values() if "table_id" not in p}
    out = _Discovery(key)
    roots = {}
    previous = None
    for t in doc.tables:
        tid = t["id"]
        prior = t.get("part", {}).get("previous_table_id")
        if not prior and previous and _horizontal(previous, t, data):
            prior = previous["id"]
        root = roots[tid] = roots.get(prior, tid)
        previous = t
        if tid not in data:
            continue
        caption = (
            " ".join(map(_text, t.get("caption_text", [])))
            if all((t["page"], loc) in captions for loc in t.get("context_locators", []))
            else ""
        )
        if not caption and root == tid:
            caption = " / ".join(t.get("section_path", []))
        out.discover(t, data[tid], root, caption, skip)
    return out.export()
