"""Recover nested dimensions without changing the printed grid or inferring new values."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any

from .book import search_key
from .statistical_checks import literal_number, year

# Extraction tolerances and evidence requirements.
_MIN_RANGE_DIMENSION_COLUMNS = 3
_MIN_RANGE_DIMENSION_PAIRS = 2
_MIN_SECTION_SUPPORT = 2
_MIN_SECTION_GROUP_NODES = 3
_MIN_DISTINCT_GROUP_CHILDREN = 2
_MIN_REPEATED_SECTION_PEERS = 2
_MIN_REPEATED_SECTION_CHILDREN = 2
_MIN_MARKED_PEER_BLOCKS = 2
_MIN_SECTION_LAST_COLUMN_INDEX = 3
_SECTION_SCOPE_ROW_LIMIT = 3
_MIN_DASH_SECTION_SCOPE_ROWS = 2
_PAIRED_SECTION_SCOPE_ROWS = 2
_MIN_CURRENCY_SECTIONS = 2
_WRAPPED_SECTION_PARTS = 2
_MIN_MIRRORED_PATHS = 3
_MIN_HIERARCHY_CHILDREN = 3
_MIN_UNHEADED_SECTION_LABELS = 3
_MIN_RATIO_COLUMNS = 3
_MIN_REPEAT_PERIOD = 3
_MIN_SECTION_REPETITIONS = 3
_MIN_REPEATED_SECTION_SIZE = 4
_MIN_HIERARCHICAL_TABLE_COLUMNS = 4
_MIN_SECTION_COLUMN_PATHS = 4
_MIN_SECTION_ROW_COLUMNS = 4

_MIN_SECTION_CHILD_OVERLAP_RATIO = .6


Record = dict[str, Any]
_RANGE = re.compile(r"(\d+)\s*[-–]\s*(\d+)|(\d+)\s*\+")
_DASH = re.compile(r"^[-–•]")
_TOTAL = re.compile(r"^(?:grand\s+total|الإجمالي العام|الاجمالي العام)\s*[:.-]*$", re.I)
_SECTION_NUMBER = re.compile(r"^(?:section|chapter|القسم|الفصل|الباب)\s*([\d]+|[IVXLCDM]+)\s*[:.-]*$", re.I)


def expand_table_cells(
    cells: list[list[str]], spans: list[list[int]], header_rows: int = 1,
) -> tuple[list[list[str]], dict[str, list[list[int]]]]:
    """Repeat verified merged cells and recover the section label of annual rows.

    The source matrix is immutable. The origins record which printed cells
    supply each inherited or combined value, including a section number and
    its separately printed description.
    """
    expanded = [list(row) for row in cells]
    origins: dict[str,list[list[int]]] = {}
    occupied = set()
    valid = []
    for span in spans:
        if len(span)!=4 or any(not isinstance(v,int) or isinstance(v,bool) for v in span):
            continue
        r,c,h,w=span
        if r<0 or c<0 or h<1 or w<1 or h*w<2 or r+h>len(cells) or any(c+w>len(cells[rr]) for rr in range(r,r+h)):
            continue
        value=cells[r][c]
        area={(rr,cc) for rr in range(r,r+h) for cc in range(c,c+w)}
        if not value.strip() or area&occupied or any(cells[rr][cc].strip() and cells[rr][cc]!=value for rr,cc in area):
            continue
        occupied.update(area)
        valid.append((r,c,h,w))
        for rr,cc in area-{(r,c)}:
            expanded[rr][cc]=value
            origins[f"{rr}:{cc}"]=[[r,c]]
    for r,c,h,w in valid:
        start=r-1
        if start<header_rows or h<2 or w!=1 or c>=len(cells[start]):
            continue
        heading=cells[start][c].strip()
        description=cells[r][c].strip()
        if not _SECTION_NUMBER.fullmatch(heading) or not any(ch.isalpha() for ch in description) or _SECTION_NUMBER.fullmatch(description):
            continue
        # A section number on the first annual row and a vertically merged
        # description on the following rows is one recurring dimension.
        if not any(
            all(v is not None for v in years) and len(set(years)) == len(years)
            and all(abs(b-a)==1 for a,b in zip(years,years[1:]))
            for col in range(min(map(len,cells[start:r+h]))) if col!=c
            for years in [[year(row[col]) for row in cells[start:r+h]]]
        ):
            continue
        combined=f"{heading.rstrip(' :')} : {description}"
        for rr in range(start,r+h):
            expanded[rr][c]=combined
            origins[f"{rr}:{c}"]=[[start,c],[r,c]]
    return expanded,origins


def table_segments(cells: list[list[str]], header_rows: int, spans: list[list[int]], paths: list[list[str]]) -> list[Record]:
    """Expose section-sized table views with repeated headers and source row indices.

    The canonical cells are never modified. A cut requires a populated section
    label, blank measurement columns and following measured rows. Vertical
    merged cells cannot be severed by a cut.
    """
    width = max(map(len,cells),default=0)
    if not 1 <= header_rows < len(cells) or width < 3:
        return []
    counts = Counter(c for row in cells[header_rows:] for c,value in enumerate(row) if literal_number(value) is not None)
    data_columns = {c for c,n in counts.items() if n >= 2 and n >= .20*max(counts.values(),default=0)}
    if len(data_columns)<2:
        return []

    def measured(row):
        return any(c<len(row) and literal_number(row[c]) is not None for c in data_columns)

    def heading(row):
        if len(row)!=width or any(row[c].strip() for c in data_columns):
            return False
        labels = [v.strip() for c,v in enumerate(row) if c not in data_columns and v.strip()]
        return bool(labels) and any(any(ch.isalpha() for ch in s) for s in labels) and not any(
            re.match(r"^(?:[-–•]\s+|source\b|notes?\b|المصدر|ملاحظة)",s,re.I) for s in labels
        )

    starts = [header_rows]
    have_data = False
    for r in range(header_rows,len(cells)):
        row = cells[r]
        if measured(row):
            have_data = True
        elif have_data and heading(row) and any(measured(v) for v in cells[r+1:r+5]) and not any(i < r < i+h for i,c,h,w in spans):
            starts.append(r)
            have_data = False
    if len(starts)<2:
        return []
    if not have_data:
        starts.pop()
    if len(starts)<2:
        return []
    sections = []
    for start,end in zip(starts,[*starts[1:],len(cells)],strict=True):
        source_rows = [*range(header_rows),*range(start,end)]
        positions = {r:i for i,r in enumerate(source_rows)}
        section_rows = []
        for r in range(start,end):
            if not heading(cells[r]):
                break
            section_rows.append(r)
        mapped_spans = [[positions[r],c,h,w] for r,c,h,w in spans if r in positions and all(i in positions and positions[i]==positions[r]+i-r for i in range(r,r+h))]
        source_cells=[list(cells[r]) for r in source_rows]
        expanded, origins=expand_table_cells(source_cells,mapped_spans,header_rows)
        sections.append(dict(cells=expanded,headerRowCount=header_rows,
                             sourceRows=source_rows,sectionRows=section_rows,cellSpans=mapped_spans,
                             columnHeaderPaths=[list(path) for path in paths],sourceRowStart=start,sourceRowEnd=end,
                             **({"sourceCells":source_cells,"expandedCellOrigins":origins} if origins else {})))
    return sections


def repair_headers(paths: list[list[str]]) -> list[list[str]]:
    """A rotated bilingual band can have bottom-to-top Latin glyphs and intact Arabic."""
    def mirrored(s: str) -> bool:
        return bool(re.search(r"[ء-ي]", s) and re.search(r"\b[a-z]{2,}[A-Z]\b", s))

    # Require a known reversed anchor and several independent direction cues at the same level.
    levels = set()
    for path in paths:
        for i, label in enumerate(path):
            if mirrored(label) and re.search(r"\b(?:latoT|egarevA|rebmuN)\b", label):
                if sum(len(p) > i and mirrored(p[i]) for p in paths) >= _MIN_MIRRORED_PATHS:
                    levels.add(i)
    if not levels:
        return paths
    result = []
    for path in paths:
        corrected = []
        for i, label in enumerate(path):
            parts = re.findall(r"[a-zA-Z]+(?:-[a-zA-Z]+)*", label)
            if (i in levels and parts and re.search("[ء-ي]", label)
                    and not re.search(r"[0-9%]", label)
                    and (mirrored(label) or any(x in {"lA", "dA", "hdA", "hsA"} for x in parts))
                    and not any(re.fullmatch("[A-Z][a-z]{2,}", x) for x in parts)):
                arabic = " ".join(re.sub(r"[a-zA-Z-]+", " ", label).split())
                label = arabic + "\n" + " ".join(parts)[::-1]
            corrected.append(label)
        result.append(corrected)
    return result


def range_dimensions(cells: list[list[str]], width: int) -> bool:
    """Recognise numeric interval keys printed on both margins, including RTL endpoint order."""
    if width < _MIN_RANGE_DIMENSION_COLUMNS:
        return False
    pairs = set()
    for row in cells:
        if len(row) != width:
            continue
        a, b = (_RANGE.fullmatch(search_key(row[j])) for j in (0, -1))
        if not a and not b:
            if any(literal_number(row[c]) is not None for c in (0, -1)):
                return False
            continue
        if not a or not b or sorted(a.groups("")) != sorted(b.groups("")):
            return False
        pairs.add(a.groups())
    return len(pairs) >= _MIN_RANGE_DIMENSION_PAIRS


def _key(label: str) -> str:
    return search_key(label).strip(" :.-–")


def _supports(total: list[Decimal | None], values: list[list[Decimal | None]]) -> bool:
    """Check a proposed split at the printed precision. Missing operands supply no evidence."""
    support = 0
    for target, *terms in zip(total, *values):
        if target is None or None in terms:
            continue
        if any(x < 0 for x in (target, *terms)):
            return False
        tolerance = sum(Decimal(1).scaleb(min(x.as_tuple().exponent, 0)) for x in (target, *terms)) / 2
        if all(x == x.to_integral_value() for x in (target, *terms)):
            tolerance = 0
        if abs(target - sum(terms)) > tolerance:
            return False
        if target != 0:
            support += 1
    return support >= _MIN_SECTION_SUPPORT


def _groups(indices: list[int], labels: dict[int, str], values: dict[int, list[Decimal | None]]) -> dict[int, int]:
    """Maximum-weight non-overlapping groups, then roll up winners to find outer levels.

    Repeated sibling sequences give structural evidence even for non-additive rates.
    A different sequence needs an explicit heading or a repeated child plus reconciliation.
    A row without a supported parent can always be left independent at zero cost.
    """
    parents = {}
    keys = {i: _key(labels[i]) for i in indices}
    frequency = Counter(keys.values())
    nodes = indices
    while len(nodes) >= _MIN_SECTION_GROUP_NODES:
        n = len(nodes)
        words = [keys[i] for i in nodes]
        options = defaultdict(list)
        for i, head in enumerate(nodes[:-2]):
            if not words[i]:
                continue
            seen = set()
            marked = labels[head].rstrip().endswith((":", ":-", "-:"))
            for end in range(i + 2, min(i + 14, n) + 1):
                token = words[end - 1]
                if (not token or token in seen or token == words[i]
                        or re.match(r"^(?:grand total|total |surplus|deficit)", token)):
                    break
                seen.add(token)
                if len(seen) < _MIN_DISTINCT_GROUP_CHILDREN:
                    continue
                size = end - i
                # The complete adjacent block must repeat, with a different parent.
                peers = set()
                for direction in (-size, size):
                    for j in (i + direction, i + 2 * direction):
                        if not (0 <= j <= n - size and words[j] not in seen
                                and words[j + 1:j + size] == words[i + 1:end]):
                            break
                        peers.add(words[j])
                peers.discard(words[i])
                repeat = bool(peers)
                children = nodes[i + 1:end]
                bullets = marked and not _DASH.match(labels[head]) and all(_DASH.match(labels[c]) for c in children)
                if not (repeat or marked or any(frequency[keys[c]] > 1 for c in children)):
                    continue
                sums = _supports(values[head], [values[c] for c in children])
                empty = all(v is None for c in nodes[i:end] for v in values[c])
                if not sums and not (repeat and (size >= _MIN_REPEATED_SECTION_SIZE or len(peers) >= _MIN_REPEATED_SECTION_PEERS or bullets or marked or empty)) and not (
                    bullets and (end == n or not _DASH.match(labels[nodes[end]]))
                ):
                    continue
                if not repeat and not (marked or sum(frequency[keys[c]] > 1 for c in children) >= _MIN_REPEATED_SECTION_CHILDREN):
                    continue
                # Collapse an explicit inner list before its enclosing repeated panel.
                weight = (size - 1) * (4 * sums + 3 * repeat + 18 * bullets + marked)
                options[i].append((end, weight))
        score = [0] * (n + 1)
        stop = list(range(1, n + 1))
        for i in reversed(range(n)):
            score[i] = score[i + 1]
            for end, weight in options[i]:
                if weight + score[end] > score[i]:
                    score[i], stop[i] = weight + score[end], end
        if not score[0]:
            break
        roots = []
        i = 0
        while i < n:
            roots.append(nodes[i])
            for j in nodes[i + 1:stop[i]]:
                parents[j] = nodes[i]
            i = stop[i]
        nodes = roots
    return parents


def _peer_blocks(run: list[int], labels: dict[int, str]) -> dict[int, int]:
    """Repeated categorical lists with different child order, e.g. ports by commodity."""
    marks = [j for j, r in enumerate(run) if labels[r].endswith((":-", "-:"))]
    if len(marks) < _MIN_MARKED_PEER_BLOCKS:
        return {}
    blocks = [run[a:b] for a, b in zip(marks, [*marks[1:], len(run)])]
    result = {}
    for group in blocks:
        parent = group[0]
        children = {_key(labels[r]) for r in group[1:]}
        if len(children) < _MIN_HIERARCHY_CHILDREN or len(children) != len(group) - 1:
            continue
        if any(_TOTAL.match(labels[r]) or _key(labels[r]) == "total" for r in group[1:]):
            continue
        for other in blocks:
            if len(other) != len(group) or _key(labels[parent]) == _key(labels[other[0]]):
                continue
            overlap = children.intersection(_key(labels[r]) for r in other[1:])
            if len(overlap) >= max(3, len(children) * _MIN_SECTION_CHILD_OVERLAP_RATIO):
                result.update(dict.fromkeys(group[1:], parent))
                break
    return result


def section_paths(table: Record) -> dict[int, list[int]]:
    """Map ready bilingual rows to ordered source row indices. Never bridge review gaps."""
    cells = table["cells"]
    width = len(table["column_paths"])
    if width < _MIN_HIERARCHICAL_TABLE_COLUMNS or table.get("hierarchy") or table.get("valueBoxes"):
        return {}
    last = max((j for j in range(width) if j not in table["spacer_columns"]), default=0)
    if last < _MIN_SECTION_LAST_COLUMN_INDEX:
        return {}
    groups = {}
    labels = {}
    values = {}
    runs = []
    run = []
    headings = Counter(
        _key(row[0]) for row in cells
        if len(row) == width and row[0].strip() and not any(row[1:last])
    )
    scope = []
    previous = None
    for review in table["row_quality"]:
        i = review["row"]
        row = cells[i]
        if previous is not None and i != previous + 1 and any(any(row) for row in cells[previous + 1:i]):
            scope = []
            run = []
        previous = i
        if (review["status"] == "partial" and len(row) == width
                and not {0, last}.intersection(review["excluded_columns"])):
            # Preserve a verified section on the remaining cells, but never
            # use a partially released row to infer a subtotal or its children.
            groups[i] = scope.copy()
            run = []
            continue
        if review["status"] != "ready" or review["excluded_columns"] or len(row) != width:
            groups[i] = []
            scope = []
            run = []
            continue
        left, right = row[0].strip(), row[last].strip()
        if not left and not right and scope and any(row[1:last]):
            groups[i] = scope.copy()
            run = []
            continue
        mirrored_code = right.isdigit() and re.fullmatch(r"[A-Za-z]+[- ]" + re.escape(right), left)
        if not re.search("[a-zA-Z]", left) or not (re.search("[ء-ي]", right) or mirrored_code):
            run = []
            if any(row) and not (left.isdigit() and right.isdigit()):
                scope = []
            continue
        if not any(v.strip() for v in row[1:last]):
            run = []
            # A new unmarked title closes its siblings. Repeated subtitles can
            # belong to different sites, e.g. Airport > Passengers > Arrivals.
            if re.fullmatch(r"(?i)mn\.?\s*r\.?\s*o\.?", left):
                scope = []
                groups[i] = []
                continue
            if scope and scope[-1] == i - 1 and len(scope) < _SECTION_SCOPE_ROW_LIMIT:
                scope = [*scope, i]
            elif len(scope) >= _MIN_DASH_SECTION_SCOPE_ROWS and _DASH.match(left) and _DASH.match(cells[scope[1]][0]) and (
                headings[_key(left)] > 1
            ):
                scope = [*scope[:2], i]
            elif scope and (_DASH.match(left) and not _DASH.match(cells[scope[0]][0])
                            or not left.endswith((":", ":-")) and cells[scope[0]][0].rstrip().endswith((":", ":-"))
                            and (len(scope) == 1 or not _DASH.match(cells[scope[1]][0]))):
                scope = [scope[0], i]
            else:
                scope = [i]
            groups[i] = scope[:-1]
            continue
        if _TOTAL.match(left):
            scope = []
            run = []
        if (len(scope) == _PAIRED_SECTION_SCOPE_ROWS and scope[1] == scope[0] + 1 and run
                and _DASH.match(labels[run[-1]]) and not _DASH.match(left)
                and not _DASH.match(cells[scope[1]][0]) and cells[scope[1]][0].endswith(":-")):
            scope = scope[:1]
            run = []
        if not run:
            run = []
            runs.append(run)
        run.append(i)
        groups[i] = scope.copy()
        labels[i] = left
        values[i] = [literal_number(v) for v in row[1:last]]
    if not headings and len(labels) < _MIN_UNHEADED_SECTION_LABELS:
        return {}
    for run in runs:
        parents = _groups(run, labels, values)
        for row, parent in _peer_blocks(run, labels).items():
            parents.setdefault(row, parent)
        # A repeated ratio belongs to the preceding population, not to a sum.
        ratios = [j for j, i in enumerate(run) if _key(labels[i]).startswith("sex ratio")]
        if len(ratios) >= _MIN_RATIO_COLUMNS and ratios == list(range(1, 2 * len(ratios), 2)):
            for j in ratios:
                parents[run[j]] = run[j - 1]
        # A system covering just one territory has no sibling list. Require
        # both name containment and equality across multiple measured columns.
        for a, b in zip(run, run[1:]):
            if (b not in parents and re.fullmatch(re.escape(_key(labels[b])) + r" systems?", _key(labels[a]))
                    and _supports(values[a], [values[b]])):
                parents[b] = a
        for i in run:
            ancestors = []
            p = i
            while p in parents:
                p = parents[p]
                ancestors.append(p)
            if ancestors:
                groups[i].extend(reversed(ancestors))
    return groups


def currency_sections(table: Record) -> dict[int, list[Record]]:
    """Separate a shared currency from the first rate in a consecutive bid/ask pair."""
    cells = table["cells"]
    if len(table["column_paths"]) < _MIN_SECTION_COLUMN_PATHS:
        return {}
    if not any("currency" in search_key(label) for label in table["column_paths"][0]):
        return {}
    ready = {q["row"] for q in table["row_quality"] if q["status"] == "ready" and not q["excluded_columns"]}
    sections = {}
    for i in sorted(ready):
        if i + 1 not in ready or len(cells[i]) != len(cells[i + 1]) or len(cells[i]) < _MIN_SECTION_ROW_COLUMNS:
            continue
        a, b = cells[i:i + 2]
        left = re.fullmatch(r"Buying\s+(.+)", a[0].strip(), re.I | re.S)
        right = re.fullmatch(r"شراء\s+(.+)", a[-1].strip(), re.S)
        if not left or not right or search_key(b[0]) != "selling" or search_key(b[-1]) != "بيع":
            continue
        sections[i + 1] = [
            {"row": i, "column": j, "value": m[1], "source_value": a[j]}
            for j, m in ((0, left), (len(a) - 1, right))
        ]
    return sections if len(sections) >= _MIN_CURRENCY_SECTIONS else {}


def wrapped_sections(table: Record, paths: dict[int, list[int]]) -> tuple[dict, dict]:
    """Split a bilingual heading and its first bullet printed in one edge cell.

    A title can sit beside the first value or immediately above a pair of
    blank labels. Only consecutive bullet rows inherit the title.
    """
    rows = table["cells"]
    width = len(table["column_paths"])
    if width < _MIN_HIERARCHICAL_TABLE_COLUMNS:
        return {}, {}
    ready = {q["row"] for q in table["row_quality"] if q["status"] == "ready" and not q["excluded_columns"]}
    sections, subjects = {}, {}
    detached = {}
    for i in sorted(ready):
        row = rows[i]
        if len(row) != width:
            continue
        split = [row[j].splitlines() for j in (0, -1)]
        if not all(len(parts) == _WRAPPED_SECTION_PARTS and parts[0].strip().endswith((":-", "-:", ":"))
                   and _DASH.match(parts[1].strip()) for parts in split):
            continue
        r = i if any(row[1:-1]) else i + 1
        if r not in ready or len(rows[r]) != width or (r != i and (rows[r][0] or rows[r][-1])):
            continue
        if not any(literal_number(x) is not None for x in rows[r][1:-1]):
            continue
        anc = paths.get(i, [])
        outer = anc[:1] if anc and anc[0] < i - 1 else []
        if r != i:
            detached[i] = outer
        headings = [
            {"row": a, "column": j, "value": rows[a][j]} for a in outer for j in (0, width - 1)
        ] + [
            {"row": i, "column": j, "source_line": 0, "value": parts[0].strip()}
            for j, parts in zip((0, width - 1), split)
        ]
        subjects[r] = {j: (i, parts[1].strip()) for j, parts in zip((0, width - 1), split)}
        sections[r] = headings
        j = r + 1
        while (j in ready and len(rows[j]) == width and all(_DASH.match(rows[j][c].strip()) for c in (0, -1))
               and any(literal_number(x) is not None for x in rows[j][1:-1])):
            sections[j] = headings
            j += 1
    # The compound text was originally classified as a standalone heading.
    # Remove it from later siblings once the bullet list has ended.
    if detached:
        for i, chain in paths.items():
            for j, header in enumerate(chain):
                if header in detached:
                    paths[i] = detached[header] + chain[j + 1:]
                    break
    return sections, subjects


def complete_year_spans(table: Record, inherited: dict[tuple[int, int], int]) -> None:
    """Repair a short final merged stub only for an established mirrored year cycle."""
    rows = table["cells"]
    ready = [q["row"] for q in table["row_quality"] if q["status"] == "ready" and not q["excluded_columns"]]
    if not ready or ready != list(range(ready[0], ready[-1] + 1)):
        return
    period = [search_key(rows[i][1]) for i in ready]
    if period[0] not in period[1:]:
        return
    length = period.index(period[0], 1)
    if length < _MIN_REPEAT_PERIOD or len(set(period[:length])) != length or len(ready) < _MIN_SECTION_REPETITIONS * length or len(ready) % length:
        return
    if period != period[:length] * (len(ready) // length):
        return
    for j, i in enumerate(ready[:-1]):
        for c in (0, len(rows[i]) - 1):
            if j % length == 0:
                if not rows[i][c].strip():
                    return
            elif rows[i][c].strip() or inherited.get((i, c)) != i - j % length:
                return
    last = ready[-1]
    edges = (0, len(rows[last]) - 1)
    if all(not rows[last][c].strip() and (last, c) not in inherited for c in edges):
        for c in edges:
            inherited[last, c] = ready[-length]
