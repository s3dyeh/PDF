"""Conservative recovery of recurring bilingual period tables.

Use the printed numeric bands as independent witnesses. Reconstruct section
bands only when all measurements match left-to-right and top-to-bottom.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median
from typing import Any

import pymupdf

from .pdf import Block, Page, Table
from .statistical_checks import literal_number

# Extraction tolerances and evidence requirements.
_MIN_PERIOD_PATH_WITH_ANNOTATION_DEPTH = 3
_MIN_PERIOD_PATH_PARTS = 2
_MIN_PERIODIC_CHANGE_COLUMNS = 2
_MIN_SELECTED_PERIODIC_ROWS = 2
_INTERIOR_GAP_NEIGHBOR_COUNT = 3
_MIN_LETTERED_PERIODIC_SECTIONS = 2
_MIN_PERIODIC_SECTION_MARKERS = 2
_MIN_PERIODIC_SECTION_RUN = 2
_MIN_MATCHED_PERIODIC_VALUES = 4
_MIN_HEADER_OFFSET_GAP = 4
_HEADER_OFFSET_NEIGHBORHOOD = 5

_MAX_PERIODIC_LABEL_LENGTH = 150
_MIN_PERIODIC_ROWS = 5
_MAX_PERIODIC_ROWS = 180
_MIN_PERIODIC_ROW_COLUMNS = 5
_MAX_PERIODIC_ROW_COLUMNS = 24
_MAX_PERIODIC_PAGE_LINES = 600
_MAX_PERIODIC_LINE_WORDS = 500
_MIN_PERIODIC_AXIS_GAP_POINTS = 8
_MIN_LONG_PERIODIC_ROW_VALUES = 8
_MIN_HEADER_OFFSET_DIFFERENCE = 8
_LINE_BASELINE_TOLERANCE_POINTS = 2.6
_WORD_OVERLAP_TOLERANCE_POINTS = 0.2
_MAX_HEADER_WORD_DISTANCE_POINTS = 18
_HEADER_WORD_PITCH_TOLERANCE = 0.48
_HEADER_GROUP_PITCH_TOLERANCE = 0.77
_NEIGHBOR_LINE_PITCH_TOLERANCE = 0.42
_PREVIOUS_ROW_PITCH_MARGIN = 0.63
_FIRST_ROW_HEADER_SEARCH_PITCH = 2.6
_MIN_HEADER_BODY_PITCH_SEPARATION = 0.57
_ROW_CONTEXT_PITCH_TOLERANCE = 0.65
_STYLE_ROW_PITCH_TOLERANCE = 0.64
_BODY_BOTTOM_PITCH_MARGIN = 0.6


Record = dict[str, Any]
_NUMBER = re.compile(r"[-−+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
_PERIOD = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Qr?\.?\s*[1-4])\b", re.I)
_YEAR = re.compile(r"(?:19|20)\d{2}")
_LATIN = re.compile("[A-Za-z]")
_AR = re.compile("[ء-ي]")


@dataclass
class Band:
    y: float
    words: list[tuple]


def _bands(native: pymupdf.Page, table: Table) -> list[Band]:
    box = pymupdf.Rect(table.bbox)
    words = sorted(native.get_text("words", clip=box), key=lambda w: (w[1] + w[3]) / 2)
    result = []
    for w in words:
        y = (w[1] + w[3]) / 2
        if not result or y - result[-1].y > _LINE_BASELINE_TOLERANCE_POINTS:
            result.append(Band(y, []))
        result[-1].words.append(w)
    for line in result:
        line.words.sort(key=lambda w: w[0])
    return result


def _tokens(row: list[str]) -> list[str]:
    return [s for v in row[1:-1] for s in v.split() if _NUMBER.fullmatch(s) or s in {"-", "ــ", "–"}]


def _matches(rows: list[list[str]], lines: list[Band], width: int) -> list[tuple[int, int, float, float]]:
    result = []
    for i, row in enumerate(rows):
        numbers = _tokens(row)
        if len(numbers) != width or not (
            _LATIN.search(row[0]) or re.search(r"\d\s*[-–]\s*\d", row[0]) or (not row[0] and _AR.search(row[-1]))
        ):
            continue
        if not any(literal_number(s) is not None and not _YEAR.fullmatch(s) for s in numbers):
            continue
        for j, line in enumerate(lines):
            if result and j <= result[-1][1]:
                continue
            ws = line.words
            options = [col for col in range(len(ws) - width + 1) if [w[4] for w in ws[col : col + width]] == numbers]
            if len(options) != 1:
                continue
            col = options[0]
            # Reject an adjacent run spanning multiple unrelated measures.
            if not all(a[2] <= b[0] + _WORD_OVERLAP_TOLERANCE_POINTS for a, b in pairwise(ws[col : col + width])):
                return []
            result.append((i, j, ws[col][0], ws[col + width - 1][2]))
            break
        else:
            return []
    return result


def _paths(t: Table, lines: list[Band], first: int, start: int, end: int) -> list[list[str]]:
    from .pre_ingestion import _headers

    paths = _headers(t, start, end)
    raw = " ".join(w[4] for line in lines[:first] for w in line.words)
    for j, path in enumerate(paths[1:-1], 1):
        if not path:
            continue
        # Restore the direction of the English percent sign only when native
        # text puts the word and sign on the same baseline in this order.
        if re.search(r"\bChange %", raw) and path[0].endswith("% Change"):
            path[0] = path[0][:-8] + "Change %"
        # Reattach a letter cut off by a divider only if the complete pair
        # appears above the first number in the original.
        if j + 1 < len(paths) and paths[j + 1]:
            for i, label in enumerate(path):
                if i >= len(paths[j + 1]):
                    continue
                nxt = paths[j + 1][i]
                stem = re.search(r"\b[A-Za-z]{3,}$", label)
                tail = re.search(r"\b([a-z]) ([A-Z][a-z]{2,})\b", nxt)
                if stem and tail and f"{stem[0]}{tail[1]} {tail[2]}" in raw and stem[0] not in raw.split():
                    path[i] += tail[1]
                    paths[j + 1][i] = nxt[: tail.start()] + nxt[tail.start(2) :]
        # A period and a change label can share a physical cell, while
        # units may form a separate row. Only split at a printed newline.
        for k, v in enumerate(path):
            pieces = v.splitlines()
            split = next((m + 1 for m, z in enumerate(pieces) if re.search(r"\bChanges?\b", z, re.I)), 0)
            if 0 < split < len(pieces) and _PERIOD.search(" ".join(pieces[split:])):
                path[k : k + 1] = ["\n".join(pieces[:split]), "\n".join(pieces[split:])]
                break
        if len(path) >= _MIN_PERIOD_PATH_WITH_ANNOTATION_DEPTH and re.fullmatch(r"\(\d\d[/\\]\d\d\)", path[-1]) and _PERIOD.search(path[-2]):
            path[-2:] = [path[-2] + "\n" + path[-1]]
        if len(path) != 1:
            continue
        parts = path[0].splitlines()
        if len(parts) < _MIN_PERIOD_PATH_PARTS:
            continue
        split = next((i + 1 for i, v in enumerate(parts) if re.search(r"\bChanges?\b", v, re.I)), 0)
        if not split:
            split = (
                1
                if _YEAR.search(parts[0]) and _PERIOD.search(parts[-1])
                else len(parts) - 1
                if _YEAR.search(parts[-1])
                else 0
            )
        if 0 < split < len(parts):
            paths[j] = ["\n".join(parts[:split]), "\n".join(parts[split:])]
    return paths


def split_change_period(paths: list[list[str]]) -> list[list[str]]:
    """Separate a printed change measure and period without editing any words."""
    result = paths
    for col, path in enumerate(paths):
        if len(path) != 1 or not _AR.search(path[0]):
            continue
        lines = path[0].splitlines()
        for i, line in enumerate(lines[1:-1], 2):
            tail = "\n".join(lines[i:])
            if re.fullmatch(r"Changes?\s*%?", line, re.I) and _PERIOD.search(tail) and re.search(r"\d+/\d+", tail):
                if result is paths:
                    result = paths.copy()
                measure = "\n".join(lines[:i])
                if lines[i:].count("%") == 1 and "%" not in measure:
                    # A standalone percent mark qualifies the change, not the dates.
                    measure += " %"
                    tail = "\n".join(v for v in lines[i:] if v != "%")
                result[col] = [measure, tail]
                break
    return result


def _heading(line: Band, left: float, right: float) -> list[str] | None:
    a = " ".join(w[4] for w in line.words if (w[0] + w[2]) / 2 < left)
    b = " ".join(w[4] for w in reversed(line.words) if (w[0] + w[2]) / 2 > right)
    a = re.sub(r"\s+No\.$", "", a)
    if not _LATIN.search(a) or not _AR.search(b) or len(a) > _MAX_PERIODIC_LABEL_LENGTH:
        return None
    if re.search(r"^(?:No\.?$|Rate\.?|Item|Total End|Point|Mn\.?|Ton|GW|Source|\(\d\)|Base Year|Unit\b)", a, re.I):
        return None
    if any(_NUMBER.fullmatch(w[4]) and w[4] != "000" for w in line.words if left < (w[0] + w[2]) / 2 < right):
        return None
    return [a, b]


def _recover(native: pymupdf.Page, t: Table, metadata: dict[str, Record]) -> list[Table]:
    from .pre_ingestion import _header_range

    rows = t.cells
    if not t.bbox or t.value_boxes or t.requires_review or t.number_notes or not _MIN_PERIODIC_ROWS <= len(rows) <= _MAX_PERIODIC_ROWS:
        return []
    width = len(rows[0])
    if not _MIN_PERIODIC_ROW_COLUMNS <= width <= _MAX_PERIODIC_ROW_COLUMNS or any(len(r) != width for r in rows):
        return []
    top = " ".join(v for row in rows[: max(2, t.header_row_count)] for v in row)
    if not _AR.search(top) or not _YEAR.search(top) or not (_PERIOD.search(top) or "الربع" in top):
        return []
    full = {r for r, c, h, w in t.cell_spans if c == 0 and w == width and h == 1}
    start, end = _header_range(t, full)
    if not 0 <= start < end <= len(rows):
        return []
    lines = _bands(native, t)
    if len(lines) > _MAX_PERIODIC_PAGE_LINES or any(len(line.words) > _MAX_PERIODIC_LINE_WORDS for line in lines):
        return []
    hit = _matches(rows, lines, width - 2)
    if len(hit) < _MIN_MATCHED_PERIODIC_VALUES:
        return []
    # Require coverage of every numeric body row and distinguish repeated
    # header bands from ordinary measurements before splitting a panel.
    matched = {i for i, _, _, _ in hit}
    cuts = [i for i in range(end, len(rows)) if rows[i] == rows[start] and rows[i : i + end - start] == rows[start:end]]
    headers = {i + j for i in cuts for j in range(end - start)}
    if any(
        i not in matched | headers and any(literal_number(v) is not None for v in row[1:-1])
        for i, row in enumerate(rows)
        if i >= end
    ):
        return []
    if any(i in matched for i in headers):
        return []
    if any(
        h > 1 and r in matched and 0 < c < width - 1 and literal_number(rows[r][c]) is not None
        for r, c, h, _ in t.cell_spans
    ):
        return []
    # Never discard a partial row or a second packed run outside the proven bands.
    if any(_tokens(row) and i not in matched | headers for i, row in enumerate(rows) if i >= end):
        return []
    if any(
        re.search(r"\d[.,]\d", value)
        for i, row in enumerate(rows)
        if i >= end and i not in matched | headers
        for value in row[1:-1]
    ):
        return []
    left = min(a for _, _, a, _ in hit) - 2
    right = max(b for _, _, _, b in hit) + 2
    if left <= t.bbox[0] + 10 or right >= t.bbox[2] - 10:
        return []
    paths = _paths(t, lines, hit[0][1], start, end)
    if len(paths) != width or not all(paths[1:-1]):
        return []
    # Read qualifiers omitted from a split header only when their centres
    # agree with the physical measurement stops.
    first = hit[0][1]
    anchor = _tokens(rows[hit[0][0]])
    source = lines[first].words
    offset = next(j for j in range(len(source)) if [w[4] for w in source[j : j + len(anchor)]] == anchor)
    xs = [(w[0] + w[2]) / 2 for w in source[offset : offset + len(anchor)]]
    if any(b - a < _MIN_PERIODIC_AXIS_GAP_POINTS for a, b in pairwise(xs)):
        return []
    for i, j, _, _ in hit:
        tokens = _tokens(rows[i])
        line = lines[j].words
        start_at = next(k for k in range(len(line)) if [w[4] for w in line[k : k + len(tokens)]] == tokens)
        for c, w in enumerate(line[start_at : start_at + len(tokens)]):
            x = (w[0] + w[2]) / 2
            if any(abs(x - x0) <= abs(x - xs[c]) for z, x0 in enumerate(xs) if z != c):
                return []
    hdr = [w for line in lines[:first] for w in line.words]
    for j, x in enumerate(xs, 1):
        near = [w[4] for w in hdr if abs((w[0] + w[2]) / 2 - x) < min(_MAX_HEADER_WORD_DISTANCE_POINTS, min(b - a for a, b in pairwise(xs)) * _HEADER_WORD_PITCH_TOLERANCE)]
        text = " ".join(paths[j])
        period = [v for v in near if _PERIOD.fullmatch(v)]
        if _YEAR.search(text) and not _PERIOD.search(text) and len(period) == 1:
            paths[j] = [*paths[j], period[0]]
        if "نسبة التغير" in text and len(paths[j]) == 1 and not _PERIOD.search(text):
            change = [v for v in near if _PERIOD.fullmatch(v) or re.fullmatch(r"\(\d\d/\d\d\)", v)]
            if len(change) >= _MIN_PERIODIC_CHANGE_COLUMNS:
                paths[j] = [*paths[j], " ".join(change)]
        if "الربع" in text and "نسبة التغير" in text and "Change" in [w[4] for w in hdr]:
            qualifiers = [v for v in near if re.fullmatch(r"Cor\.|Prev\.|Q[1-4]?|Q[1-4]/Q[1-4]|\d\d/\d\d", v)]
            if qualifiers and qualifiers[0] in {"Cor.", "Prev."}:
                paths[j] = [paths[j][0] + " / Change", paths[j][-1] + " / " + " ".join(qualifiers)]
    for j in range(1, width - 2):
        pair = " ".join(paths[j])
        if "الجملة" in pair and "Total" not in pair and paths[j][0] == paths[j + 1][0]:
            midpoint = (xs[j - 1] + xs[j]) / 2
            words = [w[4] for w in hdr if abs((w[0] + w[2]) / 2 - midpoint) < (_HEADER_GROUP_PITCH_TOLERANCE * (xs[j] - xs[j - 1]))]
            for left_word, right_word in pairwise(words):
                if left_word == "Total" and right_word.startswith("(End"):
                    for k in (j, j + 1):
                        paths[k][0] += " / " + left_word + " " + right_word
                    break
    styles = [
        s
        for block in native.get_text("dict", clip=pymupdf.Rect(t.bbox), flags=0)["blocks"]
        for linepart in block.get("lines", [])
        for s in linepart["spans"]
        if s["origin"][0] < left and s["flags"] & 16 and _LATIN.search(s["text"])
    ]
    scopes = []
    for lo, hi in pairwise([end, *cuts, len(rows)]):
        selected = [x for x in hit if lo <= x[0] < hi]
        if len(selected) < _MIN_SELECTED_PERIODIC_ROWS:
            return []
        scopes.append(selected)
    results = []
    for part, selected in enumerate(scopes):
        first = selected[0][1]
        last = selected[-1][1]
        gap = median([lines[b[1]].y - lines[a[1]].y for a, b in pairwise(selected)])
        # Retain the original table unless every measurement has one source token.
        body = []
        prior = None
        offsets = {}
        strong = []
        for i, j, _, _ in selected:
            row = rows[i].copy()
            nums = _tokens(row)
            if row[1:-1] != nums:
                # Only detach a misplaced side label or a single packed run.
                nonnumeric = " ".join(v for v in " ".join(row[1:-1]).split() if v not in nums)
                if nonnumeric and not re.fullmatch(r"[ء-ي\s()\d+ـ]+", nonnumeric):
                    return []
                if not row[-1]:
                    row[-1] = nonnumeric
                row[1:-1] = nums
            if not row[0] and row[-1]:
                # A multiline stub can sit on either side of the numeric baseline.
                nearby = [
                    linepart for linepart in lines[max(0, j - 1) : j + 2] if abs(linepart.y - lines[j].y) < _NEIGHBOR_LINE_PITCH_TOLERANCE * gap
                ]
                printed = [" ".join(w[4] for w in linepart.words if w[2] < left) for linepart in nearby]
                if len(nearby) == _INTERIOR_GAP_NEIGHBOR_COUNT and printed[0] and printed[2] and not printed[1]:
                    row[0] = " ".join(z for z in printed if z)
            if not row[0] or not row[-1]:
                return []
            if t.original_text:
                for c in (0, -1):
                    if " · " in row[c]:
                        prefix, leaf = row[c].rsplit(" · ", 1)
                        if leaf in t.original_text and prefix in t.original_text:
                            row[c] = leaf
            low = lines[prior].y + _PREVIOUS_ROW_PITCH_MARGIN * gap if prior is not None else lines[first].y - _FIRST_ROW_HEADER_SEARCH_PITCH * gap
            # Wrapped bilingual headings can have centered Arabic text
            # between two Latin baselines, with units in the numeric lane.
            group = []
            for line in lines[(prior + 1 if prior is not None else max(0, first - 10)) : j]:
                if not low < line.y < lines[j].y - _MIN_HEADER_BODY_PITCH_SEPARATION * gap:
                    continue
                group.append(line)
            bands = [(line, _heading(line, left, right)) for line in group]
            if group and not any(pair for _, pair in bands):
                bands = [(group[0], _heading(Band(group[0].y, [w for line in group for w in line.words]), left, right))]
            if len(bands) > 1 and all(pair for _, pair in bands):
                if any(
                    pair[0].startswith("(") and not re.match(r"^\([A-Z]\) ", pair[0]) for _, pair in bands[1:]
                ) or bands[0][1][0].endswith(" by"):
                    bands = [(bands[0][0], [" ".join(pair[side] for _, pair in bands) for side in (0, 1)])]
            for line, pair in bands:
                if not pair or pair[0] in row[0] or (prior is not None and pair[0] in body[-1][0]):
                    continue
                if any(pair[0] in old[0] for old in body[-1:]) or not pair[0].strip():
                    continue
                label = (
                    re.sub(r"\s+[⁽⁾⁰¹²³⁴⁵⁶⁷⁸⁹0-9]+(?:\s+[⁽⁾⁰¹²³⁴⁵⁶⁷⁸⁹0-9]+)*$", "", pair[0])
                    if "⁽" in pair[0]
                    else pair[0]
                )
                if (
                    body
                    and not any(body[-1][1:-1])
                    and re.search(r"\bby\b", body[-1][0])
                    and re.search(r"\bby\b", pair[0])
                ):
                    body[-1][0] += " " + label
                    body[-1][-1] += " " + pair[1]
                else:
                    body.append([label, *([""] * (width - 2)), pair[1]])
            idx = len(body) + 1
            flank = [w[0] for w in lines[j].words if w[2] < left]
            if not flank:
                flank = [
                    w[0]
                    for line in lines[max(0, j - 1) : j + 2]
                    if abs(line.y - lines[j].y) < _ROW_CONTEXT_PITCH_TOLERANCE * gap
                    for w in line.words
                    if w[2] < left
                ]
            if flank:
                first_word = row[0].split()[0] if row[0].split() else ""
                initial = [
                    w[0]
                    for line in lines[max(0, j - 1) : j + 1]
                    if abs(line.y - lines[j].y) < _ROW_CONTEXT_PITCH_TOLERANCE * gap
                    for w in line.words
                    if w[2] < left and w[4] == first_word
                ]
                offsets[str(idx)] = round(min(flank if re.search(r"(?m)^[A-Z]-", row[0]) else initial or flank), 2)
            if any(abs((v["bbox"][1] + v["bbox"][3]) / 2 - lines[j].y) < _STYLE_ROW_PITCH_TOLERANCE * gap for v in styles):
                strong.append(idx)
            body.append(row)
            prior = j
        top_y = lines[first].y - gap * 2
        bottom_y = lines[last].y + gap * _BODY_BOTTOM_PITCH_MARGIN
        bounds = t.bbox if len(scopes) == 1 else (t.bbox[0], max(t.bbox[1], top_y), t.bbox[2], min(t.bbox[3], bottom_y))
        locator = t.locator if not part else f"{t.locator}:part:{part + 1}"
        caption = None
        if part and len(body) > 1 and not any(body[0][1:-1]) and all(any(r[1:-1]) for r in body[1:]):
            # A single band spanning an entire repeated panel labels that
            # panel. Preserve it as its caption, outside the row hierarchy.
            item = body.pop(0)
            caption = " / ".join(v for v in item if v)
            offsets = {str(int(k) - 1): v for k, v in offsets.items() if int(k) > 1}
            strong = [j - 1 for j in strong if j > 1]
        metadata[locator] = dict(indent=offsets, bold=strong, caption=caption)
        head = [" / ".join(p) for p in paths]
        cells = [head, *body]
        results.append(
            replace(
                t,
                locator=locator,
                bbox=bounds,
                cells=cells,
                cell_spans=[],
                cell_styles={},
                filename=t.filename if not part else f"{t.filename}-part-{part + 1}.csv",
                header_row_count=1,
                column_header_paths=paths,
                original_text=t.original_text or t.text,
                text="\n".join(" | ".join(r) for r in cells),
            )
        )
    return results


def recover_periodic(native: pymupdf.Page, page: Page, cited: frozenset[str] = frozenset()) -> Page:
    if native.rotation or page.status != "extracted" or page.processing.get("route") != "table":
        return page
    if page.processing.get("periodic_layout"):
        return page
    blocks = []
    changed = {}
    for block in page.blocks:
        if isinstance(block, Table) and block.locator not in cited:
            info = {}
            try:
                panels = _recover(native, block, info)
            except (ValueError, RuntimeError, OverflowError):
                panels = []
            if panels:
                # Keep the original title, units and notes available to the text
                # and retrieval layers when replacing a matrix.
                for j, row in enumerate(block.cells):
                    if j >= block.header_row_count:
                        break
                    vals = [v for v in row if v.strip()]
                    if len(vals) == 1 and len(vals[0]) > _MIN_LONG_PERIODIC_ROW_VALUES:
                        blocks.append(
                            Block(block.page_number, f"{block.locator}:heading:{j}", None, vals[0], role="caption")
                        )
                for panel in panels:
                    title = info[panel.locator].get("caption")
                    if title:
                        blocks.append(Block(block.page_number, panel.locator + ":title", None, title, role="caption"))
                    blocks.append(panel)
                tail = [v for v in block.cells[-1] if v.strip()]
                if len(tail) == 1 and len(tail[0]) > _MIN_LONG_PERIODIC_ROW_VALUES:
                    blocks.append(Block(block.page_number, block.locator + ":note", None, tail[0], role="footnote"))
                changed.update(info)
                continue
        blocks.append(block)
    if not changed:
        return page
    return replace(
        page,
        blocks=blocks,
        processing={**page.processing, "periodic_layout": changed},
        text="\n\n".join(b.text for b in blocks if b.text),
    )


def refine_periods(info: Record, nested: dict[int, list[int]], scoped: Record) -> None:
    if not isinstance(info.get("periodic_layout"), dict):
        return
    cells = info["cells"]
    ready = {q["row"] for q in info["row_quality"] if q["status"] == "ready" and not q["excluded_columns"]}
    # Preserve direct source row pointers even when a measurement row also
    # functions as a section. Lettered peers close one another.
    groups = []
    names = [r[0].strip() for r in cells]
    heads = {i for i, r in enumerate(cells) if i > 0 and not any(r[1:-1]) and r[0]}
    freq = Counter(names[i] for i in heads)
    numbered = []

    def edge(text: str) -> bool:
        return bool(re.match(r"^\s*[-–•]", text))

    def code(text: str) -> str:
        m = re.match(r"^(\d+(?:\.\d+)*)(?:[.)\-(:]|\s*[-:])?\s*[A-Za-z]", text)
        return m[1] if m else ""

    closed = False
    for i, row in enumerate(cells[1:], 1):
        label = names[i]
        if i not in ready:
            groups = []
            numbered = []
            continue
        if i in heads:
            closed = False
            numbered = []
            # Repeated unit-bearing bands and peer labels below an enumerated site.
            if groups and (
                (freq[label] > 1 and names[groups[0]] != label)
                or (
                    (re.match(r"^\d+\.", label) or label.lower().startswith("total ("))
                    and re.match(r"^\d+\s*-", names[groups[0]])
                )
            ):
                groups = [groups[0], i]
            else:
                groups = [i]
            continue
        following = names[i + 1] if i + 1 < len(cells) and i + 1 not in heads else ""
        c = code(label)
        lettered = bool(re.match(r"^[a-zA-Z][.)-]\s*", label))
        if c and groups and not code(names[groups[-1]]) and names[i - 1].lower().strip("- ") == "total":
            groups = []
            closed = True
        if closed:
            nested[i] = []
            scoped.pop(i, None)
        if c:
            numbered = [p for p in numbered if code(names[p]) and c.startswith(code(names[p]) + ".")]
        elif lettered:
            numbered = [p for p in numbered if code(names[p])]
        elif label.lower().startswith(("total ", "- total ", "-total ")):
            numbered = []
        elif re.match(r"^\([A-Z]\)\s*", label):
            numbered = []
        elif (
            not edge(label)
            and numbered
            and edge(names[i - 1])
            and not code(names[numbered[-1]])
            and not names[numbered[-1]].endswith((":-", ":"))
        ):
            numbered = []
        chain = groups + numbered
        if chain:
            nested[i] = chain
            scoped.pop(i, None)
        explicit_peer = (
            re.match(r"^\([A-Z]\)\s*", label) and sum(bool(re.match(r"^\([A-Z]\)\s*", n)) for n in names) >= _MIN_LETTERED_PERIODIC_SECTIONS
        )
        if following and (
            explicit_peer
            or (lettered or c)
            and edge(following)
            and not re.match(r"^-\s*total\b", following, re.I)
            or c
            and code(following).startswith(c + ".")
        ):
            numbered.append(i)

    # Use measured indentation only for sustained runs, bounded by the next
    # return to the parent margin. Numbered peers override a hanging indent.
    offsets = {int(k): v for k, v in info["periodic_layout"]["indent"].items()}
    bold = set(info["periodic_layout"]["bold"])
    # Numeric series can restart the numbering of an alphabetic subtree.
    # Require successive printed letter markers inside the same numbered run.
    anchors = [i for i in sorted(bold & ready) if re.match(r"^\d+\s*[-–]", names[i])]
    for a, b in pairwise(anchors):
        markers = [i for i in range(a + 1, b) if i in bold and re.search(r"(?m)^[A-Z]\s*[-–]", names[i])]
        if len(markers) < _MIN_PERIODIC_SECTION_MARKERS or markers[0] != a + 1 or not all(i in ready for i in range(a, b)):
            continue
        codes = [ord(re.search(r"(?m)^([A-Z])\s*[-–]", names[i])[1]) for i in markers]
        if any(y != x + 1 for x, y in pairwise(codes)):
            continue
        for j in range(a + 1, b):
            nested[j] = [a]
            scoped.pop(j, None)
    for h in sorted(ready):
        if h not in offsets or h + 1 not in offsets:
            continue
        if h not in bold and not edge(names[h]) and not (h > 1 and h - 1 in bold):
            continue
        if edge(names[h]) and edge(names[h + 1]) and h not in bold:
            continue
        run = []
        for j in range(h + 1, len(cells)):
            if j not in ready or j not in offsets or code(names[j]):
                break
            if offsets[j] - offsets[h] < _MIN_HEADER_OFFSET_GAP:
                if not (
                    run
                    and offsets[run[0]] - offsets[h] > _MIN_HEADER_OFFSET_DIFFERENCE
                    and not edge(names[j])
                    and edge(names[h])
                    and any(edge(names[k]) for k in range(j + 1, min(len(names), j + 4)))
                ):
                    break
            run.append(j)
        if len(run) < _MIN_PERIODIC_SECTION_RUN:
            continue
        if any(0 < abs(offsets[j] - offsets[h]) < _HEADER_OFFSET_NEIGHBORHOOD for j in run):
            continue
        for j in run:
            outer = nested.get(h, [])
            current = nested.get(j, [])
            if current == outer or not current:
                nested[j] = [*outer, h]
                scoped.pop(j, None)
