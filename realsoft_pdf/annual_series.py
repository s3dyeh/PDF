"""Recover right-aligned annual series without relying on ruling lines.

Only consider damaged native text or an already rejected one-column table.
Validate every rescued glyph by its outline, never by the subset's numeric ID.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf
from fontTools.ttLib import TTFont, TTLibError

from .cell_assignment import assign_cells
from .pdf import Block, Page, Table
from .statistical_checks import literal_number
from .tables import _PositionedWord

Prepared = tuple[list[tuple[Table, dict[str, Any]]], list[Block]]
_YEAR = re.compile(r"(?:19|20)\d\d(?:-(?:19|20)\d\d)?")
_NUM = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
_GAP = {"na", "n/a", "-", "–", "—", "(*)", ".."}
_METHOD = "aligned_year_series"


def _outline(font: TTFont, name: str, depth: int = 0) -> tuple | None:
    glyf = font["glyf"]
    g = glyf[name]
    if g.numberOfContours == 0:
        return ("blank", font["hmtx"][name][0], font["head"].unitsPerEm)
    if g.isComposite():
        if depth >= 3 or len(g.components) > 4:
            return None
        pieces = [(_outline(font, c.glyphName, depth + 1), c.getComponentInfo()[1]) for c in g.components]
        return tuple(pieces) if all(s for s, _ in pieces) else None
    return (font["head"].unitsPerEm, tuple(g.coordinates), tuple(g.endPtsOfContours), bytes(g.flags))


@lru_cache(maxsize=1)
def _installed() -> dict[str, Path]:
    # Resolve names through the local font registry, never through PDF-supplied paths.
    paths = [Path("/usr/share/fonts"), Path("/Library/Fonts")]
    if "WINDIR" in os.environ:
        paths.append(Path(os.environ["WINDIR"]) / "Fonts")
    index = {}
    for root in paths:
        for path in root.rglob("*.ttf"):
            index[path.stem.lower()] = path
    return index


@lru_cache(maxsize=24)
def _alphabet(face: str) -> dict[tuple, str]:
    family, _, style = face.lower().partition("-")
    suffix = {"bold": "b", "italic": "i", "bolditalic": "z"}.get(style, "")
    fonts = _installed()
    for key in (face.lower(), family + suffix, family + style):
        if key not in fonts:
            continue
        with TTFont(fonts[key]) as font:
            if font["name"].getDebugName(6) != face or "glyf" not in font:
                continue
            result = {}
            for cp, name in (font.getBestCmap() or {}).items():
                if 32 <= cp <= 255 or 0x2010 <= cp <= 0x2030:
                    shape = _outline(font, name)
                    if shape:
                        result.setdefault(shape, chr(cp))
            return result
    return {}


def _decode(native: pymupdf.Page, missing: dict[str, set[int]]) -> dict[tuple[str, int], str]:
    matches = defaultdict(set)
    for xref, ext, _, name, *_ in native.get_fonts():
        face = name.split("+")[-1]
        if face not in missing or ext != "ttf" or not (alphabet := _alphabet(face)):
            continue
        data = native.parent.extract_font(xref)[-1]
        if not data or len(data) > 8_000_000:
            continue
        with TTFont(BytesIO(data)) as font:
            if "glyf" not in font:
                continue
            glyphs = font.getGlyphOrder()
            for gid in missing[face]:
                if 0 < gid < len(glyphs) and (shape := _outline(font, glyphs[gid])):
                    matches[face, gid].add(alphabet.get(shape))
    return {k: next(iter(v)) for k, v in matches.items() if len(v) == 1 and None not in v}


@dataclass(frozen=True)
class Token:
    x: float
    y: float
    right: float
    em: float
    text: str
    bold: bool
    box: tuple


def _join(group: list[Token]) -> Token:
    a = group[0]
    text = ""
    end = a.x
    for t in group:
        if t.x < end - 0.18 * t.em and t.text.isdigit() and text[-1:].isdigit():
            # Overprinted numerals cannot safely be concatenated into a new value.
            text += "�"
        if t.x - end > 0.13 * t.em:
            text += " "
        text += t.text
        end = t.right
    return replace(a, right=end, text=text, box=(a.x, min(t.box[1] for t in group), end, max(t.box[3] for t in group)))


def _lines(native: pymupdf.Page) -> list[list[Token]]:
    spans = [s for s in native.get_texttrace() if s["type"] == 0 and s["dir"][0] > 0.999 and s["opacity"] > 0.5]
    if sum(len(s["chars"]) for s in spans) > 40000:
        return []
    missing = defaultdict(set)
    for s in spans:
        for cp, gid, *_ in s["chars"]:
            if cp == 65533:
                missing[s["font"]].add(gid)
    mapping = _decode(native, missing) if missing else {}
    glyphs = []
    for s in spans:
        for cp, gid, (x, y), box in s["chars"]:
            ch = mapping.get((s["font"], gid), "�") if cp == 65533 else chr(cp)
            if ch.isspace() or box[2] <= x or s["size"] <= 0:
                continue
            glyphs.append(
                Token(
                    x,
                    y,
                    box[2],
                    s["size"],
                    ch.replace("‐", "-").replace("−", "-"),
                    "Bold" in s["font"] or bool(s["flags"] & 16),
                    box,
                )
            )
    lines = []
    for g in sorted(glyphs, key=lambda a: a.y):
        if not lines or g.y - lines[-1][0].y > 0.24 * g.em:
            lines.append([])
        lines[-1].append(g)
    result = []
    for line in lines:
        groups = []
        for g in sorted(line, key=lambda a: a.x):
            if not groups or g.x - groups[-1][-1].right > 0.32 * g.em:
                groups.append([])
            groups[-1].append(g)
        result.append([_join(group) for group in groups])
    return result


def _axis(line: list[Token]) -> list[Token]:
    periods = []
    for j, t in enumerate(line):
        text = t.text.removeprefix("Census ").replace(" ", "")
        if not _YEAR.fullmatch(text):
            continue
        if t.text.startswith("Census "):
            text = t.text
        if j and line[j - 1].text.lower() == "census" and t.x - line[j - 1].right < t.em:
            text = line[j - 1].text + " " + text
        if periods and int(text.split()[-1][:4]) <= int(periods[-1].text.split()[-1][:4]):
            periods.clear()
        periods.append(replace(t, text=text))
    if len(periods) < 3 or len(periods) > 80:
        return []
    gaps = [b.right - a.right for a, b in pairwise(periods)]
    if min(gaps) < 2 * periods[0].em or max(gaps) > 2 * min(gaps):
        return []
    return periods


def _number(s: str) -> str | None:
    if re.search(r"\d\s+\d", s):
        return None
    v = s.replace(" ", "")
    if v.startswith("(") and v.endswith(")") and _NUM.fullmatch(v[1:-1]):
        v = "-" + v[1:-1]
    return v if _NUM.fullmatch(v) and literal_number(v) is not None else None


@dataclass
class Row:
    label: Token
    values: list[Token]
    baseline: float


def _label(tokens: list[Token]) -> Token:
    return replace(tokens[0], text=" ".join(t.text for t in tokens), right=tokens[-1].right)


def _body(lines: list[list[Token]], head: list[Token], paths: list[list[str]], left: float, right: float) -> list[Row]:
    em = head[0].em
    start = (
        head[0].right - min(9 * em, 0.98 * (head[1].right - head[0].right)) if len(head) > 1 else head[0].right - 8 * em
    )
    data = []
    labels = []
    for line in lines:
        line = [t for t in line if left <= t.x < right and t.em >= em * 0.70 and t.em <= em * 1.55]
        if not line:
            continue
        vals, stub, extra = [], [], []
        for t in line:
            if t.right < start:
                stub.append(t)
                continue
            dist = min(abs(t.right - h.right) for h in head)
            if dist < em * 0.94 and (_number(t.text) or t.text.lower() in _GAP):
                vals.append(t)
            elif not data and dist < 2.7 * em and re.fullmatch(r"[a-zA-Z. ]{2,24}", t.text):
                extra.append(t)
            elif t.right < head[0].right - em:
                stub.append(t)
            else:
                extra.append(t)
        if not data and extra and not vals:
            # A second header line may qualify all years or just a revised estimate.
            for t in extra:
                j = min(range(len(head)), key=lambda k: abs(head[k].right - t.right))
                if abs(head[j].right - t.right) < 2.7 * em and re.fullmatch(r"[a-zA-Z. ]{2,24}", t.text):
                    paths[j].append(t.text)
            continue
        if vals:
            if extra or (len(head) > 2 and len(vals) < len(head) * 0.45):
                return []
            data.append((median(t.y for t in vals), vals))
        if stub and not extra:
            name = _label(stub)
            if any(c.isalpha() for c in name.text) and not re.match(r"\d+_/", name.text):
                labels.append(name)
        if extra and data:
            break
    if len(data) < 2 or not labels:
        return []
    rows = []
    for y, vals in data:
        nearby = [t for t in labels if abs(t.y - y) < 0.83 * max(t.em, em)]
        if not nearby or any("�" in t.text for t in nearby):
            return []
        # A centred wrap may straddle the amount, but never borrow a label
        # whose baseline is equally close to another row.
        if any(abs(t.y - other) <= abs(t.y - y) + 0.06 * em for t in nearby for other, _ in data if other != y):
            return []
        label = replace(nearby[0], text=" ".join(t.text for t in nearby))
        rows.append(Row(label, vals, y))
        for t in nearby:
            labels.remove(t)
    end = rows[-1].baseline
    for t in labels:
        if t.y < end and t.y > head[0].y and "�" not in t.text:
            rows.append(Row(t, [], t.y))
    return sorted(rows, key=lambda r: r.baseline)


def _sections(rows: list[Row], cells: list[list[str]]) -> dict[str, list[int]]:
    # Indentation within a printed band, with arithmetic confirmation for
    # sub-totals sharing the same margin. Keep source row indices throughout.
    paths = {}
    stack = []
    flat = (
        not any(not r.values for r in rows)
        and max(r.label.x for r in rows) - min(r.label.x for r in rows) < 2 * rows[0].label.em
    )
    nested = set()
    for j, r in enumerate(rows[:-1]):
        if not r.values and rows[j + 1].label.x - r.label.x < 0.55 * r.label.em:
            nested.add(j + 1)
    for i, row in enumerate(rows, 1):
        label = row.label
        while stack:
            p = rows[stack[-1] - 1]
            delta = (label.x - p.label.x) / label.em
            if not p.values:
                if delta > 0.55 or (
                    delta > -0.5 and p.label.bold and not label.bold and (stack[-1] in nested or p.label.text.isupper())
                ):
                    break
            elif delta > 0.65 or (flat and abs(delta) < 0.6 and p.label.bold and not label.bold):
                # A level amount cannot continue a group of ratios at the same indent.
                if not (
                    re.search(r"%|per\s*cent|share of|as .* of", p.label.text, re.I)
                    and _magnitude(cells[i]) > 100 * max(1, _magnitude(cells[stack[-1]]))
                ):
                    break
            stack.pop()
        paths[str(i)] = stack.copy()
        if i < len(rows):
            following = rows[i].label
            indent = (following.x - label.x) / label.em
            if (
                not row.values
                or (indent > 0.65 and (label.bold or indent < 3.2 or following.text.lower().startswith("of which")))
                or (label.bold and not following.bold and indent > -0.4 and not stack)
            ):
                stack.append(i)
    # Test pairs of adjacent sibling groups across independent periods. This
    # detects a merged subtotal even if the printer omitted the indentation.
    for i in range(len(rows) - 2, 0, -1):
        siblings = []
        for j in range(i + 1, len(rows) + 1):
            if paths[str(j)] == paths[str(i)]:
                siblings.append(j)
                if len(siblings) == 2:
                    break
            elif not any(k in paths[str(j)] for k in siblings):
                break
        if re.fullmatch(r"both sexes|total|all", cells[i][0], re.I):
            continue
        if len(siblings) != 2 or not _sum_pair(cells[i], *(cells[k] for k in siblings)):
            continue
        for k in range(i + 1, len(rows) + 1):
            path = paths[str(k)]
            if k in siblings or any(j in path for j in siblings):
                path.insert(len(paths[str(i)]), i)
    return paths


def _magnitude(row: list[str]) -> float:
    return median([abs(float(v.replace(",", "").strip("%"))) for v in row[1:] if _number(v)] or [0])


def _sum_pair(a: list[str], b: list[str], c: list[str]) -> bool:
    votes = 0
    for triple in zip(a[1:], b[1:], c[1:]):
        if not all(_number(v) and "%" not in v for v in triple):
            continue
        x, y, z = [float(v.replace(",", "")) for v in triple]
        if not y or not z:
            continue
        if abs(x - y - z) > (0.16 if any("." in v for v in triple) else 1e-6):
            return False
        votes += 1
    return votes >= 3


def _edges(values: list[float], margin: float) -> list[float]:
    mid = [(x + y) / 2 for x, y in pairwise(values)]
    return [
        values[0] - (mid[0] - values[0] if mid else margin),
        *mid,
        values[-1] + (values[-1] - mid[-1] if mid else margin),
    ]


def _table(
    n: int, order: int, head: list[Token], paths: list[list[str]], rows: list[Row]
) -> tuple[Table, dict[str, Any]] | None:
    em = head[0].em
    end = [t.right for t in head]
    xs = _edges(end, em * 2)
    ys = _edges([r.baseline for r in rows], em)
    # Solve the capacitated assignment on printed baselines and right stops.
    # Use token IDs as payload so that equal values keep independent provenance.
    tokens = [t for row in rows for t in row.values]
    words = [_PositionedWord(t.right, t.y, str(i), t.box) for i, t in enumerate(tokens)]
    slots = assign_cells(words, xs, ys)
    if not slots:
        return None
    cells = [[""] + [" / ".join(p) for p in paths]] + [[r.label.text] + [""] * len(head) for r in rows]
    boxes = {}
    for (i, j), idx in slots.items():
        t = tokens[int(idx)]
        if abs(t.right - end[j]) > em or abs(t.y - rows[i].baseline) > 0.6 * em:
            return None
        value = _number(t.text)
        cells[i + 1][j + 1] = value or t.text
        if value:
            boxes[f"{i + 1}:{j + 1}"] = list(t.box)
    if len(boxes) < max(3, len(head)) or any(r.values and not any(cells[i + 1][1:]) for i, r in enumerate(rows)):
        return None
    bounds = (
        min(r.label.x for r in rows),
        head[0].y - em,
        end[-1] + em,
        max(rows[-1].baseline, rows[-1].label.y) + em * 0.42,
    )
    loc = f"page:{n}:annual-series:{order}"
    table = Table(
        n,
        loc,
        bounds,
        "\n".join(" | ".join(r) for r in cells),
        cells,
        1,
        [[], *paths],
        f"annual-{n}-{order}.csv",
        value_boxes=boxes,
    )
    audit = dict(
        status="recovered",
        method=_METHOD,
        label_column=0,
        first_value_column=1,
        sections=_sections(rows, cells),
        verified_values=len(boxes),
        right_stops=end,
        baselines=[r.baseline for r in rows],
    )
    return table, audit


def _find(native: pymupdf.Page, lines: list[list[Token]] | None = None) -> list[tuple[Table, dict[str, Any]]]:
    if lines is None:
        lines = _lines(native)
    axes = [(i, h) for i, line in enumerate(lines) if (h := _axis(line))]
    results = []
    if len(axes) > 50:
        return []
    for i, head in axes:
        right = head[-1].right + 2 * head[0].em
        stop = next((j for j, h in axes if j > i and h[0].x < right and h[-1].right > head[0].x), len(lines))
        paths = [[t.text] for t in head]
        rows = _body(lines[i + 1 : stop], head, paths, 0, right)
        if rows and (result := _table(native.number + 1, len(results), head, paths, rows)):
            results.append(result)
    # Side panels with a single date require three consecutive aligned
    # label/value pairs and a separately established annual axis on the page.
    if results:
        for i, line in enumerate(lines[: axes[0][0]]):
            years = [t for t in line if _YEAR.fullmatch(t.text) and t.bold]
            if len(years) != 1:
                continue
            h = years[0]
            left = max((t.x for t in line if t.bold and t.x < h.x), default=0)
            pairs = []
            for below in lines[i + 1 : axes[0][0]]:
                if not any(abs(t.right - h.right) < h.em and _number(t.text) for t in below):
                    break
                pairs.append(below)
            if len(pairs) < 3:
                continue
            rows = _body(pairs, [h], [[h.text]], left - h.em * 0.2, h.right + h.em)
            if len(rows) >= 3 and (result := _table(native.number + 1, len(results), [h], [[h.text]], rows)):
                results.append(result)
    return sorted(results, key=lambda item: item[0].bbox[1])


def prepare(native: pymupdf.Page) -> Prepared | None:
    """Only supersede OCR on a readable text layer with verified annual columns."""
    if native.rotation or max(native.rect.width, native.rect.height) > 3000:
        return None
    try:
        lines = _lines(native)
        if not lines or len(lines) > 2000 or any("�" in t.text for line in lines for t in line):
            return None
        results = _find(native, lines)
        if not results:
            return None
        boxes = [pymupdf.Rect(t.bbox) for t, _ in results]
        if any(
            (a & b).get_area() > 0.08 * min(a.get_area(), b.get_area()) for j, a in enumerate(boxes) for b in boxes[:j]
        ):
            return None
        notes = []
        for line in lines:
            # Retain units and subtitles printed beside or under the year axis.
            outside = [
                t
                for t in line
                if not any(
                    b.contains(pymupdf.Point((t.x + t.right) / 2, t.y))
                    and (t.y >= check["baselines"][0] - 0.85 * t.em or t.right >= check["right_stops"][0] - 3 * t.em)
                    for b, (_, check) in zip(boxes, results, strict=True)
                )
            ]
            if not outside:
                continue
            box = (outside[0].x, min(t.box[1] for t in outside), outside[-1].right, max(t.box[3] for t in outside))
            n = native.number + 1
            notes.append(Block(n, f"page:{n}:series-text:{len(notes)}", box, _label(outside).text))
        return results, notes
    except (RuntimeError, ValueError, OSError, OverflowError, IndexError, KeyError, TTLibError, RecursionError):
        return None


def recover_series(
    native: pymupdf.Page, page: Page, cited: frozenset[str] = frozenset(), prepared: Prepared | None = None
) -> Page:
    checks = page.processing.get("table_completeness", {})
    damaged = page.processing.get("route") == "damaged_text"
    if page.processing.get("route") in {"forced_ocr", "overlay"} or page.status == "ocr_extracted":
        return page
    if not damaged and not (
        len(page.tables) == 1 and checks.get(page.tables[0].locator, {}).get("status") == "collapsed_columns"
    ):
        return page
    if any(
        t.locator in cited or t.value_boxes or t.number_notes or any(len(row) > 1 for row in t.cells)
        for t in page.tables
    ):
        return page
    found = prepared or prepare(native)
    if not found:
        return page
    results, notes = found
    if not damaged:
        old = page.tables[0]
        if not old.bbox or not old.requires_review:
            return page
        # Preserve the entire previously read numeric payload. A partial
        # reconstruction must not replace a collapsed multi-panel fragment.
        area = pymupdf.Rect(old.bbox)
        for line in old.cells:
            if not line or len(line[0].split()) < 3:
                continue
            nums = [v for v in line[0].split() if _number(v) and not _YEAR.fullmatch(v)]
            if len(nums) >= 3 and not any(all(v in table.text for v in nums) for table, _ in results):
                return page
        for table, _ in results:
            b = pymupdf.Rect(table.bbox)
            if (area & b).get_area() < 0.8 * b.get_area():
                return page
    blocks = [b for b in page.blocks if b.kind not in ("text", "table")]
    blocks.extend(notes)
    blocks.extend(t for t, _ in results)
    blocks.sort(key=lambda b: (b.bbox or (0, 0))[1])
    processing = {**page.processing, "table_completeness": {t.locator: check for t, check in results}}
    if damaged:
        processing["recovery"] = "verified_font_outlines"
    return replace(
        page,
        blocks=blocks,
        processing=processing,
        status="extracted",
        text="\n\n".join(b.text for b in blocks if b.text),
    )
