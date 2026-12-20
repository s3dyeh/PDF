"""Arabic book navigation, continuous tables and a portable RTL reader."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from html import escape
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import pymupdf

from . import defaults
from .digits import NUMERIC_SIGNS, normalize_digits, number_text
from .resources import VOCABULARY, ui
from .rtl import bidi_html

# Extraction tolerances and evidence requirements.
_MIN_PAGE_BLOCKS_FOR_MARGIN = 2
_MIN_COLUMN_TEXT_BOXES = 2
_MIN_OVERLAPPING_COLUMN_BOXES = 2
_MIN_PARALLEL_COLUMN_LINES = 2
_MIN_PARALLEL_LINE_MATCHES = 2
_MIN_REPEATED_BOOK_KEYS = 3
_MIN_SECTION_KEY_LENGTH = 4
_MIN_BOOK_COLUMN_BOXES = 4


_MAX_RUNNING_TEXT_CHARS = 180
_HEADER_CUTOFF = 0.094
_FOOTER_CUTOFF = 0.925
_SIDE_HEADER_CUTOFF = 0.09
_SIDE_FOOTER_CUTOFF = 0.91
_MIN_CONTINUATION_BOTTOM = 0.74
_MAX_CONTINUATION_TOP = 0.29
_COLUMN_ALIGNMENT_TOLERANCE = 0.04
_MIN_COLUMN_WIDTH = 0.12
_MAX_COLUMN_WIDTH = 0.64
_MIN_COLUMN_GUTTER = 0.025
_MIN_COLUMN_SPLIT = 0.3
_MAX_COLUMN_SPLIT = 0.7
_MAX_PARALLEL_LINE_GAP = 8
_PARALLEL_LINE_GAP_RATIO = 0.55
_MIN_PARALLEL_TOLERANCE = 9
_PARALLEL_TOLERANCE_RATIO = 0.35

if TYPE_CHECKING:
    from .pdf import Block, Page, ParseResult, Table


def search_key(text: str) -> str:
    """Fold presentation forms, elongation, vocalization and decimal digit scripts."""
    text = unicodedata.normalize("NFKC", text).casefold().translate(str.maketrans("یک", "يك"))
    return " ".join(
        "".join(
            ch
            for ch in normalize_digits(text)
            if ch != "ـ" and unicodedata.category(ch) not in {"Mn", "Cf"}
        ).split()
    )


_SEARCH_FOLD = NUMERIC_SIGNS | str.maketrans("أإآٱ،؛؟", "اااا,;?")
_SCRIPT_EDGE = re.compile(r"(?<=[ء-غف-ي])(?=[a-z\d]|[+-]\d)|(?<=[a-z\d])(?=[ء-غف-ي])")


def normalize_for_search(text: str) -> str:
    """A loose lookup key only. Keep structural comparisons on search_key."""
    text = text.replace("\u200b", " ")
    # Isolated presentation vowels expand to a space plus a combining mark.
    text = re.sub(r"[\ufe70-\ufe74\ufe76-\ufe7f]", "", text)
    key = search_key(text).translate(_SEARCH_FOLD)
    return _SCRIPT_EDGE.sub(" ", key)


@dataclass(frozen=True)
class TableGroup:
    parts: tuple[Table, ...]

    @property
    def row_sources(self) -> list[tuple[int, int]]:
        """Physical page and one-based original row for each exported row."""
        return [
            (t.page_number, i + 1)
            for j, t in enumerate(self.parts)
            for i in range(t.header_row_count if j else 0, len(t.cells))
        ]

    def combined(self) -> Table:
        first = self.parts[0]
        rows = []
        spans = []
        styles = {}
        for j, part in enumerate(self.parts):
            skip = part.header_row_count if j else 0
            spans.extend([len(rows) + r - skip, c, h, w] for r, c, h, w in part.cell_spans if r >= skip)
            for key, value in part.cell_styles.items():
                r, c = map(int, key.split(","))
                if r >= skip:
                    styles[f"{len(rows) + r - skip},{c}"] = value
            rows.extend(part.cells[skip:])
        filename = f"pages-{first.page_number:04d}-{self.parts[-1].page_number:04d}-{first.filename}"
        return replace(
            first,
            cells=rows,
            cell_spans=spans,
            cell_styles=styles,
            filename=filename,
            preview=b"",
            bbox=None,
            text="\n".join(" | ".join(row) for row in rows),
            locator="group:" + first.locator,
        )


def _heading(page: Page, table: Table) -> str:
    for b in reversed(page.blocks[: page.blocks.index(table)]):
        if b.kind == "text" and b.role not in {"header", "page_number", "unit"}:
            return search_key(b.text)
    return ""


def mark_running_text(pages: list[Page]) -> list[Page]:
    """Retain recurring margins for citations but omit them in reading mode."""

    def margin(page: Page, b: Block) -> tuple[str, str] | None:
        if len(page.blocks) < _MIN_PAGE_BLOCKS_FOR_MARGIN or b.kind != "text" or not b.bbox or len(b.text) > _MAX_RUNNING_TEXT_CHARS or not page.height:
            return None
        role = "header" if b.bbox[3] <= _HEADER_CUTOFF * page.height else "footer" if b.bbox[1] >= _FOOTER_CUTOFF * page.height else ""
        if not role and page.width > page.height and b.bbox[3] - b.bbox[1] > b.bbox[2] - b.bbox[0]:
            role = "header" if b.bbox[2] <= page.width * _SIDE_HEADER_CUTOFF else "footer" if b.bbox[0] >= page.width * _SIDE_FOOTER_CUTOFF else ""
        key = re.sub(r"\d+", "#", search_key(b.text))
        return (role, key) if role and len(key) > _MIN_SECTION_KEY_LENGTH else None

    frequencies = Counter(key for page in pages for key in {margin(page, b) for b in page.blocks} if key)
    result = []
    for page in pages:
        blocks = []
        for b in page.blocks:
            key = margin(page, b)
            if (
                key
                and frequencies[key] >= _MIN_REPEATED_BOOK_KEYS
                and b.role in {"", "page_number", "caption"}
                and not re.search(r"\d+\s*[-–]\s*\d+", b.text)
            ):
                b = replace(b, role=key[0])
            blocks.append(b)
        result.append(replace(page, blocks=blocks))
    return result


def table_groups(pages: list[Page]) -> list[TableGroup]:
    groups: list[list[Table]] = []
    for left, right in pairwise(pages):
        if right.page_idx != left.page_idx + 1 or not left.tables or not right.tables:
            continue
        a, b = left.tables[-1], right.tables[0]
        if a.requires_review or b.requires_review or not left.width or not right.width:
            continue
        if not a.bbox or not b.bbox or a.bbox[3] < left.height * _MIN_CONTINUATION_BOTTOM or b.bbox[1] > right.height * _MAX_CONTINUATION_TOP:
            continue
        if any(abs(a.bbox[i] / left.width - b.bbox[i] / right.width) > _COLUMN_ALIGNMENT_TOLERANCE for i in (0, 2)):
            continue
        head = [[search_key(v) for v in row] for row in a.cells[: a.header_row_count]]
        if not any(any(row) for row in head) or head != [
            [search_key(v) for v in row] for row in b.cells[: b.header_row_count]
        ]:
            continue
        if any(len(row) != len(head[0]) for t in (a, b) for row in t.cells):
            continue
        title, following = _heading(left, a), _heading(right, b)
        if not (title and title == following) and not re.search(VOCABULARY["continued_title_pattern"], following):
            continue
        if left.outline and right.outline and left.outline != right.outline:
            continue
        if groups and groups[-1][-1] is a:
            groups[-1].append(b)
        else:
            groups.append([a, b])
    return [TableGroup(tuple(g)) for g in groups]


@dataclass(frozen=True)
class ParallelText:
    """Aligned English (left) and Arabic (right) text, without changing source blocks."""

    rows: list[tuple[str, str, bool]]

    def html(self) -> str:
        rows = []
        for en, ar, heading in self.rows:
            cells = []
            for lang, direction, value in (("en", "ltr", en), ("ar", "rtl", ar)):
                label = bidi_html(value).replace("\n", "<br>")
                if heading:
                    label = "<strong>" + label + "</strong>"
                cells.append(f'<td lang="{lang}" dir="{direction}">{label}</td>')
            rows.append("<tr>" + "".join(cells) + "</tr>")
        return (
            f'<div class="grid"><table class="parallel" dir="ltr"><thead><tr><th>{ui("ui.english")}</th><th>{ui("ui.arabic")}</th></tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table></div>"
        )

    def markdown(self) -> str:
        lines = [f'| {ui("ui.english")} | {ui("ui.arabic")} |', "| :--- | ---: |"]
        for en, ar, heading in self.rows:
            cells = []
            for value in (en, ar):
                cell = escape(number_text(value), quote=False).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
                cells.append("**" + cell + "**" if heading and cell else cell)
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)


def column_divider(width: float, items: Iterator[tuple[tuple | None, str]]) -> float:
    """Use an off-centre gutter only when two parallel text columns support it."""
    middle = width / 2
    boxes = [
        box
        for box, text in items
        if box and _MIN_COLUMN_WIDTH * width <= box[2] - box[0] <= _MAX_COLUMN_WIDTH * width and any(c.isalpha() for c in text)
    ]
    if len(boxes) < _MIN_BOOK_COLUMN_BOXES or not any(b[0] < middle < b[2] for b in boxes):
        return middle
    boxes.sort(key=lambda b: b[0])
    edge = boxes[0][2]
    candidates = []
    for i, box in enumerate(boxes[1:], 1):
        cut = (edge + box[0]) / 2
        if _MIN_COLUMN_TEXT_BOXES <= i <= len(boxes) - _MIN_COLUMN_TEXT_BOXES and box[0] - edge >= width * _MIN_COLUMN_GUTTER and _MIN_COLUMN_SPLIT * width <= cut <= _MAX_COLUMN_SPLIT * width:
            columns = boxes[:i], boxes[i:]
            top = max(min(b[1] for b in col) for col in columns)
            bottom = min(max(b[3] for b in col) for col in columns)
            if top < bottom and all(sum(b[1] < bottom and b[3] > top for b in col) >= _MIN_OVERLAPPING_COLUMN_BOXES for col in columns):
                candidates.append(cut)
        edge = max(edge, box[2])
    return candidates[0] if len(candidates) == 1 else middle


def _parallel_text(blocks: list[Block], middle: float) -> ParallelText | None:
    columns = [[b for b in blocks if (b.bbox[0] >= middle) == right] for right in (False, True)]
    if min(map(len, columns)) < _MIN_PARALLEL_COLUMN_LINES:
        return None
    for i, column in enumerate(columns):
        letters = Counter(unicodedata.bidirectional(c) for b in column for c in b.text)
        if letters[("L", "AL")[i]] < max(6, 2 * letters[("AL", "L")[i]]):
            return None

    def paragraphs(column: list[Block]) -> list[tuple[float, float, str, bool]]:
        out = []
        for b in sorted(column, key=lambda b: b.bbox[1]):
            lines = b.text.strip().splitlines()
            if not lines:
                continue
            step = (b.bbox[3] - b.bbox[1]) / len(lines)
            for j, line in enumerate(lines):
                text = line.strip()
                if not text:
                    continue
                top = b.bbox[1] + step * j
                bullet = text.startswith(("- ", "• ", "▪ ", "● "))
                heading = b.role in {"paragraph_title", "doc_title"}
                if (
                    out
                    and not bullet
                    and not heading
                    and not out[-1][3]
                    and (
                        j
                        or (
                            top - out[-1][1] < min(_MAX_PARALLEL_LINE_GAP, step * _PARALLEL_LINE_GAP_RATIO)
                            and not out[-1][2].endswith((".", "!", "?", "؟", "؛", ":"))
                        )
                    )
                ):
                    prev = out.pop()
                    out.append((prev[0], top + step, prev[2] + " " + text, False))
                else:
                    out.append((top, top + step, text, heading))
        return out

    left, right = map(paragraphs, columns)
    i = j = matches = 0
    rows = []
    # Use vertical anchors, never zip paragraphs by index. An omitted translation
    # must leave an empty cell rather than shift all subsequent pairs.
    while i < len(left) or j < len(right):
        a = left[i] if i < len(left) else None
        b = right[j] if j < len(right) else None
        if a and b and abs(a[0] - b[0]) <= max(_MIN_PARALLEL_TOLERANCE, min(a[1] - a[0], b[1] - b[0]) * _PARALLEL_TOLERANCE_RATIO):
            rows.append((a[2], b[2], a[3] or b[3]))
            matches += 1
            i += 1
            j += 1
        elif a and (not b or a[0] < b[0]):
            rows.append((a[2], "", a[3]))
            i += 1
        else:
            rows.append(("", b[2], b[3]))
            j += 1
    if matches < _MIN_PARALLEL_LINE_MATCHES or matches * 2 < max(len(left), len(right)):
        return None
    return ParallelText(rows)


def layout_items(page: Page, *, include_margins: bool = False) -> Iterator[Block | ParallelText]:
    """Keep figures, wide captions and ordinary monolingual text outside translation tables."""
    region = []
    middle = column_divider(page.width, ((b.bbox, b.text) for b in page.blocks if b.kind == "text"))
    for b in page.blocks:
        if not include_margins and b.role in {"header", "footer", "page_number"}:
            continue
        if (
            middle
            and b.kind == "text"
            and b.bbox
            and not any(r.target for r in b.runs)
            and not b.anchors
            and b.role in {"", "paragraph_title", "doc_title", "text"}
            and (b.bbox[2] <= middle or b.bbox[0] >= middle)
        ):
            region.append(b)
            continue
        if region:
            paired = _parallel_text(region, middle)
            yield from ([paired] if paired else region)
            region = []
        yield b
    if region:
        paired = _parallel_text(region, middle)
        yield from ([paired] if paired else region)


def _block_html(block: Block) -> str:
    from .pdf import Formula, Image, Table

    key = escape(block.locator, quote=True)
    if isinstance(block, Table):
        warning = f'<small>{ui("ui.vision_extracted_table_awaiting_review")}</small>' if block.requires_review else ""
        return warning + f'<div id="{key}" class="grid" dir="ltr">{block.html()}</div>'
    if isinstance(block, (Image, Formula)) and block.data:
        src = escape(block.filename, quote=True)
        link = f'<img loading="lazy" src="images/{src}" alt="{escape(block.role or block.kind)}">'
        if isinstance(block, Image) and block.visual_rows:
            label = ui("ui.printed_chart_or_table_values") if block.chart_data else ui("ui.machine_reading_awaiting_review")
            link += f'<figcaption><a href="charts/{escape(Path(block.filename).stem)}.csv">{label}</a></figcaption>'
        if isinstance(block, Image) and block.role == "chart":
            if block.estimated_rows:
                link += f'<a href="charts/{escape(Path(block.filename).stem)}-estimates.csv">{ui("ui.separate_geometric_estimates")}</a>'
            if block.requires_review:
                link += f'<aside>{ui("ui.review_this_chart_cite_the_printed")}.</aside>'
            for series in block.chart_data.get("series", []):
                if series.get("incomplete"):
                    link += f'<aside>{ui("ui.some_percentages_are_absent_their_cells")}.</aside>'
                if "printed_sum" in series and abs(series["printed_sum"] - defaults.PERCENT) > defaults.PIE_TOLERANCE:
                    link += f"<aside>{ui('ui.sum_of_printed_percentages')} {series['printed_sum']:g}%</aside>"
                for conflict in series.get("discrepancies", []):
                    value = conflict.get("table", conflict.get("printed"))
                    link += f"<aside>{escape(conflict['category'])} · {ui('ui.printed_value')} {escape(str(value))} · {ui('ui.chart_estimate')} {conflict['estimate']}</aside>"
            if block.source_tables:
                link += (
                    "<p>"
                    + " · ".join(f'<a href="#{escape(k)}"><bdi>{escape(k)}</bdi></a>' for k in block.source_tables)
                    + "</p>"
                )
        if block.text:
            link += f'<details><summary>{ui("ui.extracted_text")}</summary><p dir="auto">{escape(block.text)}</p></details>'
        return f'<figure id="{key}">{link}</figure>'
    tag = {"doc_title": "h2", "paragraph_title": "h3", "caption": "strong", "footnote": "small"}.get(block.role, "p")
    content = (
        block.inline_html()
        if block.runs or block.anchors
        else "<br>".join("<bdi>" + bidi_html(line) + "</bdi>" for line in block.text.splitlines())
    )
    return f'<{tag} id="{key}" dir="auto">{content}</{tag}>'


def book_html(result: ParseResult) -> str:
    from .render import _font_css

    items = [f'<strong>{ui("ui.page_index")}</strong>']
    if result.charts:
        items.append(f'<a href="charts/index.json">{ui("ui.chart_data")}</a>')
        items.append(
            f'<details><summary>{ui("ui.charts")}</summary>'
            + "".join(
                f'<a href="#{escape(b.locator)}">{ui("ui.page")} {b.page_number} · {ui("ui.figure")} {i}</a>'
                for i, b in enumerate(result.charts, 1)
            )
            + "</details>"
        )
    sections = []
    prev = None
    for page in result.pages:
        n = page.page_idx + 1
        label = f"{ui('ui.of')} {result.total_pages}"
        if page.printed_page and page.printed_page != n:
            label += f" · {ui('ui.printed')} {page.printed_page}"
        if page.outline and page.outline != prev:
            items.append('<strong dir="auto">' + escape(" / ".join(page.outline)) + "</strong>")
        prev = page.outline
        items.append(f'<a href="#p{n}">{ui("ui.page")} {n} {label}</a>')
        content = "".join(b.html() if isinstance(b, ParallelText) else _block_html(b) for b in layout_items(page))
        sections.append(
            f'<article id="p{n}"><header>{ui("ui.page_start")} {n} · {label}</header>{content}<footer class="page-end">{ui("ui.page_end")} {n}</footer></article>'
        )
    return (
        f'<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1"><title>{ui("ui.extracted_book")}</title>\n<style>'
        + _font_css(True)
        + """
*{box-sizing:border-box}body{margin:0;display:grid;grid-template-columns:16rem minmax(0,1fr);background:#f2f5f6;color:#162c38;font:18px/1.8 Amiri,serif}
nav{height:100vh;overflow:auto;position:sticky;top:0;background:#143844;padding:1rem;color:white}nav strong,nav a{display:block;padding:.45rem}nav a{color:#bde7e3;text-decoration:none;font-size:.85rem}a:hover{background:#27505b}
main{padding:2vw;min-width:0}article{margin:0 auto 2rem;background:white;max-width:80rem;padding:3vw}header{color:#11675e;border-bottom:1px solid #cde1e2;padding-bottom:.8rem;margin-bottom:2rem}
p{white-space:pre-wrap;unicode-bidi:plaintext}img{max-width:100%;height:auto}figure{text-align:center;margin:1em 0}
.grid{overflow:auto;margin:1rem 0}table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}td{padding:.55rem;border:1px solid #cfe1e1;text-align:center;unicode-bidi:plaintext}tr:first-child{background:#17565b;color:white}tr:nth-child(even){background:#edf6f6}tr:hover:not(:first-child){background:#fff6ce}
aside{border-inline-start:4px solid #bf7411;background:#fff4d9;padding:.5em;margin:.5em;text-align:start}summary{cursor:pointer;padding:.5rem}figure a{color:#085d55}figure{padding:1em 0}
.parallel{table-layout:fixed;min-width:460px;direction:ltr}.parallel th{background:#15565b;color:white;padding:9px 14px}.parallel th:first-child,.parallel td:first-child{direction:ltr;text-align:left}.parallel th:last-child,.parallel td:last-child{direction:rtl;text-align:right}.parallel tbody tr:first-child td,.parallel tbody tr:first-child td *{color:#145d60!important;background:#edf6f6}.parallel td{padding:10px 14px;vertical-align:top;unicode-bidi:isolate;white-space:normal;overflow-wrap:anywhere;line-height:1.7}.parallel strong{color:#106064}.page-end{margin-top:24px;text-align:center;border-top:1px solid #cde1e2;padding:12px;color:#11675e;font-size:.85rem}
@media(max-width:750px){body{display:block}nav{position:static;height:12rem}}
@media print{body{display:block}nav{display:none}article{break-before:page}.grid{overflow:visible}}
</style><body><nav>"""
        + "".join(items)
        + "</nav><main>"
        + "".join(sections)
        + "</main></body></html>"
    )


def native_styles(source: pymupdf.Page, page: Page) -> Page:
    """Preserve unambiguous bold and italic text without changing logical characters."""
    from .pdf import Table, TextRun

    matrix = source.rotation_matrix
    spans = []
    for part in source.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in part.get("lines", []):
            for span in line["spans"]:
                value = unicodedata.normalize("NFKC", span["text"]).strip()
                if not value:
                    continue
                box = pymupdf.Rect(span["bbox"]) * matrix
                style = ("b" if span["flags"] & 16 else "") + ("i" if span["flags"] & 2 else "")
                spans.append(((box.tl + box.br) / 2, value, style))
    blocks = []
    for block in page.blocks:
        if not block.bbox or block.kind not in {"text", "table"}:
            blocks.append(block)
            continue
        bounds = pymupdf.Rect(block.bbox) + (-1, -1, 1, 1)
        local: dict[str, set[str]] = {}
        for point, value, style in spans:
            if bounds.contains(point):
                local.setdefault(value, set()).add(style)
        unique = {s: next(iter(flags)) for s, flags in local.items() if len(flags) == 1 and "" not in flags}
        if not unique:
            blocks.append(block)
            continue
        if isinstance(block, Table):
            styles = {
                f"{r},{c}": unique[text.strip()]
                for r, row in enumerate(block.cells)
                for c, text in enumerate(row)
                if text.strip() in unique
            }
            blocks.append(replace(block, cell_styles=styles))
            continue
        runs = []
        end = 0
        for pos, s in sorted((block.text.find(s), s) for s in unique if block.text.count(s) == 1):
            if (
                pos < end
                or (pos and block.text[pos - 1].isalnum())
                or (pos + len(s) < len(block.text) and block.text[pos + len(s)].isalnum())
            ):
                continue
            if pos > end:
                runs.append(TextRun(block.text[end:pos]))
            runs.append(TextRun(s, "b" in unique[s], "i" in unique[s]))
            end = pos + len(s)
        if runs and end < len(block.text):
            runs.append(TextRun(block.text[end:]))
        blocks.append(replace(block, runs=tuple(runs)))
    return replace(page, blocks=blocks)
