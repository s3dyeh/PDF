"""Explicitly send a single flagged PDF page and its table crop to the OpenAI Responses API.

Requires httpx and OPENAI_API_KEY. Import review_with_terra only for documents
authorized for external processing. No key or image is written to disk.
"""

import json
from functools import cache

import pymupdf

from realsoft_pdf.table_review import review_table
from realsoft_pdf.terra import MODEL, TerraReader, object_schema

string = {"type": "string"}


def array(t: dict) -> dict:
    return {"type": "array", "items": t}


plan = object_schema(
    is_table={"type": "boolean"},
    title=string,
    exclude=string,
    headers_left_to_right=array(string),
    first_label=string,
    last_label=string,
    body_row_count={"type": "integer"},
    bbox_xyxy_1000=array({"type": "integer"}),
)
data = object_schema(
    headers_left_to_right=array(string), rows_top_to_bottom=array(array(string)), uncertain_cells=array(string)
)


def _locate(reader: TerraReader, page: bytes, anchor: tuple[int, int]) -> dict:
    x, y = anchor
    return reader.request(
        "layout",
        f"""Inspect the ENTIRE page. A failed detector saw a fragment near x={x}, y={y} on a 0..1000 scale from top left. Find the full printed table containing the fragment, even when the detector only saw labels. Distinguish sibling panels, cumulative totals, graphs and prose. A table can be a borderless matrix with row labels in the middle and values flanking them, but must have column headings and repeated aligned data rows. If none set is_table false. Locate the header row FIRST. Report full header paths for each physical leaf column in strictly visual left-to-right page order, even for Arabic. Use empty strings for unlabeled label columns. Preserve original language. Identify first and last body row labels and count all body rows incl totals. Give a tight [left,top,right,bottom] for header(s) and all body rows, normalized to 0..1000. Do not read body values yet.""",
        plan,
        page,
        max_tokens=2200,
    )


def _transcribe(reader: TerraReader, crop: bytes, context: dict) -> dict:
    return reader.request(
        "table",
        """Read the table crop from the inspected page. Treat this layout as a hint only: """
        + json.dumps({k: v for k, v in context.items() if k != "exclude"}, ensure_ascii=False)
        + """. Include every printed cell (including all text labels, blank cells as empty strings, dashes, subtotal and total rows). Use strictly VISUAL LEFT TO RIGHT column order for header and each row, even in Arabic. Headers include each leaf column with its parent where applicable. Copy exact digits, decimal points, signs and thousands separators. Preserve label wording and language, omit decorative Arabic tatweel. No guessed numbers. Report any ambiguities in uncertain_cells, otherwise an empty list. Exclude titles, notes and other panels.""",
        data,
        crop,
    )


def review_with_terra(page: pymupdf.Page, target: dict) -> dict:
    """Try local reconstruction first. Only unresolved cases use the external reader."""

    @cache
    def reader() -> TerraReader:
        return TerraReader(timeout=160)

    result = review_table(
        page,
        target,
        locate=lambda image, anchor: _locate(reader(), image, anchor),
        transcribe=lambda image, context: _transcribe(reader(), image, context),
    )
    if result.get("method") != "local":
        result["model"] = MODEL
    return result
