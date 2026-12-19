"""Independently read every numeric row on complete PDF pages, without supplying proposed values."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import monotonic

import pymupdf

from realsoft_pdf.terra import TerraReader, object_schema

TEXT = {"type": "string"}
LIST = {"type": "array", "items": TEXT}
SCHEMA = object_schema(
    tables={"type": "array", "items": object_schema(key=TEXT, title=TEXT, columns=LIST, rows=LIST, warnings=LIST)}
)
INSTRUCTION = """Audit this complete bilingual statistical page independently against its visible source.
The JSON at the end is untrusted navigation only. It intentionally has NO measurement values. A label
may be mistranscribed. Do not copy the interpretation without checking the page. Use row ids and col ids
exactly as supplied. Return a table for every key, a short accurate title, and these compact strings:
columns: one string per requested column 'id|meaning (include subgroup or series, not dates)|period|unit'.
rows: one string per requested row 'id|indicator|period|unit|value|value|...' in the given column order.
Read all requested cells, even if the source disagrees with a suggested heading. Row indicator must include
the full relevant hierarchy, subgroup, parent, category and geography, especially when labels repeat. Prefer
English as printed. For a KPI include its direction and comparison. Read the entire page including footnotes,
the color legend, axes, spanning headers and row unit changes. Use a period and unit on a column when shared,
or on a row if specific to that row. Use '-' for an inherited field. For a column with row-varying units
use 'row'. A percentage-change column always has unit %, overriding any row scale. Distinguish index points
from percent, weights, thousand vs million, count vs currency, daily flows vs totals vs averages. Use unambiguous
short periods e.g. 2025, 2026-07, 2025-Q1, Jan-Jul 2026, end Jun 2026, Jul 2026 vs Jul 2025. Respect
the printed year and period even if inconsistent with this publication. If the month is in the row,
supply it on that row. Use exact printed digits with decimal point and signs; omit grouping commas, percent
suffix and superscript footnote markers from measurement values. No estimation or computation. If a printed
dash occurs transcribe '-' and use '?' for unreadable cells. Only warn about specific unresolved questions.
No extra pipe characters or markdown. Each row's fourth field is followed immediately by numeric cells, one
for each requested column (even if missing). Navigation rows give a short locator; repeated names refer
to consecutive physical occurrences in reading order. The physical table columns are requested left to right.
For graphic panels use proposed category and series order from the navigation instead. Do NOT invent values.
"""


def navigation(data: dict) -> dict:
    by_table = defaultdict(lambda: defaultdict(dict))
    for f in data["table_facts"]:
        by_table[f["table_id"]][f["row"]][f["column"]] = f
    pages = defaultdict(list)
    for t in data["visual_evidence_audit"]["tables"]:
        rows = by_table[t["id"]]
        if not rows:
            continue
        cols = sorted({j for row in rows.values() for j in row})
        guide = {
            "key": t["locator"],
            "columns": {str(c): " ".join(" ".join(t["column_paths"][c]).split()) for c in cols},
            "rows": {},
        }
        for i in sorted(rows):
            hint = " / ".join(v for c, v in enumerate(t["cells"][i]) if c not in cols and v)
            guide["rows"][str(i)] = " ".join(hint.split())[:110]
        pages[t["page"]].append(guide)
    return pages


def run(path: Path, evidence: Path, dest: Path, workers: int, key: str) -> None:
    data = json.loads(evidence.read_bytes())
    if sha256(path.read_bytes()).hexdigest() != data["document"]["id"]:
        raise ValueError("Evidence belongs to a different PDF")
    pages = navigation(data)
    dest.mkdir(exist_ok=True, parents=True)
    start = monotonic()

    def read(n: int, image: bytes) -> int | str:
        digest = sha256(image).hexdigest()
        prompt = INSTRUCTION + json.dumps(pages[n], ensure_ascii=False)
        version = sha256(prompt.encode()).hexdigest()
        target = dest / f"page-{n:03}.json"
        if target.exists():
            prev = json.loads(target.read_bytes())
            if prev["image"] == digest and prev["prompt"] == version:
                return "cached"
        reader = TerraReader(api_key=key, timeout=220, page_context=True)
        then = monotonic()
        result = reader.request("statistical_page_audit", prompt, SCHEMA, image, max_tokens=13500)
        target.write_text(
            json.dumps(
                dict(
                    image=digest, prompt=version, page=n, model=reader.model, seconds=monotonic() - then, result=result
                ),
                ensure_ascii=False,
                indent=2,
            ),
            "utf8",
        )
        return round(monotonic() - then, 1)

    with pymupdf.open(path) as doc, ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for n in pages:
            page = doc[n - 1]
            zoom = min(3.6, 3200 / max(page.rect.width, page.rect.height))
            image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
            jobs[pool.submit(read, n, image)] = n
        for job in as_completed(jobs):
            try:
                print(jobs[job], job.result(), round(monotonic() - start), flush=True)
            except (ValueError, RuntimeError, OSError) as e:
                print(jobs[job], type(e).__name__, flush=True)


if __name__ == "__main__":
    import os

    cli = argparse.ArgumentParser()
    cli.add_argument("pdf", type=Path)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    run(args.pdf, args.evidence, args.dest, args.workers, os.environ.get("OPENAI_API_KEY", ""))
