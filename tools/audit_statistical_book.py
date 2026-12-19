"""Offline finalization of a blind page reading and a second axis check."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from decimal import ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path

import pymupdf
import pypdfium2

from realsoft_pdf import ParseResult
from realsoft_pdf.pdf import Table
from realsoft_pdf.review_resolution import resolve, split_label_spans
from realsoft_pdf.statistical_audit import digest, number, unit_fields
from tools.read_statistical_evidence import INSTRUCTION, navigation

NUM = re.compile(r"(?<![\d,.])[-−–+]?\d+(?:[,٬،]\d{3})*(?:\.\d+)?(?!\d|[.,]\d)")


def verify(ok: object, context: object) -> None:
    if not ok:
        raise ValueError(f"Unresolved evidence: {context}")


def axis(lines: list[str]) -> dict[int, list[str]]:
    result = {}
    for line in lines:
        key, *parts = line.split("|")
        verify(int(key) not in result and len(parts) >= 3 and parts[0].strip(), line)
        result[int(key)] = parts
    return result


def source_conflict(issue: dict, records: list, raw: str) -> None:
    candidates = [f for f in records if f["key"] == issue["key"] and f["row"] == int(issue["id"])]
    if issue["field"] == "unit" and issue["previous"] == "Mbps":
        native = raw.replace("ـ", "")
        verify(
            "ميجابيت" in native
            and "Mbps" in native
            and "ميجابايت" not in native
            and any("ميجابيت" in f["subject_ar"] and f["unit"] == "Mbps" for f in candidates),
            issue,
        )
        issue["resolution"] = "Source labels agree in both languages (ميجابيت, Mbps)"
        return
    verify(len(candidates) == 1 and issue["field"] == "indicator", issue)
    target = candidates[0]
    verify(
        "انخفاض" in target["subject_ar"]
        and target["unit"] == "%"
        and target["label"] == issue["previous"]
        and "Increase" in target["label"],
        issue,
    )
    # A contradictory direction can only be resolved by the matching additive breakdown.
    words = set(re.findall(r"[ء-ي]{4,}", target["subject_ar"]))
    dates = [datetime.strptime(s, "%b %Y").strftime("%Y-%m") for s in target["period_label"].split(" vs ")]
    groups = []
    for date in dates:
        group = [
            f
            for f in records
            if f["period_label"] == date
            and len(words & set(re.findall(r"[ء-ي]{4,}", f["subject_ar"]))) >= 2
            and "production" in f["label"].lower()
            and f["unit"] == "thousand barrels"
        ]
        verify(len(group) >= 2 and len({f["key"] for f in group}) == 1, issue)
        groups.append(group)
    verify(len(groups) == 2 and [v["label"] for v in groups[0]] == [v["label"] for v in groups[1]], issue)
    new, old = [sum(number(v["readback"]) for v in g) for g in groups]
    delta = (new - old) * 100 / old
    printed = number(target["readback"])
    verify(delta < 0 and abs(delta).quantize(printed, rounding=ROUND_HALF_UP) == printed, issue)
    target["direction_check"] = dict(
        direction="decrease",
        previous=str(old),
        current=str(new),
        unit=groups[0][0]["unit"],
        source_cells=[v["ref"] for g in groups for v in g],
        evidence=issue["evidence"],
    )
    target["indicator"] = target["indicator"].replace("Increase", "Decrease")
    issue["resolution"] = target["direction_check"]


def load_page(folder: Path, n: int, pg: pymupdf.Page, guide: list, grids: dict, existing: dict) -> tuple[list, dict]:
    path = folder / f"page-{n:03}.json"
    rec = json.loads(path.read_bytes())
    check = json.loads((folder / ("axes-" + path.name)).read_bytes())
    z = min(3.6, 3200 / max(pg.rect.width, pg.rect.height))
    image = pg.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False).tobytes("png")
    prompt = INSTRUCTION + json.dumps(guide, ensure_ascii=False)
    keys = [g["key"] for g in guide]
    verify(
        rec["page"] == n
        and rec["image"] == sha256(image).hexdigest()
        and rec["prompt"] == sha256(prompt.encode()).hexdigest()
        and check["source"] == sha256(path.read_bytes()).hexdigest(),
        n,
    )
    verify(sorted(keys) == sorted(check["checked_keys"]) == sorted(t["key"] for t in rec["result"]["tables"]), keys)
    verify(all(s["key"] in keys for s in check["issues"]), n)
    records = []
    warnings = []
    for table in rec["result"]["tables"]:
        key = table["key"]
        cols = axis(table["columns"])
        rows = axis(table["rows"])
        guide_table = next(g for g in guide if g["key"] == key)
        verify(
            list(cols) == list(map(int, guide_table["columns"]))
            and sorted(rows) == sorted(map(int, guide_table["rows"])),
            key,
        )
        for s in check["issues"]:
            if s["key"] != key or s["axis"] == "source":
                continue
            verify(s["field"] == "indicator" and s["replacement"].strip(), s)
            if s["axis"] == "title":
                verify(table["title"] == s["previous"], s)
                table["title"] = s["replacement"]
            else:
                part = (rows if s["axis"] == "row" else cols)[int(s["id"])]
                verify(part[0] == s["previous"], s)
                part[0] = s["replacement"]
        for i, (label, date, unit, *values) in rows.items():
            verify(len(values) == len(cols), (key, i))
            for (j, (meaning, period, scale)), v in zip(cols.items(), values, strict=True):
                prior = existing.get((key, i, j))
                if v in ("-", "–", "—"):
                    verify(not prior and not grids[key][i][j].strip(" -–—ـ"), (key, i, j))
                    continue
                if prior:
                    verify(number(v) == number(prior["numeric_value"]), (key, i, j))
                period = (date if period in ("-", "row", "") else period).removeprefix("- ")
                scale = unit if scale in ("-", "row", "") else scale
                if scale == "weight" and period == "-":
                    period = "غير زمني · Index weight"
                unit_fields(scale, v)
                indicator = " · ".join(dict.fromkeys([table["title"], label, meaning]))
                records.append(
                    dict(
                        ref=f"{key}/{i},{j}",
                        key=key,
                        row=i,
                        column=j,
                        indicator=indicator,
                        subject_ar=(prior or {}).get("subject_ar", ""),
                        period_label=period,
                        unit=scale,
                        readback=v,
                        label=label,
                    )
                )
        for msg in table["warnings"]:
            if "rates" in msg and "percent" in msg:
                verify(all(f["unit"] == "rate" for f in records if f["key"] == key), msg)
                warnings.append(dict(key=key, message=msg, resolution="Rate as printed, no implied percentage"))
            else:
                verify(any(s["key"] == key and s["axis"] == "source" for s in check["issues"]), msg)
                warnings.append(dict(key=key, message=msg, resolution="See axis review"))
    for s in check["issues"]:
        if s["axis"] == "source":
            source_conflict(s, records, pg.get_text())
    return records, dict(
        model=rec["model"],
        image=rec["image"],
        readback_digest=check["source"],
        issues=check["issues"],
        warnings=warnings,
    )


def audit(doc: ParseResult, data: dict, pdf_path: Path, folder: Path) -> tuple[ParseResult, dict]:
    verify(doc.document_id == sha256(pdf_path.read_bytes()).hexdigest() == data["document"]["id"], "source digest")
    tables = data["visual_evidence_audit"]["tables"]
    keys = {t["id"]: t["locator"] for t in tables}
    grids = {t["locator"]: t["cells"] for t in tables}
    existing = {(keys[f["table_id"]], f["row"], f["column"]): f for f in data["table_facts"]}
    verify(len(existing) == len(data["table_facts"]), "duplicate input cell")
    records = {}
    details = {}
    with pymupdf.open(pdf_path) as pdf, pypdfium2.PdfDocument(str(pdf_path)) as other:
        for n, guide in navigation(data).items():
            group, details[n] = load_page(folder, n, pdf[n - 1], guide, grids, existing)
            pg = other[n - 1]
            tp = pg.get_textpage()
            native = Counter(number(m[0]) for m in NUM.finditer(tp.get_text_bounded()))
            tp.close()
            pg.close()
            missing = Counter(number(f["readback"]) for f in group) - native
            verify(not missing, (n, missing))
            records[n] = group
        doc = resolve(doc, pdf, records)
    pages = []
    all_cells = {}
    recovered = []
    for page in doc.pages:
        n = page.page_idx + 1
        if n not in records:
            pages.append(page)
            continue
        by_key = defaultdict(dict)
        for f in records[n]:
            k, i, j = f["key"], f["row"], f["column"]
            verify((k, i, j) not in all_cells, f["ref"])
            all_cells[k, i, j] = f
            by_key[k][i, j] = f
        parts = {}
        blocks = []
        for b in page.blocks:
            if isinstance(b, Table) and b.locator in by_key:
                vals = by_key[b.locator]
                verify(b.cells == grids[b.locator], b.locator)
                b = split_label_spans(b, {pos: f["readback"] for pos, f in vals.items()})
                cells = {}
                for (i, j), f in vals.items():
                    if (b.locator, i, j) not in existing:
                        verify(
                            b.cells[i][j] != grids[b.locator][i][j] and number(b.cells[i][j]) == number(f["readback"]),
                            f,
                        )
                        recovered.append(f["ref"])
                    cells[f"{i},{j}"] = {
                        k: f[k]
                        for k in ("indicator", "label", "period_label", "unit", "readback", "direction_check")
                        if k in f
                    }
                parts[b.locator] = dict(grid=digest(b.cells), cells=cells)
            blocks.append(b)
        verify(set(parts) == set(by_key), n)
        proof = dict(document=doc.document_id, tables=parts, digest=digest(parts), **details[n])
        pages.append(replace(page, blocks=blocks, processing={**page.processing, "statistical_audit": proof}))
    verify(existing.keys() <= all_cells.keys(), "input coverage")
    result = replace(doc, pages=pages)
    return result, dict(
        original=len(existing),
        matched=len(existing),
        total=len(all_cells),
        recovered=recovered,
        pages={n: len(group) for n, group in records.items()},
        tables=len(set(k for k, i, j in all_cells)),
        axes=details,
        resolutions={r["locator"]: r["resolution"] for r in result.vision_reviews if "resolution" in r},
    )


def save(doc: ParseResult, report: dict, folder: Path) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / folder.name
    archive = doc.render("zip")
    data = ParseResult.from_zip(archive).render("pre_ingestion_clean")
    facts = data["table_facts"]
    verify(len(facts) == report["total"] == len({f["id"] for f in facts}), "exported number of facts")
    verify(all(f.get("indicator") and f.get("period_label") and f.get("unit_en") for f in facts), "metadata coverage")
    verify(
        Counter(o["fact_id"] for o in data["analytics"]["observations"]) == Counter(f["id"] for f in facts), "analytics"
    )
    report["analytics_issues"] = data["analytics"]["issues"]
    axes = Counter((f["source_page"], f["indicator"], f["period_label"], f["unit_en"]) for f in facts)
    report["unique_axis_combinations"] = len(axes)
    report["periods"] = dict(Counter(f["period_label"] for f in facts))
    report["units"] = dict(Counter(f["unit_en"] for f in facts))
    report["pending"] = [r["locator"] for r in doc.vision_reviews if r.get("requires_review")]
    out.with_suffix(".zip").write_bytes(archive)
    out.with_suffix(".md").write_text(doc.render("markdown"), "utf8")
    out.with_suffix(".clean.pre_ingestion.json").write_text(json.dumps(data, ensure_ascii=False), "utf8")
    (folder / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    print({k: v for k, v in report.items() if k not in ("axes", "resolutions", "pages", "periods", "units")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("pdf", "archive", "evidence", "readings", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--read-pages", action="store_true", help="Run both full-page Terra passes before validation")
    args = cli.parse_args()
    if args.read_pages:
        import os

        from tools import check_statistical_axes, read_statistical_evidence

        key = os.environ["OPENAI_API_KEY"]
        read_statistical_evidence.run(args.pdf, args.evidence, args.readings, 3, key)
        check_statistical_axes.audit(args.pdf, args.readings, key)
    result, report = audit(
        ParseResult.from_zip(args.archive.read_bytes()), json.loads(args.evidence.read_bytes()), args.pdf, args.readings
    )
    print(list(report["resolutions"]), flush=True)
    save(result, report, args.output)
