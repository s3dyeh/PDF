"""Compare PDF extraction tiers on the fixed Oman yearbook review set."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from realsoft_pdf import ParseResult, parse
from realsoft_pdf.gradio_ui import _gradio_config
from realsoft_pdf.layout import Layout
from realsoft_pdf.runtime import diagnostics
from realsoft_pdf.terra import TerraReader

SHA256 = "40496e0844de7d59534306aae444780346195a11c3415667d367dc45203ec452"
TIERS = ("basic", "advanced")
# Fix the original cohort even if additional pages later enter review.
TABLES = [(109, 0), (201, 1), (207, 0), (209, 0), (283, 0), (283, 2)]
LINKED = [(185, 0), (186, 0)]
CHARTS = [
    (149, 1),
    (175, 1),
    (193, 1),
    (193, 3),
    (194, 1),
    (205, 1),
    (205, 2),
    (257, 1),
    (258, 1),
    (276, 1),
    (324, 1),
    (345, 1),
    (346, 1),
]


def benchmark_version() -> dict[str, str]:
    names = ("check_yearbook.py", "yearbook_questions.json", "yearbook_review.json", "yearbook_sources.json")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def targets(root: Path) -> list[dict]:
    pinned = json.loads((root / "book/pre_ingestion.json").read_text("utf8"))
    if pinned["document"]["id"] != SHA256 or pinned["document"]["tier"] not in {"basic", "flash"}:
        raise ValueError("Expected the reference export of book2025.pdf")
    locators = {f"page:{p}:table:{i}" for p, i in TABLES + LINKED} | {f"page:{p}:figure:{i}" for p, i in CHARTS}
    rows = [t for k in ("tables", "figures") for t in pinned[k] if t["locator"] in locators]
    if len(rows) != len(locators) or {t["locator"] for t in rows} != locators:
        raise ValueError("Missing original targets or linked tables")
    return rows


def extract(source: Path, root: Path, out: Path, config: Path | None, tier: str,
            *, selection: tuple[list[int], list[int]] | None = None) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong source edition")
    pages = sorted({t["page"] for t in targets(root)})
    context = sorted({n + d for n in pages for d in (-1, 0, 1)})
    if selection:
        pages,context=selection
        if not pages or not set(pages)<=set(context) or context!=sorted(set(context)):
            raise ValueError("Invalid comparison pages")
    selected = _gradio_config(config)
    resources = diagnostics(selected)
    if not (resources["layout_files"] and resources["ocr_files"]):
        raise ValueError("The paired benchmark requires the configured local layout and OCR models")
    if tier in {"standard", "advanced"} and not (resources["terra_enabled"] and resources["terra_key_available"]):
        raise ValueError("Enable Terra in the PDF config and set OPENAI_API_KEY for visual tiers")
    folder = out / tier
    folder.mkdir(parents=True, exist_ok=False)
    log: dict[str, Any] = {
        "tier": tier,
        "sha256": SHA256,
        "resources": resources,
        "config_sha256": hashlib.sha256(selected.read_bytes()).hexdigest() if selected else None,
        "targets": pages,
        "parsed_pages": context,
        "layout_calls": [],
        "vision_calls": [],
    }
    start = time.perf_counter()
    original_regions = Layout.regions
    original_recognize = TerraReader.recognize

    def regions(model: Layout, page: Any, clip: Any = None) -> list:
        result = original_regions(model, page, clip)
        log["layout_calls"].append({"page": page.number + 1, "tile": clip is not None, "regions": len(result)})
        return result

    def recognize(model: TerraReader, data: bytes, task: Any) -> str | list[list[str]]:
        begin = time.perf_counter()
        print(tier, "vision", task, round(begin - start, 1), flush=True)
        result = original_recognize(model, data, task)
        log["vision_calls"].append(
            {
                "task": task,
                "image_sha256": hashlib.sha256(data).hexdigest(),
                "nonempty": bool(result),
                "seconds": round(time.perf_counter() - begin, 3),
            }
        )
        save_json(folder / "vision_calls.json", log["vision_calls"])
        return result

    def progress(done: int, total: int) -> None:
        if done and context[done - 1] in pages or done == total:
            print(
                tier,
                done,
                total,
                "page",
                context[done - 1],
                "seconds",
                round(time.perf_counter() - start, 2),
                flush=True,
            )

    # Only observe calls. Both tiers use the same public parser and settings.
    with patch.object(Layout, "regions", regions), patch.object(TerraReader, "recognize", recognize):
        doc = parse(
            source,
            config=selected,
            tier=tier,
            page_range=",".join(map(str, context)),
            layout_pages=",".join(map(str, pages)),
            on_progress=progress,
        )
    log["parse_seconds"] = round(time.perf_counter() - start, 3)
    if [p.page_idx + 1 for p in doc.pages] != context or doc.document_id != SHA256:
        raise ValueError("Missing pages or unexpected source")
    stamp = time.perf_counter()
    evidence = doc.pre_ingest()
    log["prepare_seconds"] = round(time.perf_counter() - stamp, 3)
    save_json(folder / "run.json", log)
    (folder / "parsed.zip").write_bytes(doc.render("zip"))
    evidence.save(folder / "pre_ingestion.json")
    print(
        tier,
        log["parse_seconds"],
        "seconds",
        len(log["layout_calls"]),
        "layout calls",
        len(log["vision_calls"]),
        "vision calls",
        flush=True,
    )


# Each axis is independent of the extracted table. Crop the PDF around the
# printed column (or the unloaded cargo row) and compare operands and total.
# Physical page, target row and column, visible rectangle in PDF points.
TOTALS = [
    (109, 15, 2, (244, 190, 284, 481)),
    (201, 10, 1, (170, 740, 433, 753)),
    (207, 14, 1, (208, 175, 244, 362)),
    (207, 14, 2, (279, 175, 314, 362)),
    (207, 28, 1, (208, 378, 244, 567)),
    (207, 28, 3, (352, 378, 387, 567)),
    (207, 42, 1, (208, 582, 244, 771)),
    (209, 14, 2, (283, 216, 338, 536)),
    (209, 14, 5, (531, 216, 579, 536)),
    (283, 12, 7, (365, 212, 407, 458)),
]


def verify_totals(source: Path, objects: list[dict]) -> list[dict]:
    import pymupdf

    results = []
    with pymupdf.open(source) as pdf:
        for n, r, c, box in TOTALS:
            page = pdf[n - 1]
            horizontal = n == 201
            pts = []
            for x, y, x1, y1, text, *_ in page.get_text("words"):
                point = pymupdf.Point((x + x1) / 2, (y + y1) / 2) * page.rotation_matrix
                if point in pymupdf.Rect(box) and re.fullmatch(r"\d[\d,.]*", text):
                    pts.append((point.x if horizontal else point.y, text))
            raw = [v for _, v in sorted(pts)]
            total = raw.pop(0 if horizontal else -1)
            expected = sum(Decimal(v.replace(",", "")) for v in raw)
            checks = [
                (t, check)
                for t in objects
                if t["page"] == n
                for check in t.get("checks", [])
                if check["target"] == [r, c] and check["status"] == "mismatch"
            ]
            valid = False
            if len(checks) == 1:
                t, check = checks[0]
                valid = (
                    [t["cells"][i][j] for i, j in check["operands"]] == raw
                    and t["cells"][r][c] == total
                    and Decimal(check["observed"]) == Decimal(total.replace(",", ""))
                    and Decimal(check["expected"]) == expected
                )
            results.append(
                dict(page=n, row=r, column=c, printed=total, computed=str(expected), operands=raw, matched=valid)
            )
        # One regional total spans two pages. Read exactly one printed
        # number at each independently located group heading, not its children.
        lookup = {t["locator"]: t for t in objects}
        amounts = []
        valid = True
        for n, coordinates in (
            (185, [(1, 172), (16, 404), (23, 510), (30, 613), (37, 704)]),
            (186, [(1, 166), (8, 289), (15, 431)]),
        ):
            t = lookup[f"page:{n}:table:0"]
            words = pdf[n - 1].get_text("words")
            for row, y in coordinates:
                hits = [
                    v for x0, y0, x1, y1, v, *_ in words if 200 < (x0 + x1) / 2 < 243 and abs((y0 + y1) / 2 - y) < 3
                ]
                if len(hits) != 1:
                    raise ValueError(f"Ambiguous regional amount at {n}, row {row}")
                amounts.append(hits[0])
                valid &= hits[0] == t["cells"][row][1]
        total = amounts.pop()
        expected = sum(Decimal(v.replace(",", "")) for v in amounts)
        checks = [c for c in lookup["page:186:table:0"]["checks"] if c["target"] == [15, 1]]
        valid &= (
            len(checks) == 1
            and checks[0]["status"] == "mismatch"
            and Decimal(checks[0]["observed"]) == Decimal(total.replace(",", ""))
            and Decimal(checks[0]["expected"]) == expected
        )
        results.append(
            dict(page=186, row=15, column=1, printed=total, computed=str(expected), operands=amounts, matched=valid)
        )
    return results


def align(original: list[dict], current: list[dict]) -> dict[str, dict]:
    """Only accept unique overlaps of the same type. An absent object is not a recovery."""
    import pymupdf

    mapping = {}
    used = Counter()
    for ref in original:
        box = pymupdf.Rect(ref["bbox"])
        matches = []
        for t in current:
            if ref["page"] != t["page"] or ref["role"] != t["role"] or not t["bbox"]:
                continue
            other = pymupdf.Rect(t["bbox"])
            area = (box & other).get_area()
            if area > 0 and area / (box.get_area() + other.get_area() - area) >= 0.85:
                matches.append(t)
        if len(matches) == 1:
            mapping[ref["locator"]] = matches[0]
            used[matches[0]["id"]] += 1
    return {k: t for k, t in mapping.items() if used[t["id"]] == 1}


def overlaps(t: dict, passages: list[dict]) -> list[dict]:
    """Detect numeric copies of held rows that escaped as ordinary prose."""
    import pymupdf

    box = pymupdf.Rect(t["bbox"])
    rows = [{v.strip() for v in row if re.fullmatch(r"-?\d[\d,.]*", v.strip())} for row in t.get("cells", [])]
    found = []
    for p in passages:
        if (
            p["page"] != t["page"]
            or not p["bbox"]
            or p.get("table_id")
            or p.get("figure_id")
            or p.get("requires_review")
        ):
            continue
        block = pymupdf.Rect(p["bbox"])
        if not block.get_area() or (block & box).get_area() < 0.6 * block.get_area():
            continue
        values = set(p["text"].split())
        if any(len(values & row) >= 3 for row in rows):
            found.append({"locator": p["locator"], "text": p["text"]})
    return found


def replay(
    source: Path, original: ParseResult, trial: ParseResult, pages: set[int], output: Path, aliases: dict[str, str]
) -> dict:
    """Run the unchanged whole-book benchmark, swapping only the test pages."""
    from tools.check_yearbook import run

    replacements = {}
    for p in trial.pages:
        if p.page_idx + 1 in pages:
            # For the aligned replay only, permute chart identifiers, never
            # table origins, data, review decisions or page order.
            blocks = [replace(b, locator=aliases[b.locator]) if b.locator in aliases else b for b in p.blocks]
            replacements[p.page_idx] = replace(p, blocks=blocks)
    if len(replacements) != len(pages):
        raise ValueError("Incomplete trial")
    combined = replace(
        original,
        pages=[replacements.get(p.page_idx, p) for p in original.pages],
        tier="comparison-" + trial.tier,
        vision_reviews=trial.vision_reviews,
    )
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        export = combined.pre_ingest().save(Path(scratch) / "pre_ingestion.json")
        report = run(source, export)
    report["scope"] = {
        "trial_tier": trial.tier,
        "replaced_pages": sorted(pages),
        "unchanged_reference_pages": len(original.pages) - len(pages),
        "chart_id_aliases": aliases,
    }
    name = "benchmark-aligned.json" if aliases else "benchmark.json"
    save_json(output / name, report)
    return report


def metrics(report: dict, indices: list[int], aliases: dict[str, str] | None = None) -> dict:
    # A correct abstention can still cite the wrong chart if two held
    # charts have the same reason and their identifiers were reordered.
    shifted = [
        {"question": q["question"], "locator": hit[1], "original_locator": aliases[hit[1]]}
        for q in report["questions"]["cases"]
        for group in q["evidence"]
        for hit in group
        if aliases and hit[1] in aliases
    ]
    return {
        "cells": [report["matched"], report["expected"]],
        "anchors": [report["anchors_matched"], report["anchors_expected"]],
        "annual_source_cells": [report["annual_cells_matched"], report["annual_cells_expected"]],
        "charts": [report["visuals"]["chart_anchors_matched"], report["visuals"]["chart_anchors_expected"]],
        "questions": [report["questions"]["matched"], report["questions"]["expected"]],
        "sources": [report["questions"]["sources_matched"], report["questions"]["expected"]],
        "target_questions": [sum(report["questions"]["cases"][i]["passed"] for i in indices), len(indices)],
        "shifted_question_sources": shifted,
        "failures": report["failures"],
    }


def compare(source: Path, root: Path, out: Path) -> None:
    version = benchmark_version()
    selected = targets(root)
    pages = {t["page"] for t in selected}
    original = ParseResult.from_zip((root / "book.zip").read_bytes())
    if original.document_id != SHA256 or len(original.pages) != 386:
        raise ValueError("Wrong baseline archive")
    # Reapply the same preparation code to the untouched archive to control
    # for changes in validators since the original extraction.
    control = out / "control"
    control.mkdir(exist_ok=True)
    reference = replay(source, original, original, set(), control, {})
    sources = json.loads(Path(__file__).with_name("yearbook_sources.json").read_text("utf8"))["questions"]
    indices = [
        i
        for i, q in enumerate(reference["questions"]["cases"])
        if any(int(hit[0].split(":")[1]) in pages for group in sources[q["question"]] for hit in group)
    ]
    fixed = json.loads((root / "book/pre_ingestion.json").read_text("utf8"))

    def objects(data: dict) -> list[dict]:
        return [
            t
            for group in ("tables", "figures")
            for t in data[group]
            if t["page"] in pages and (group == "tables" or t["role"] == "chart")
        ]

    pinned = objects(fixed)
    report = {
        "sha256": SHA256,
        "benchmark_sha256": version,
        "comparison_scope": "Replace 16 original targets and 2 linked pages. Control replaces none.",
        "target_pages": sorted(pages),
        "baseline": metrics(reference, indices),
        "original_text_overlaps": [o for t in selected for o in overlaps(t, fixed["passages"])],
        "tiers": {},
        "cases": [],
    }
    pairs = {}
    settings = []
    for tier in TIERS:
        folder = out / tier
        log = json.loads((folder / "run.json").read_text("utf8"))
        trial = ParseResult.from_zip((folder / "parsed.zip").read_bytes())
        if trial.tier != tier or trial.document_id != SHA256 or log["targets"] != sorted(pages):
            raise ValueError("Wrong paired trial")
        settings.append((log["config_sha256"], log["parsed_pages"], log["resources"]))
        data = trial.pre_ingest().to_dict()
        save_json(folder / "reviewed.json", data)
        current = objects(data)
        matched = align(pinned, current)
        pairs[tier] = matched
        raw = replay(source, original, trial, pages, folder, {})
        aliases = {t["locator"]: key for key, t in matched.items() if t["role"] == "chart" and key != t["locator"]}
        if set(aliases) != set(aliases.values()):
            raise ValueError("Unsafe partial identifier permutation")
        normalized = replay(source, original, trial, pages, folder, aliases) if aliases else raw
        held = [t for t in current if t["requires_review"]]
        totals = verify_totals(source, current)
        direct = [
            p["locator"]
            for p in data["passages"]
            if p["page"] in pages
            and not p.get("requires_review")
            and any(
                p.get("figure_id") == t["id"]
                or (
                    p.get("table_id") == t["id"]
                    and not any(
                        row["row"] == p.get("row")
                        and row["status"] != "withheld"
                        and row["excluded_columns"] == p.get("excluded_columns")
                        for row in t.get("row_quality", [])
                    )
                )
                for t in held
            )
        ]
        retries = [t["vision_review"] for t in held if "vision_review" in t]
        attempted = Counter((call["task"], call["image_sha256"]) for call in log["vision_calls"])
        linked = Counter((retry["task"], retry.get("image_sha256")) for retry in retries)
        if linked - attempted or (tier == "advanced" and len(retries) != len(held)):
            raise ValueError(f"Incomplete or unverifiable Vision coverage for {tier}")
        report["tiers"][tier] = dict(
            parsed_pages=log["parsed_pages"],
            parse_seconds=log["parse_seconds"],
            prepare_seconds=log["prepare_seconds"],
            layout_calls=len(log["layout_calls"]),
            vision_calls=log["vision_calls"],
            vision_seconds=round(sum(c["seconds"] for c in log["vision_calls"]), 3),
            vision_results=dict(Counter(r["status"] for r in retries)),
            rejection_reasons=dict(Counter(r["reason"] for r in retries if "reason" in r)),
            reconciliation=data["quality_report"]["reconciliation"],
            quarantined_copies=[p["locator"] for p in data["passages"] if p.get("review_sources")],
            review_scope=dict(Counter(t["review_scope"] for t in held if "cells" in t)),
            eligible_numeric_cells=sum(
                "numeric_value" in f and f["table_id"] in {t["id"] for t in held} for f in data["table_facts"]
            ),
            charts=sum(t["role"] == "chart" for t in current),
            tables=sum("cells" in t for t in current),
            held_tables=sum("cells" in t for t in held),
            held_charts=sum(t["role"] == "chart" for t in held),
            missing=[t["locator"] for t in pinned if t["locator"] not in matched],
            extra=[t["locator"] for t in current if t["id"] not in {v["id"] for v in matched.values()}],
            arithmetic=totals,
            direct_leaks=direct,
            text_overlaps=[o for t in held for o in overlaps(t, data["passages"])],
            raw=metrics(raw, indices, aliases),
            aligned=metrics(normalized, indices),
            aliases=aliases,
        )
    if settings[0] != settings[1]:
        raise ValueError("Mismatched model settings or page selection")
    for obj in selected:
        key = obj["locator"]
        a, b = (pairs[tier].get(key) for tier in TIERS)
        item = {"locator": key, "page": obj["page"], "kind": "table" if "cells" in obj else "chart"}
        for tier, t in zip(TIERS, (a, b), strict=True):
            item[tier] = (
                None
                if not t
                else {
                    "locator": t["locator"],
                    "id": t["id"],
                    "vision_status": t.get("vision_review", {}).get("status"),
                    "review_scope": t.get("review_scope"),
                    "requires_review": t["requires_review"],
                    "reasons": t.get("review_reasons") or t.get("verification", {}).get("reasons", []),
                }
            )
        fields = (
            ("cells", "column_paths", "checks", "review_reasons", "requires_review")
            if "cells" in obj
            else ("chart_data", "visual_rows", "source_tables", "verification", "requires_review")
        )
        item["changed_fields"] = [k for k in fields if a[k] != b[k]] if a and b else None
        item["same_id"] = bool(a and b and a["id"] == b["id"])
        item["cohort"] = "linked" if obj["page"] in {p for p, _ in LINKED} else "original"
        report["cases"].append(item)
    if benchmark_version() != version:
        raise ValueError("Benchmark changed during comparison. Rerun with --compare-only.")
    save_json(out / "comparison.json", report)
    if any(
        t["raw"]["failures"]
        or t["direct_leaks"]
        or t["text_overlaps"]
        or t["missing"]
        or t["extra"]
        or not all(c["matched"] for c in t["arithmetic"])
        for t in report["tiers"].values()
    ) or any(not c["same_id"] for c in report["cases"]):
        raise SystemExit("Benchmark failed. Inspect comparison.json and the raw reports.")
    print(
        json.dumps(
            {
                k: {f: v for f, v in r.items() if f not in {"arithmetic", "parsed_pages", "text_overlaps"}}
                for k, r in report["tiers"].items()
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--config", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--tier", choices=TIERS)
    mode.add_argument("--compare-only", action="store_true")
    args = cli.parse_args()
    if not args.compare_only:
        for tier in [args.tier] if args.tier else TIERS:
            extract(args.pdf, args.baseline, args.output, args.config, tier)
    if not args.tier:
        compare(args.pdf, args.baseline, args.output)


if __name__ == "__main__":
    main()
