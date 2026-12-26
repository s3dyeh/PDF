"""Audit Nuqta OCR or benchmark the document parser against source annotations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Iterator, TypeVar

import pymupdf

from s3dyeh import ParseResult, PreIngestionDocument, Table, __version__, defaults, parse
from s3dyeh.nuqta_cells import _number_key
from s3dyeh.runtime import load_pdf_runtime, use_pdf_runtime
from s3dyeh.statistical_checks import literal_number

_Position = TypeVar("_Position", int, str)


def _iou(first: list[float], second: list[float]) -> float:
    a, b = pymupdf.Rect(first), pymupdf.Rect(second)
    intersection = (a & b).get_area()
    union = a.get_area() + b.get_area() - intersection
    return intersection / union if union else 0.0


def _position_overlap(actual: list[float], reference: list[float], *, cell_bounds: bool) -> float:
    ink, cell = pymupdf.Rect(actual), pymupdf.Rect(reference)
    # A previous OCR revision may have retained extra rule or whitespace pixels in its ink box.
    area = ink.get_area() if cell_bounds else min(ink.get_area(), cell.get_area())
    return (ink & cell).get_area() / area if area else 0.0


def _matches(scores: list[tuple[float, _Position, _Position]], minimum: float) -> Iterator[tuple[_Position, _Position]]:
    left = set()
    right = set()
    for score, a, b in sorted(scores, reverse=True):
        if score >= minimum and a not in left and b not in right:
            left.add(a)
            right.add(b)
            yield a, b


def _cell_pairs(table: Table, reference: dict, *, allow_index: bool) -> Iterator[tuple[str, str, bool]]:
    boxes = reference.get("valueBoxes", {})
    scores = [(_position_overlap(actual, expected, cell_bounds=reference.get("value_box_kind") == "cell"), a, b)
              for a, actual in table.value_boxes.items() for b, expected in boxes.items()]
    pairs = list(_matches(scores, .8))
    for a, b in pairs:
        yield a, b, True
    if allow_index and list(map(len, table.cells)) == list(map(len, reference["cells"])):
        used = {key for pair in pairs for key in pair}
        for key in boxes.keys() - used - table.value_boxes.keys():
            yield key, key, False


def _compare(doc: ParseResult, reference: list[dict], evidence: PreIngestionDocument | None = None) -> dict:
    """Match values one-to-one by physical coordinates, including grids with added section rows."""
    expected = {page["page"]: page["tables"] for page in reference}
    refs = [table for tables in expected.values() for table in tables]
    counters = {
        "reference_tables": len(refs), "matched_tables": 0,
        "reference_full_tables": sum(not table.get("numeric_only") for table in refs),
        "exact_cell_matrices": 0, "exact_header_paths": 0,
        "reference_numeric_positions": sum(len(table.get("valueBoxes", {})) for table in refs),
        "matching_numeric_positions": 0, "matching_row_and_column": 0, "index_only_positions": 0,
        "matching_position_and_value": 0, "matching_position_and_literal": 0,
        "matching_grid_values": 0,
    }
    released = {}
    if evidence is not None:
        locators = {t["id"]: (t["page"], t["locator"]) for t in evidence.tables}
        released = {
            (*locators[f["table_id"]], f"{f['row']}:{f['column']}"): f
            for f in evidence.retrieval_dict()["table_facts"] if "numeric_value" in f
        }
    release = dict.fromkeys(("correct_released", "incorrect_released", "correct_value_not_released",
                             "incorrect_value_not_released", "missing_value"), 0)
    context_matches = Counter()
    context_checked = Counter()
    for page in doc.pages:
        page_number = page.page_idx + 1
        refs = expected.get(page_number, [])
        matches = [(_iou(list(table.bbox), ref["bbox"]), i, j)
                   for i, table in enumerate(page.tables) for j, ref in enumerate(refs)
                   if table.bbox and ref.get("bbox")]
        for i, j in _matches(matches, .5):
            table, ref = page.tables[i], refs[j]
            counters["matched_tables"] += 1
            if not ref.get("numeric_only"):
                counters["exact_cell_matrices"] += table.cells == ref["cells"]
                counters["exact_header_paths"] += table.column_header_paths == ref.get("columnHeaderPaths", [])
            for actual_position, reference_position, physical in _cell_pairs(table, ref, allow_index=evidence is not None):
                counters["matching_numeric_positions"] += physical
                counters["matching_row_and_column"] += physical and actual_position == reference_position
                counters["index_only_positions"] += not physical
                r, c = map(int, actual_position.split(":"))
                rr, cc = map(int, reference_position.split(":"))
                if r >= len(table.cells) or c >= len(table.cells[r]) or rr >= len(ref["cells"]) or cc >= len(ref["cells"][rr]):
                    continue
                actual_text, reference_text = table.cells[r][c], ref["cells"][rr][cc]
                same_literal = _number_key(actual_text) == _number_key(reference_text) is not None
                same_value = same_literal or literal_number(actual_text) == literal_number(reference_text) is not None
                counters["matching_position_and_literal"] += physical and same_literal
                counters["matching_position_and_value"] += physical and same_value
                counters["matching_grid_values"] += same_value
                if evidence is None or not actual_text.strip():
                    continue
                fact = released.get((page_number, table.locator, actual_position))
                if fact is None:
                    release["correct_value_not_released" if same_value else "incorrect_value_not_released"] += 1
                    continue
                context = ref.get("facts", {}).get(reference_position, {})
                checks = {key: fact.get(key) == value for key, value in context.items()}
                context_checked.update(checks.keys())
                context_matches.update(key for key, matched in checks.items() if matched)
                reference_number = literal_number(reference_text)
                same_fact = reference_number is not None and Decimal(fact["numeric_value"]) == reference_number
                release["correct_released" if same_fact and all(checks.values()) else "incorrect_released"] += 1
    total = counters["reference_numeric_positions"]
    if evidence is not None:
        release["missing_value"] = total - sum(release.values())
        counters["retrieval_agreement"] = {
            **release,
            "reference_fields": {key: {"checked": count, "matched": context_matches[key]}
                                 for key, count in sorted(context_checked.items())},
        }
    return {**counters, "position_agreement": counters["matching_numeric_positions"] / total if total else None,
            "position_and_value_agreement": counters["matching_position_and_value"] / total if total else None,
            "position_and_literal_agreement": counters["matching_position_and_literal"] / total if total else None}


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--pages", default="", help="Physical PDF pages, e.g. 7 or 1-20")
    cli.add_argument("--reference", type=Path, help="Optional JSON list of reference pages with source table positions")
    cli.add_argument("--benchmark", action="store_true", help="Benchmark any PDF configuration without requiring Nuqta")
    cli.add_argument("--ocr-mode", choices=("auto", "txt", "ocr"), default="auto")
    cli.add_argument("--tier", choices=defaults.PARSING_TIERS, default=defaults.DEFAULT_TIER)
    cli.add_argument("--auto-models", action="store_true", help="Allow the benchmark to provision the default model bundle")
    cli.add_argument("--no-images", action="store_true")
    args = cli.parse_args()
    if not args.pdf.is_file() or (args.config and not args.config.is_file()):
        cli.error("The PDF and runtime configuration must exist")
    if args.benchmark and not args.reference:
        cli.error("--benchmark requires --reference")
    if not args.benchmark and not args.config:
        cli.error("Nuqta verification requires --config")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Choose an empty output directory")
    reference = json.loads(args.reference.read_text(encoding="utf-8-sig")) if args.reference else None
    model = None
    if args.config:
        with use_pdf_runtime(args.config):
            runtime = load_pdf_runtime()
            if not args.benchmark and not runtime.arabic_book_enabled:
                cli.error("The runtime does not configure Nuqta OCR")
            model = runtime.arabic_book_model_id or runtime.arabic_book_model

    start = perf_counter()
    doc = parse(args.pdf, config=args.config, page_range=args.pages, auto_models=args.auto_models, vllm=False,
                tier=args.tier, ocr_mode=args.ocr_mode,
                image_analysis=not args.no_images,
                on_progress=lambda done, total: print(f"Processed {done}/{total} pages ({perf_counter() - start:.1f}s)", flush=True))
    elapsed = round(perf_counter() - start, 2)
    scans = [page for page in doc.pages if "nuqta_primary" in page.processing]
    unread = [page.page_idx + 1 for page in scans if not page.text.strip()]
    review = [page.page_idx + 1 for page in scans if page.status == "needs_ocr"]
    primary_calls = sum(page.processing["nuqta_primary"]["calls"] for page in scans)
    review_calls = sum(page.processing.get("nuqta_table_ocr", {}).get("calls", 0) for page in scans)
    report = {
        "version": __version__, "document_id": doc.document_id, "page_range": args.pages or "all",
        "model": model, "tier": args.tier, "ocr_mode": args.ocr_mode,
        "elapsed_seconds": elapsed,
        "pages": len(doc.pages), "scanned_pages": len(scans), "unread_pages": unread,
        "review_pages": review, "ocr_calls": primary_calls + review_calls, "numeric_recovery_calls": review_calls,
        "tables": len(doc.tables), "numeric_positions": sum(len(table.value_boxes) for table in doc.tables),
        "tables_requiring_review": sum(table.requires_review for table in doc.tables),
        "page_details": [{"page": page.page_idx + 1, "status": page.status, "characters": len(page.text),
                          "tables": len(page.tables), "nuqta": page.processing.get("nuqta_primary"),
                          "numeric_recovery": page.processing.get("nuqta_table_ocr")} for page in doc.pages],
    }
    evidence = doc.pre_ingest(source=args.pdf)
    if reference is not None:
        report["reference_agreement"] = _compare(doc, reference, evidence if args.benchmark else None)

    doc.save(args.output)
    evidence.save(args.output / "pre_ingestion.json")
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "page_details"}, ensure_ascii=True, indent=2))
    return int(not args.benchmark and (bool(unread) or not scans))


if __name__ == "__main__":
    raise SystemExit(main())
