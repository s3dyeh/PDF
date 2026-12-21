"""Run the configured Nuqta OCR on a book and save auditable layout results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from s3dyeh import ParseResult, parse
from s3dyeh.nuqta_cells import _number_key
from s3dyeh.runtime import load_pdf_runtime, use_pdf_runtime
from s3dyeh.statistical_checks import literal_number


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


def _compare(doc: ParseResult, reference: list[dict]) -> dict:
    """Match values one-to-one by physical coordinates, including grids with added section rows."""
    expected = {page["page"]: page["tables"] for page in reference}
    counters = {"reference_tables": 0, "matched_tables": 0, "reference_full_tables": 0, "exact_cell_matrices": 0,
                "exact_header_paths": 0, "reference_numeric_positions": 0, "matching_numeric_positions": 0,
                "matching_position_and_value": 0, "matching_position_and_literal": 0}
    for page in doc.pages:
        refs = expected.get(page.page_idx + 1, [])
        counters["reference_tables"] += len(refs)
        counters["reference_numeric_positions"] += sum(len(table.get("valueBoxes", {})) for table in refs)
        matches = sorted((_iou(list(table.bbox), ref["bbox"]), i, j)
                         for i, table in enumerate(page.tables) for j, ref in enumerate(refs)
                         if table.bbox and ref.get("bbox"))
        used = set()
        assigned = set()
        for overlap, i, j in reversed(matches):
            if overlap < .5 or i in used or j in assigned:
                continue
            used.add(i)
            assigned.add(j)
            table, ref = page.tables[i], refs[j]
            counters["matched_tables"] += 1
            if not ref.get("numeric_only"):
                counters["reference_full_tables"] += 1
                counters["exact_cell_matrices"] += table.cells == ref["cells"]
                counters["exact_header_paths"] += table.column_header_paths == ref.get("columnHeaderPaths", [])
            reference_boxes = ref.get("valueBoxes", {})
            position_matches = sorted((_position_overlap(actual_box, reference_box, cell_bounds=ref.get("value_box_kind") == "cell"),
                                       actual_position, reference_position)
                                      for actual_position, actual_box in table.value_boxes.items()
                                      for reference_position, reference_box in reference_boxes.items())
            used_positions = set()
            assigned_positions = set()
            for score, actual_position, reference_position in reversed(position_matches):
                if score < .8 or actual_position in used_positions or reference_position in assigned_positions:
                    continue
                used_positions.add(actual_position)
                assigned_positions.add(reference_position)
                counters["matching_numeric_positions"] += 1
                r, c = map(int, actual_position.split(":"))
                rr, cc = map(int, reference_position.split(":"))
                if r >= len(table.cells) or c >= len(table.cells[r]) or rr >= len(ref["cells"]) or cc >= len(ref["cells"][rr]):
                    continue
                actual_text, reference_text = table.cells[r][c], ref["cells"][rr][cc]
                same_literal = _number_key(actual_text) == _number_key(reference_text) is not None
                same_value = literal_number(actual_text) == literal_number(reference_text) is not None
                counters["matching_position_and_literal"] += same_literal
                counters["matching_position_and_value"] += same_value or same_literal
    total = counters["reference_numeric_positions"]
    return {**counters, "position_agreement": counters["matching_numeric_positions"] / total if total else None,
            "position_and_value_agreement": counters["matching_position_and_value"] / total if total else None,
            "position_and_literal_agreement": counters["matching_position_and_literal"] / total if total else None}


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--pages", default="", help="Physical PDF pages, e.g. 7 or 1-20")
    cli.add_argument("--reference", type=Path, help="Optional JSON list of reference pages with source table positions")
    cli.add_argument("--no-images", action="store_true")
    args = cli.parse_args()
    if not args.pdf.is_file() or not args.config.is_file():
        cli.error("The PDF and runtime configuration must exist")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Choose an empty output directory")
    reference = json.loads(args.reference.read_text(encoding="utf-8-sig")) if args.reference else None
    with use_pdf_runtime(args.config):
        runtime = load_pdf_runtime()
        if not runtime.arabic_book_enabled:
            cli.error("The runtime does not configure Nuqta OCR")

    start = perf_counter()
    doc = parse(args.pdf, config=args.config, page_range=args.pages, auto_models=False, vllm=False,
                image_analysis=not args.no_images,
                on_progress=lambda done, total: print(f"Processed {done}/{total} pages ({perf_counter() - start:.1f}s)", flush=True))
    elapsed = round(perf_counter() - start, 2)
    scans = [page for page in doc.pages if "nuqta_primary" in page.processing]
    unread = [page.page_idx + 1 for page in scans if not page.text.strip()]
    review = [page.page_idx + 1 for page in scans if page.status == "needs_ocr"]
    primary_calls = sum(page.processing["nuqta_primary"]["calls"] for page in scans)
    review_calls = sum(page.processing.get("nuqta_table_ocr", {}).get("calls", 0) for page in scans)
    report = {
        "model": runtime.arabic_book_model_id or runtime.arabic_book_model,
        "elapsed_seconds": elapsed,
        "pages": len(doc.pages), "scanned_pages": len(scans), "unread_pages": unread,
        "review_pages": review, "ocr_calls": primary_calls + review_calls, "numeric_recovery_calls": review_calls,
        "tables": len(doc.tables), "numeric_positions": sum(len(table.value_boxes) for table in doc.tables),
        "tables_requiring_review": sum(table.requires_review for table in doc.tables),
        "page_details": [{"page": page.page_idx + 1, "status": page.status, "characters": len(page.text),
                          "tables": len(page.tables), "nuqta": page.processing.get("nuqta_primary"),
                          "numeric_recovery": page.processing.get("nuqta_table_ocr")} for page in doc.pages],
    }
    if reference is not None:
        report["reference_agreement"] = _compare(doc, reference)

    doc.save(args.output)
    doc.pre_ingest(source=args.pdf).save(args.output / "pre_ingestion.json")
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "page_details"}, ensure_ascii=True, indent=2))
    return 1 if unread or not scans else 0


if __name__ == "__main__":
    raise SystemExit(main())
