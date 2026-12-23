"""Run local PDF extraction with optional, bounded S3dyeh PDF recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

import pymupdf

from .extract import _unit, extract_pdf
from .nuqta_page_reader import NuqtaRun
from .runtime import LAYOUT_FILES, OCR_FILES, Nuqta, PdfRuntime, config_path, load_pdf_runtime, use_pdf_runtime
from .scan import discard_hidden_scan_ocr
from .sideways import insert_sideways

if TYPE_CHECKING:
    from .vllm import VLLM

PDF_PARSE_TIMEOUT_SECONDS = 90
_LOCAL_RETURN_MARGIN_SECONDS = 5
_LOCAL_RESULT_LIMIT = 16 * 1024 * 1024
_OVERLAP_RATIO = 0.8
_EXTRACTED_STATUSES = frozenset({"extracted", "ocr_extracted"})


def extract_pdf_document(
    path: Path, max_pages: int | None = None, start_page: int = 1, *,
    auto_models: bool = True, config: Path | None = None,
    nuqta: Nuqta | Literal[False] | None = None, vllm: VLLM | None = None,
) -> dict[str, Any]:
    """Extract PDF evidence using optional model clients supplied by the caller."""
    with use_pdf_runtime(config, auto_models=auto_models and Path(path).is_file(), nuqta=nuqta):
        if not Path(path).is_file():
            return _extract_pdf_document(path, max_pages, start_page, vllm=vllm)
        with TemporaryDirectory(prefix="s3dyeh-scan-") as scratch, pymupdf.open(path) as pdf:
            end = len(pdf) if max_pages is None else min(len(pdf), start_page + max_pages - 1)
            ignored = discard_hidden_scan_ocr(pdf, range(max(1, start_page), end + 1)) if not pdf.needs_pass else set()
            if ignored:
                path = Path(scratch) / "scan-source.pdf"
                pdf.save(path, garbage=1)
            result = _extract_pdf_document(path, max_pages, start_page, vllm=vllm)
            for plan in result.get("pageProcessing", []):
                if plan["page"] in ignored:
                    plan["embedded_ocr_ignored"] = True
            return result


def _extract_pdf_document(path: Path, max_pages: int | None, start_page: int, *, vllm: VLLM | None = None) -> dict[str, Any]:
    """Expose visible QR values as located text units after OCR reconciliation."""
    from .qr import read_codes

    runtime = load_pdf_runtime()
    remote_review = vllm is not None and vllm.page_context
    result = extract_with_recovery(path, max_pages, start_page,
                                   **({"review_native_artwork": True} if remote_review else {}))
    if not result.get("ok") or not result.get("pageProcessing") or "units" not in result:
        return result
    units = list(result["units"])
    table_model = None
    scan_layout = None
    if runtime.table_structure_dir:
        from .table_structure import TableStructureModel, recover_units

        if runtime.arabic_book_enabled:
            from .nuqta_primary import _structure

            table_model = _structure(runtime)
        else:
            table_model = TableStructureModel(Path(runtime.table_structure_dir))
    with pymupdf.open(path) as pdf:
        for plan in result["pageProcessing"]:
            number = plan["page"]
            page = pdf[number - 1]
            if table_model and not plan.get("nuqta_primary") and plan.get("route") not in {"blank", "forced_ocr"}:
                indices = [i for i, unit in enumerate(units) if unit["locatorJson"]["page"] == number]
                scan_regions = None
                scan_assets = Path(runtime.local_model_dir) if runtime.local_model_dir else None
                if not runtime.arabic_book_enabled and scan_assets and not page.get_text("words") and page.get_images() and all(
                    (scan_assets / name).is_file() for name in (*LAYOUT_FILES, *OCR_FILES)
                ):
                    if scan_layout is None:
                        from .layout import Layout

                        scan_layout = Layout(scan_assets)
                    scan_regions = scan_layout.regions(page)
                if indices or scan_regions is not None:
                    options = {"scan_regions": scan_regions, "scan_assets": scan_assets} if scan_regions is not None else {}
                    replacement = recover_units(table_model, page, [units[i] for i in indices], plan, **options)
                    selected = set(indices)
                    at = indices[0] if indices else len(units)
                    units = [*units[:at], *replacement, *(unit for i, unit in enumerate(units[at:], at) if i not in selected)]
            for code in read_codes(page, plan):
                # Native text units use unrotated crop coordinates.
                bounds = pymupdf.Rect(code.bbox) * page.derotation_matrix
                item = _unit(
                    code.locator, code.locator, code.value, extraction_method="zxing-cpp", page=number, bounds=list(bounds)
                )
                # Skip the text reader's presentation-form folding for machine data.
                item["textContent"] = code.value
                item["locatorJson"].update(kind=code.kind, **code.payload())
                units.append(item)
    if table_model or runtime.nuqta_table_cells_enabled or len(units) > len(result["units"]):
        if runtime.nuqta_table_cells_enabled or any(unit["locatorJson"].get("columnEdges") for unit in units):
            from .table_structure import reconcile_scan_units

            with pymupdf.open(path) as pdf:
                units = reconcile_scan_units(units, pdf=pdf, plans={p["page"]: p for p in result["pageProcessing"]}, runtime=runtime)
        result["units"] = sorted(units, key=lambda u: u["locatorJson"]["page"])
    if table_model:
        from .table_structure import DEFAULT_MODEL_REVISION

        result.setdefault("parserVersions", {})["pdf-table-structure"] = getattr(table_model, "revision", DEFAULT_MODEL_REVISION)
    if vllm is not None:
        _review_pdf_evidence(path, result, vllm)
    from .table_sections import expand_table_cells, table_segments

    for unit in result["units"]:
        meta=unit["locatorJson"]
        if "cells" not in meta:
            continue
        headers=meta.get("headerRowCount",1)
        spans=meta.get("cellSpans",[])
        expanded,origins=expand_table_cells(meta["cells"],spans,headers)
        if origins:
            meta.update(expandedCells=expanded,expandedCellOrigins=origins)
        if table_model and getattr(table_model,"section_segments",False):
            segments=table_segments(meta["cells"],headers,spans,meta.get("columnHeaderPaths",[]))
            if segments:
                meta["tableSegments"]=segments
    return result


def _review_pdf_evidence(path: Path, result: dict[str, Any], reader: VLLM) -> None:
    """Reuse the page reviewer for evidence API callers without rerunning OCR."""
    from dataclasses import replace

    from . import routing, usage
    from .engine import _page_result
    from .pdf import ParseResult

    plans = {plan["page"]: plan for plan in result["pageProcessing"]}
    by_page: defaultdict[int, list[dict]] = defaultdict(list)
    for unit in result["units"]:
        by_page[unit["locatorJson"]["page"]].append(unit)
    with pymupdf.open(path) as pdf, usage.model_calls():
        pages = []
        for row in result["coverage"]["pages"]:
            number = row["page"]
            plan = plans[number]
            if plan.get("route") == "blank" or plan.get("nuqta_primary"):
                continue
            native = pdf[number - 1]
            units = by_page[number]
            if (row["status"] != "needs_ocr" and not native.get_image_info() and not native.get_cdrawings()
                    and not any(unit["locatorJson"].get("requiresReview") for unit in units)):
                continue
            processing = routing.start(plan, "auto")
            if reason := routing.basic_reason(processing, row["status"], True):
                routing.advance(processing, reason)
            page = _page_result(native, units, row["status"], True, [])
            pages.append(replace(page, processing=processing))
        if not pages:
            return
        reviewed = routing.review_pages(
            ParseResult(pages, len(pdf), "auto", "auto"), pdf, None, {}, lambda: reader,
            fallback=True, available=True, review_only=True, page_context=reader.page_context, on_progress=None,
        )
        if reviewed.vision_reviews:
            result["visionReviews"] = list(reviewed.vision_reviews)
        verified = {review["locator"] for review in reviewed.vision_reviews
                    if review.get("status") == "verified" and review.get("verified_grid")}
        for page in reviewed.pages:
            number = page.page_idx + 1
            plans[number].update(page.processing)
            for table in page.tables:
                if table.requires_review or table.locator not in verified or not table.bbox:
                    continue
                if any(unit["locator"] == table.locator for unit in by_page[number]):
                    continue
                box = pymupdf.Rect(table.bbox) * pdf[number - 1].derotation_matrix
                if any("cells" in unit["locatorJson"] and unit["locatorJson"].get("bbox")
                       and (box & pymupdf.Rect(unit["locatorJson"]["bbox"])).get_area() > _OVERLAP_RATIO * box.get_area()
                       for unit in by_page[number]):
                    continue
                unit = _unit(table.locator, table.locator, table.text, extraction_method="s3dyeh-vision-verified",
                             page=number, bounds=list(box), cells=table.cells, header_row_count=table.header_row_count,
                             column_header_paths=table.column_header_paths)
                unit["locatorJson"].update(cellSpans=table.cell_spans, requiresReview=False)
                by_page[number].append(unit)
        result["units"] = [unit for row in result["coverage"]["pages"] for unit in by_page[row["page"]]]


def extract_with_recovery(
    path: Path, max_pages: int | None = None, start_page: int = 1, *,
    retry_failed: bool = False, native_series: Callable[[int], bool] | None = None, force_nuqta: bool = False,
    on_ocr_progress: Callable[[int, int], None] | None = None,
    nuqta_run: NuqtaRun | None = None,
    review_native_artwork: bool = False,
) -> dict[str, Any]:
    """Recover text only. The caller handles symbols once, after layout and OCR."""
    deadline = monotonic() + PDF_PARSE_TIMEOUT_SECONDS - _LOCAL_RETURN_MARGIN_SECONDS
    runtime = load_pdf_runtime()
    if runtime.arabic_book_enabled:
        native = extract_pdf(path, max_pages=max_pages, start_page=start_page, allow_ocr=False)
        if not native.get("ok"):
            return native
        return _recover_nuqta_pages(path, native, runtime, force=force_nuqta, on_ocr_progress=on_ocr_progress,
                                    run=nuqta_run or NuqtaRun(), review_native_artwork=review_native_artwork)
    local_ready = bool(config_path() and runtime.local_model_dir and runtime.local_model_revision
                       and all((Path(runtime.local_model_dir) / name).is_file() for name in OCR_FILES))
    native = extract_pdf(path, max_pages=max_pages, start_page=start_page,
                         **({"prefer_local_ocr": True} if local_ready else {}))
    unresolved = native.get("needsVlmPages")
    if not native.get("ok") or not unresolved:
        return native
    plans = {r["page"]: r for r in native.get("pageProcessing", [])}
    # Full-page recovery cannot resolve a conflicting crop without bypassing
    # its independent reads. Leave those pages visible to the caller.
    pending = [n for n in unresolved if plans.get(n, {}).get("route") not in {"blank", "mixed"}]
    if native_series:
        pending = [n for n in pending if plans.get(n, {}).get("route") != "damaged_text" or not native_series(n)]
    if not pending:
        return native
    result = native
    batches = [pending]
    while batches:
        batch = batches.pop()
        recovered = _recover_local_pages(path, batch, deadline=deadline)
        local_first = [n for n in batch if plans.get(n, {}).get("local_ocr_first")]
        if (retry_failed or local_first) and len(batch) > 1 and recovered and not recovered.get("ok"):
            middle = len(batch) // 2
            batches.extend([batch[middle:], batch[:middle]])
            deadline = monotonic() + PDF_PARSE_TIMEOUT_SECONDS - _LOCAL_RETURN_MARGIN_SECONDS
            continue
        if recovered and recovered.get("ok"):
            result = _combine_pdf_evidence(result, recovered)
        elif local_first:
            # Fall back only when the local worker could not run. Partial or
            # disputed OCR remains unresolved instead of trusting an unchecked reading.
            for n in local_first:
                fallback = extract_pdf(path, max_pages=1, start_page=n)
                if fallback.get("ok"):
                    result = _combine_pdf_evidence(result, fallback)
                    for detail in fallback.get("pageProcessing", []):
                        plans[n]["attempts"] = detail.get("attempts", 0)
                        plans[n]["issues"].extend(detail.get("issues", []))
                plans[n]["tesseract_fallback"] = True
        details = {r["page"]: r for r in (recovered or {}).get("pageProcessing", [])}
        for n in batch:
            if n not in plans:
                continue
            if n in details:
                if "ocr_calls" in details[n]:
                    plans[n]["ocr_calls"] = details[n]["ocr_calls"]
                if "ocr_language" in details[n]:
                    plans[n]["ocr_language"] = details[n]["ocr_language"]
                if "arabic_book_ocr" in details[n]:
                    plans[n]["arabic_book_ocr"] = details[n]["arabic_book_ocr"]
                plans[n]["line_retries"] = details[n]["line_retries"]
                plans[n]["issues"].extend(details[n]["issues"])
            if n not in result["needsVlmPages"]:
                plans[n]["recovery"] = "completed"
            elif recovered is None:
                plans[n]["recovery"] = "unavailable"
            else:
                plans[n]["recovery"] = recovered.get("error", "incomplete")
        if batches:
            deadline = monotonic() + PDF_PARSE_TIMEOUT_SECONDS - _LOCAL_RETURN_MARGIN_SECONDS
    return result


def _native_artwork_overlay(page: pymupdf.Page, units: list[dict]) -> bool:
    """Distinguish authored artwork with visible text from a scan with a native folio."""
    from .extract import _BODY_END_RATIO, _BODY_START_RATIO
    from .visual_pages import _MIN_VISUAL_DRAWINGS

    body = page.cropbox.height
    text_blocks = [unit for unit in units if unit.get("extractionMethod") in {"pymupdf", "s3dyeh-rtl"}
                   and any(char.isalpha() for char in unit["textContent"])
                   and (box := unit["locatorJson"].get("bbox"))
                   and body * _BODY_START_RATIO < (box[1] + box[3]) / 2 < body * _BODY_END_RATIO]
    if len(text_blocks) >= 2:
        return True
    return len(page.get_cdrawings()) >= _MIN_VISUAL_DRAWINGS


def _recover_nuqta_pages(path: Path, native: dict[str, Any], runtime: PdfRuntime, *, force: bool,
                         on_ocr_progress: Callable[[int, int], None] | None = None, run: NuqtaRun,
                         review_native_artwork: bool = False) -> dict[str, Any]:
    from .nuqta_primary import read_scan_page

    plans = {plan["page"]: plan for plan in native.get("pageProcessing", [])}
    unresolved = set(native.get("needsVlmPages", []))
    by_page: defaultdict[int, list[dict]] = defaultdict(list)
    for unit in native["units"]:
        by_page[unit["locatorJson"]["page"]].append(unit)
    with pymupdf.open(path) as pdf:
        for row in native["coverage"]["pages"]:
            number = row["page"]
            plan = plans.get(number, {})
            if plan.get("route") == "blank" or (not force and number not in unresolved):
                continue
            if not force and review_native_artwork and plan.get("route") == "overlay" \
                    and _native_artwork_overlay(pdf[number - 1], by_page[number]):
                plan["recovery"] = "native_artwork_visual_review"
                continue
            if on_ocr_progress:
                on_ocr_progress(number, 0)
            try:
                units, primary, complete = read_scan_page(pdf[number - 1], runtime,
                                                         (lambda count: on_ocr_progress(number, count)) if on_ocr_progress else None,
                                                         run=run)
            except (OSError, RuntimeError, ValueError) as exc:
                units, complete = [], False
                primary = {"status": "needs_review", "calls": 0, "layout_regions": [], "error": "nuqta_page_failed",
                           "reading_status": "processing_error", "error_type": type(exc).__name__}
            finally:
                if on_ocr_progress:
                    on_ocr_progress(0, 0)
            plan["nuqta_primary"] = primary
            plan["ocr_calls"] = {"nuqta_page": primary["calls"]}
            if primary.get("model_revision"):
                plan["table_structure_v2"] = {"model_revision": primary["model_revision"],
                                               "proposals": primary["tables_detected"], "attempted": primary["tables_detected"],
                                               "accepted": primary["tables_extracted"]}
            if force:
                plan["route"] = "forced_ocr"
            installed = False
            if (force or plan.get("route") == "scan" or complete and plan.get("route") in {"overlay", "damaged_text"}) and units:
                anchors = [unit for unit in by_page[number] if unit.get("extractionMethod") == "pdf-outline"]
                by_page[number] = [*units, *anchors]
                installed = True
            else:
                for unit in units:
                    if unit["locatorJson"].get("bbox") and not _overlaps_existing(unit, by_page[number]):
                        _insert_recovered_unit(by_page[number], unit)
                        installed = True
            if complete and installed:
                row["status"] = "ocr_extracted"
                unresolved.discard(number)
                plan["recovery"] = "completed"
            else:
                row["status"] = "needs_ocr"
                unresolved.add(number)
                plan.setdefault("issues", []).append("nuqta_incomplete")
                plan["recovery"] = "incomplete"
    native["units"] = [unit for row in native["coverage"]["pages"] for unit in by_page[row["page"]]]
    native["needsVlmPages"] = sorted(unresolved)
    return native


def _recover_local_pages(path: Path, pages: list[int], *, deadline: float) -> dict[str, Any] | None:
    config = config_path()
    runtime = load_pdf_runtime()
    if (
        config is None
        or not runtime.local_model_dir
        or not runtime.local_model_revision
        or not Path(runtime.local_model_dir).is_dir()
    ):
        return None
    if deadline <= monotonic():
        return {"ok": False, "error": "deadline_exceeded"}
    try:
        with TemporaryDirectory(prefix="s3dyeh-") as name:
            scratch = Path(name).resolve()
            output = scratch / "recovered.json"
            environment = {
                **{key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ},
                "ORT_DISABLE_TELEMETRY": "1",
                "OMP_NUM_THREADS": "2",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "PYTHONDONTWRITEBYTECODE": "1",
                "TMP": str(scratch),
                "TEMP": str(scratch),
                "TMPDIR": str(scratch),
            }
            if os.name == "nt":
                # The offline model loader expects a home directory on Windows.
                environment["USERPROFILE"] = str(scratch)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    f"{__package__}.recovery",
                    str(path.resolve()),
                    str(output),
                    str(config.resolve()),
                    *map(str, pages),
                ],
                cwd=scratch,
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(0.0, deadline - monotonic()),
                check=True,
            )
            if output.stat().st_size > _LOCAL_RESULT_LIMIT:
                return {"ok": False, "error": "output_limit"}
            result = json.loads(output.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"ok": False, "error": "worker_failed"}
    return result if isinstance(result, dict) and result.get("ok") else {"ok": False, "error": "invalid_result"}


def _combine_pdf_evidence(native: dict[str, Any], recovered: dict[str, Any]) -> dict[str, Any]:
    unresolved = set(native["needsVlmPages"])
    coverage = native["coverage"]
    recovered_coverage = recovered["coverage"]
    if coverage["totalPages"] != recovered_coverage["totalPages"]:
        return native
    reported = set()
    resolved = set()
    for item in recovered_coverage["pages"]:
        page = item["page"]
        if page in unresolved:
            reported.add(page)
            if item["status"] in _EXTRACTED_STATUSES:
                resolved.add(page)
    source_units: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for unit in native["units"]:
        source_units[unit["locatorJson"]["page"]].append(unit)
    augmented = set()
    turned: defaultdict[int, list[dict]] = defaultdict(list)
    for unit in recovered["units"]:
        metadata = unit["locatorJson"]
        page = metadata["page"]
        if page not in reported or unit["locatorKind"] != "page_bbox":
            continue
        if unit.get("extractionMethod", "").startswith("s3dyeh-sideways"):
            turned[page].append(unit)
            continue
        if _overlaps_existing(unit, source_units[page]):
            continue
        _insert_recovered_unit(source_units[page], unit)
        augmented.add(page)
    for page, group in turned.items():
        if page in resolved and any("cells" in u["locatorJson"] for u in group):
            source_units[page] = insert_sideways(source_units[page], group)
            augmented.add(page)
    if not augmented:
        return native

    completed = augmented & resolved
    pages = [{**row, "status": "ocr_extracted"} if row["page"] in completed else row for row in coverage["pages"]]
    return {
        **native,
        "units": [unit for row in pages for unit in source_units[row["page"]]],
        "parserVersions": {**recovered["parserVersions"], **native["parserVersions"]},
        "needsVlmPages": [row["page"] for row in pages if row["status"] == "needs_ocr"],
        "coverage": {**coverage, "pages": pages},
    }


def _insert_recovered_unit(source: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    """Insert above the next aligned line without reordering native columns."""
    left, _, right, bottom = candidate["locatorJson"]["bbox"]
    for index, existing in enumerate(source):
        box = existing["locatorJson"].get("bbox")
        if not box or bottom > box[1]:
            continue
        overlap = min(right, box[2]) - max(left, box[0])
        if overlap >= min(right - left, box[2] - box[0]) / 2:
            source.insert(index, candidate)
            return
    source.append(candidate)


def _overlaps_existing(candidate: dict[str, Any], source: list[dict[str, Any]]) -> bool:
    bounds = pymupdf.Rect(candidate["locatorJson"]["bbox"])
    threshold = bounds.get_area() * _OVERLAP_RATIO
    text = " ".join(candidate["textContent"].split()).casefold()
    return any(
        text == " ".join(unit["textContent"].split()).casefold()
        or (
            unit["locatorJson"].get("bbox")
            and (bounds & pymupdf.Rect(unit["locatorJson"]["bbox"])).get_area() >= threshold
        )
        for unit in source
    )
