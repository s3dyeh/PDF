"""Run local PDF extraction with optional, bounded S3dyeh PDF recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import pymupdf

from .extract import extract_pdf
from .runtime import config_path, load_pdf_runtime
from .sideways import insert_sideways

PDF_PARSE_TIMEOUT_SECONDS = 90
_LOCAL_RETURN_MARGIN_SECONDS = 5
_LOCAL_RESULT_LIMIT = 16 * 1024 * 1024
_OVERLAP_RATIO = 0.8
_EXTRACTED_STATUSES = frozenset({"extracted", "ocr_extracted"})


def extract_pdf_document(path: Path, max_pages: int | None = None, start_page: int = 1) -> dict[str, Any]:
    deadline = monotonic() + PDF_PARSE_TIMEOUT_SECONDS - _LOCAL_RETURN_MARGIN_SECONDS
    native = extract_pdf(path, max_pages=max_pages, start_page=start_page)
    unresolved = native.get("needsVlmPages")
    if not native.get("ok") or not unresolved:
        return native
    plans = {r["page"]: r for r in native.get("pageProcessing", [])}
    # Full-page recovery cannot resolve a conflicting crop without bypassing
    # its independent reads. Leave those pages visible to the caller.
    pending = [n for n in unresolved if plans.get(n, {}).get("route") not in {"blank", "mixed"}]
    if not pending:
        return native
    recovered = _recover_local_pages(path, pending, deadline=deadline)
    result = _combine_pdf_evidence(native, recovered) if recovered and recovered.get("ok") else native
    details = {r["page"]: r for r in (recovered or {}).get("pageProcessing", [])}
    for n in pending:
        if n in plans:
            if n in details:
                plans[n]["line_retries"] = details[n]["line_retries"]
                plans[n]["issues"].extend(details[n]["issues"])
            if n not in result["needsVlmPages"]:
                plans[n]["recovery"] = "completed"
            elif recovered is None:
                plans[n]["recovery"] = "unavailable"
            else:
                plans[n]["recovery"] = recovered.get("error", "incomplete")
    return result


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
        with TemporaryDirectory(prefix="realsoft-") as name:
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
        if unit.get("extractionMethod", "").startswith("realsoft-sideways"):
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
