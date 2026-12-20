"""Page decisions and selective visual retries for the automatic PDF reader."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable

import pymupdf

from . import defaults, usage
from .layout import TILE_COUNT, Layout, Region
from .page_review import review_exclusions, review_page
from .pdf import Formula, Page, _crop
from .vision import _latex
from .visual_pages import apply_visual_page, confirm_visual_panels, infographic_candidate, request_visual_page
from .vllm import VLLM

# Extraction tolerances and evidence requirements.
_MIN_TABLE_ROW_COUNT = 6
_REGION_REVIEW_RENDER_SCALE = 3.0


if TYPE_CHECKING:
    from .pdf import ParseResult
    from .pre_ingestion import PreIngestionDocument
    from .vision import RegionReader

Record = dict[str, Any]


def start(plan: Record, tier: str) -> Record:
    first = defaults.initial_tier(tier)
    return {**plan, "tier": first, "tier_path": [first], "tier_reasons": []}


def advance(plan: Record, reason: str) -> None:
    """Advance one step. Explicit tiers never use this automatic policy."""
    path = plan["tier_path"]
    plan["tier"] = defaults.AUTO_STEPS[len(path)]
    path.append(plan["tier"])
    plan["tier_reasons"].append(reason)


def basic_reason(plan: Record, status: str, needs_layout: bool) -> str:
    """Native extraction already gates OCR on scans, mixed regions or damaged text."""
    if status == "blank" or plan["route"] == "blank":
        return ""
    if plan["route"] in {"scan", "mixed", "overlay", "damaged_text", "forced_ocr"}:
        return plan["route"]
    if status in {"needs_ocr", "ocr_extracted"} or plan.get("attempts") or plan.get("ocr_calls"):
        return "ocr_required"
    return "layout_required" if needs_layout else ""


def unread_formulas(page: Page) -> list[Formula]:
    return [b for b in page.blocks if isinstance(b, Formula) and b.data and not b.text.strip()]


def has_visual_target(page: Page) -> bool:
    return bool(page.tables or unread_formulas(page) or any(i.role == "chart" for i in page.images))


def read_formulas(page: Page, reader: RegionReader, previews: dict[str, bytes] | None = None) -> Page:
    for formula in unread_formulas(page):
        data = formula.data if previews is None else previews.get(formula.locator)
        if not data:
            continue
        try:
            text = _latex(usage.recognize(reader, data, "formula", page.page_idx + 1))
        except (OSError, RuntimeError, ValueError) as exc:
            page.processing["vision_fallback_error"] = type(exc).__name__
            continue
        if text:
            page.blocks[page.blocks.index(formula)] = replace(formula, text=text)
    return replace(page, text="\n\n".join(b.text for b in page.blocks if b.text))


def _retry_box(item: Record, extra: list[Region], bounds: pymupdf.Rect) -> pymupdf.Rect:
    """Use tile boundaries only when they cover the entire original target."""
    box = pymupdf.Rect(item["bbox"]) & bounds
    for region in extra:
        if region.label == item["role"] and region.box.contains(box):
            return region.box & bounds
    return box


def refine(
    pdf: pymupdf.Document,
    pages: dict[int, Page],
    layout: Layout | None,
    base: dict[int, list[Region]],
    evidence: PreIngestionDocument,
    targets: dict[str, Record],
    reviews: list[Record],
    reader: RegionReader,
) -> None:
    """Retry unresolved observations once. Never replace reviewed native cells."""
    pending = defaultdict(list)
    for review in reviews:
        item = targets[review["locator"]]
        if review["status"] in {"incomplete", "rejected", "missing_preview"} or review.get("comparison") == "differs":
            pending[item["page"]].append(review)
    for number, page in pages.items():
        if page.processing["tier"] == "standard" and not page.processing.get("vision_fallback_error"):
            for formula in unread_formulas(page):
                if formula.bbox:
                    pending[number].append(
                        {
                            "locator": formula.locator,
                            "bbox": formula.bbox,
                            "role": "formula",
                            "image_sha256": sha256(formula.data).hexdigest(),
                        }
                    )
    for number, failed in pending.items():
        plan = pages[number].processing
        if layout is None or number not in base:
            plan["blocked_reason"] = "advanced_layout_unavailable"
            continue
        native = pdf[number - 1]
        original = base[number]
        try:
            regions = layout.detailed(native, base=original)
        except (OSError, RuntimeError, ValueError) as exc:
            plan["blocked_reason"] = "advanced_layout_failed"
            plan["layout_error"] = type(exc).__name__
            continue
        advance(plan, "unresolved_visual_review")
        plan["layout_calls"] += TILE_COUNT
        previews = {}
        formulas = {}
        for review in failed:
            locator = review["locator"]
            item = targets.get(locator, review)
            if not item.get("bbox"):
                continue
            box = _retry_box(item, regions[len(original) :], native.rect)
            if box.is_empty:
                continue
            data = _crop(native, box, zoom=_REGION_REVIEW_RENDER_SCALE).tobytes("png")
            if sha256(data).hexdigest() != review.get("image_sha256"):
                destination = formulas if item["role"] == "formula" else previews
                destination[locator] = data
        if formulas:
            pages[number] = read_formulas(pages[number], reader, formulas)
        if not previews:
            continue
        refined = evidence.vision_candidates(reader, locators=list(previews), limit=len(previews), _previews=previews)
        by_locator = {r["locator"]: r for r in refined}
        for review in failed:
            retry = by_locator.get(review["locator"])
            if retry and retry["status"] == "candidate" and retry.get("comparison") != "differs":
                review.update(retry)
                review.pop("reason", None)


def _whole_page_reviews(
    result: ParseResult, pdf: pymupdf.Document, pages: dict[int, Page], evidence: PreIngestionDocument,
    targets: dict[str, Record], formula_pages: set[int], text_pages: set[int], reader: VLLM,
    on_progress: Callable[[int, int], None] | None,
) -> ParseResult:
    reviews = []
    visual_pages = {n for n, p in pages.items() if _needs_visual_page(p)}
    from .overlay_text import needs_overlay_review, review_overlay

    overlays = {n for n, p in pages.items() if needs_overlay_review(p, pdf[n - 1])}
    selected = {item["page"] for item in targets.values()} | formula_pages | text_pages | visual_pages | overlays
    for index, number in enumerate(sorted(selected)):
        if on_progress:
            on_progress(index, len(selected))
        page = pages[number]
        items = [item for item in targets.values() if item["page"] == number]
        if number in visual_pages and result.tier == "auto":
            if page.processing["tier"] == "flash":
                advance(page.processing, "visual_content")
            if page.processing["tier"] == "basic":
                advance(page.processing, page.processing.get("visual_auto_reason", "unbound_graphical_observations"))
        if number in overlays and not items and number not in text_pages | formula_pages:
            pages[number], review = review_overlay(pdf[number - 1], page, reader)
            if not review.get("requires_review"):
                reviews.append(review)
                continue
            if review.get("reading", {}).get("kind") != "other" or number not in visual_pages:
                pages[number].processing["overlay_review"] = "pending"
                reviews.append(review)
                continue
        if (number not in text_pages | formula_pages
                and any(t["page"] == number and not t.get("requires_review") and len(t.get("cells", [])) >= _MIN_TABLE_ROW_COUNT
                        for t in evidence.tables)
                and (number in visual_pages or any(t["role"] == "chart" or "no_data_rows" in t.get("review_reasons", [])
                                                  for t in items))
                and all(t["role"] == "chart" or "no_data_rows" in t.get("review_reasons", []) for t in items)):
            from .visual_pages import supplement_visuals

            pages[number], found = supplement_visuals(pdf[number - 1], page, reader, items)
            if found and found[0].get("reason") == "request_failed":
                previous = found[0]
                pages[number], found = supplement_visuals(pdf[number - 1], page, reader, items)
                if found:
                    found[0]["previous_attempt"] = previous
            reviews.extend(found)
            continue
        if number in visual_pages:
            review = request_visual_page(pdf[number - 1], page, reader)
            if review["status"] == "incomplete" and review.get("reason") == "request_failed":
                retry = request_visual_page(pdf[number - 1], page, reader)
                retry["previous_attempt"] = review
                review = retry
            if review.get("reason") == "no_statistical_panel" and not items and number not in text_pages | formula_pages:
                reviews.append(review)
                continue
            review = confirm_visual_panels(pdf[number - 1], page, review, reader)
            pages[number], found = apply_visual_page(pdf[number - 1], page, review)
            reviews.extend(found)
            if pages[number] is not page:
                pages[number].processing.pop("blocked_reason", None)
                continue
        items = [item for item in targets.values() if item["page"] == number]
        exclusions = review_exclusions(page, items, [f for f in evidence.figures if f["page"] == number and f["role"] == "chart"],
                                       [t for t in evidence.tables if t["page"] == number])
        for item in items:
            if (skip := exclusions.get(item["locator"])) is not None:
                reason, owner = skip
                reviews.append({"locator": item["locator"], "task": item["role"], "status": "skipped", "reason": reason,
                                "scope": "local_triage", "requires_review": True, **({"covered_by": owner} if owner else {})})
        active = [item for item in items if item["locator"] not in exclusions]
        if active or number in formula_pages or number in text_pages:
            if result.tier == "auto":
                reason = "unread_text_after_ocr" if number in text_pages else "flagged_evidence" if active else "unread_formula"
                advance(page.processing, reason)
            page.processing.pop("blocked_reason", None)
            pages[number], found = review_page(pdf[number - 1], page, active, reader, review_text=number in text_pages)
            reviews.extend(found)
    if on_progress:
        on_progress(len(selected), len(selected))
    result = replace(result, pages=[pages.get(p.page_idx + 1, p) for p in result.pages], vision_reviews=tuple(reviews))
    if reviews:
        from .review_resolution import local_review_records, resolve

        result = resolve(result, pdf, local_review_records(result))
    return result


def _needs_visual_page(page: Page) -> bool:
    return bool(page.processing.get("visual_page_review", {}).get("required") or page.processing.get("visual_auto_reason"))


def review_pages(
    result: ParseResult,
    pdf: pymupdf.Document,
    layout: Layout | None,
    base_regions: dict[int, list[Region]],
    get_reader: Callable[[], RegionReader],
    *,
    fallback: bool,
    available: bool,
    review_only: bool = False,
    page_context: bool = False,
    on_progress: Callable[[int, int], None] | None,
) -> ParseResult:
    """Choose visual work only after the first pass and cross-page checks."""
    tier = result.tier
    auto = tier == "auto"
    deferred = fallback and available
    explicit_review = tier == "advanced" or review_only and tier == "standard"
    if not auto and not deferred and not explicit_review:
        return result
    pages = result.pages
    candidates = {}
    for p in pages:
        if p.status == "blank":
            continue
        if p.processing.get("nuqta_primary"):
            if p.status == "needs_ocr":
                p.processing["blocked_reason"] = "nuqta_incomplete"
            continue
        unresolved = p.status == "needs_ocr"
        if auto and not _needs_visual_page(p):
            if any(image.role == "infographic" for image in p.images):
                p.processing["visual_auto_reason"] = "infographic"
            elif deferred and page_context:
                reason = infographic_candidate(pdf[p.page_idx], p)
                # Failed OCR has its own whole-page reader for ordinary text and table crops.
                if reason and (not unresolved or reason == "embedded_artwork" and not p.tables):
                    p.processing["visual_auto_reason"] = reason
        visual_unresolved = _needs_visual_page(p)
        if auto and deferred and visual_unresolved and not page_context:
            p.processing["blocked_reason"] = "whole_page_review_disabled"
        if auto and not deferred:
            if unresolved or visual_unresolved or unread_formulas(p) or any(t.requires_review for t in p.tables):
                p.processing["blocked_reason"] = "vision_unavailable" if fallback else "automatic_ocr_disabled"
            continue
        if explicit_review or deferred and (unresolved or page_context and visual_unresolved or auto and p.processing["tier"] == "basic"):
            candidates[p.page_idx + 1] = p
    if not candidates:
        return result
    text_pages = {n for n, p in candidates.items() if page_context and result.parse_mode in {"auto", "ocr"} and p.status == "needs_ocr"}
    visual_pages = {n for n, p in candidates.items() if page_context and _needs_visual_page(p)}
    from .overlay_text import needs_overlay_review

    overlay_pages = {n for n, p in candidates.items() if page_context and needs_overlay_review(p, pdf[n - 1])}
    if auto and not text_pages and not visual_pages and not overlay_pages and not any(has_visual_target(p) for p in candidates.values()):
        for p in candidates.values():
            if p.status == "needs_ocr":
                p.processing["blocked_reason"] = "no_supported_visual_region"
        return result

    evidence = result.pre_ingest(
        extract_sentences=False, extract_table_facts=False, build_index=False, build_graph=False
    )
    targets = {
        key: item
        for key, item in evidence.visual_targets().items()
        if item["page"] in candidates and ":vision-table:" not in key
    }
    selected_pages = {item["page"] for item in targets.values()}
    formula_pages = {n for n, p in candidates.items() if (auto or review_only) and unread_formulas(p)}
    selected_pages.update(formula_pages)
    if auto:
        for n, p in candidates.items():
            if p.status == "needs_ocr" and n not in selected_pages:
                p.processing["blocked_reason"] = "no_supported_visual_region"
    if not selected_pages and not text_pages and not visual_pages and not overlay_pages:
        return result
    try:
        reader = get_reader()
    except (OSError, RuntimeError, ValueError) as exc:
        for n in selected_pages | text_pages | visual_pages | overlay_pages:
            candidates[n].processing.update(
                vision_fallback_error=type(exc).__name__, blocked_reason="vision_unavailable"
            )
        return result
    if isinstance(reader, VLLM) and reader.page_context:
        return _whole_page_reviews(result, pdf, candidates, evidence, targets, formula_pages, text_pages, reader, on_progress)
    if not selected_pages:
        return result
    if auto:
        for n in selected_pages:
            advance(candidates[n].processing, "unread_formula" if n in formula_pages else "flagged_evidence")
    for n in formula_pages:
        candidates[n] = read_formulas(candidates[n], reader)
    reviews = (
        evidence.vision_candidates(reader, locators=list(targets), limit=len(targets), on_progress=on_progress)
        if targets
        else []
    )
    if auto:
        refine(pdf, candidates, layout, base_regions, evidence, targets, reviews, reader)
    if formula_pages:
        result = replace(result, pages=[candidates.get(p.page_idx + 1, p) for p in pages])
    for review in reviews:
        review.pop("citation", None)
    return replace(result, vision_reviews=tuple(reviews))
