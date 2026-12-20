"""Reconcile page-grounded Terra text with the released OCR passage projection."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any

from pymupdf import Rect

from .book import normalize_for_search, search_key
from .defaults import BBOX_COORDINATE_COUNT

# Extraction tolerances and evidence requirements.
_MAX_DELETED_TEXT_TOKENS = 2
_MAX_REPLACED_TEXT_TOKENS = 3
_MIN_ALPHABETIC_TEXT_WORDS = 3
_MIN_TEXT_BOX_OVERLAP = 0.5
_MIN_CORRECTED_TEXT_BOX_COVERAGE = 0.6
_MIN_CORRECTED_TEXT_LENGTH_RATIO = 0.85
_MIN_CORRECTED_TEXT_SIMILARITY = 0.76
_MAX_UNRELATED_TEXT_SIMILARITY = 0.4
_MIN_TABLE_TEXT_CONTAINMENT = 0.85
_MIN_CANDIDATE_SCORE_MARGIN = 0.3
_MIN_CANDIDATE_SCORE = 1.15
_MIN_CHILD_TEXT_CONTAINMENT = 0.7


Record = dict[str, Any]
_NUMBER = re.compile(r"[+\-−]?\d+(?:[.,٬٫]\d+)*(?:\s*[%٪])?")


def _key(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:32]


def _box(item: Record) -> Rect | None:
    bounds = item.get("bbox")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != BBOX_COORDINATE_COUNT:
        return None
    try:
        box = Rect(bounds)
        if not box.is_empty and not box.is_infinite:
            return box
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _coverage(inner: Rect, outer: Rect) -> float:
    return (inner & outer).get_area() / inner.get_area()


def _same_place(a: Rect, b: Rect) -> bool:
    return max(_coverage(a, b), _coverage(b, a)) >= _MIN_TEXT_BOX_OVERLAP


def _contains(text: str, part: str) -> bool:
    phrase = search_key(part)
    if not phrase:
        return False
    # A restored number must not match the leading digits of a decimal or a larger integer.
    left = r"(?<![\w.,٬٫+\-−])" if phrase[0].isdigit() else r"(?<!\w)"
    right = r"(?![\w.,٬٫%٪])" if phrase[-1].isdigit() else r"(?!\w)"
    return bool(re.search(left + re.escape(phrase) + right, search_key(text)))


def _numbers(text: str) -> Counter[str]:
    return Counter(re.sub(r"\s+", "", value) for value in _NUMBER.findall(search_key(text)))


def _tokens(text: str) -> list[str]:
    return text.split()


def _alignment(old: str, new: str) -> SequenceMatcher:
    return SequenceMatcher(None, [search_key(t) for t in _tokens(old)], [search_key(t) for t in _tokens(new)], autojunk=False)


def _letters(text: str) -> str:
    return "".join(c for c in search_key(text) if c.isalnum())


def _safe_line(old: str, new: str, local_box: Rect, box: Rect) -> bool:
    """Replace a full OCR line only when words and all printed numbers remain accounted for."""
    if _coverage(local_box, box) < _MIN_CORRECTED_TEXT_BOX_COVERAGE or _numbers(old) - _numbers(new):
        return False
    a, b = _letters(old), _letters(new)
    match = SequenceMatcher(None, a, b, autojunk=False)
    if len(b) < _MIN_CORRECTED_TEXT_LENGTH_RATIO * len(a) or match.ratio() < _MIN_CORRECTED_TEXT_SIMILARITY:
        return False
    # OCR can fuse neighboring Arabic words. Character alignment permits those repairs
    # while rejecting an entire removed or substantially rewritten phrase.
    for tag, i, j, k, l in match.get_opcodes():
        if tag == "delete" and j - i > _MAX_DELETED_TEXT_TOKENS or tag == "replace" and max(j - i, l - k) > _MAX_REPLACED_TEXT_TOKENS:
            return False
    return True


def _novel(old: str, new: str) -> str:
    words = _tokens(new)
    return " ".join(word for tag, _, _, start, end in _alignment(old, new).get_opcodes()
                    if tag in {"insert", "replace"} for word in words[start:end])


def _distinct_line(old: str, new: str, local_box: Rect, box: Rect) -> bool:
    """Identify an additional contextual line in a broader OCR block, not a changed value."""
    if _coverage(local_box, box) >= _MIN_TEXT_BOX_OVERLAP or sum(any(c.isalpha() for c in w) for w in new.split()) < _MIN_ALPHABETIC_TEXT_WORDS:
        return False
    return SequenceMatcher(None, _letters(old), _letters(new), autojunk=False).ratio() < _MAX_UNRELATED_TEXT_SIMILARITY


def _reconcile_verified(passages: list[Record], audit: list[Record], reviews: list[Record], document: Record) -> None:
    """Apply independently page-checked dispositions to previously withheld readings.

    The model's original segment and reason remain in the audit. A replacement
    requires the exact prior passage text, so a stale review cannot overwrite it.
    """
    resolutions = {r["id"]: r for review in reviews for r in review.get("verified_reconciliations", [])}
    by_id = {p["id"]: p for p in passages}
    for decision in audit:
        correction = resolutions.get(decision.get("id"))
        if not correction or decision["status"] != "withheld":
            continue
        if correction.get("image_sha256") != decision.get("image_sha256") or not correction.get("source_context"):
            continue
        action = correction.get("action")
        page = decision["page"]
        target = by_id.get(correction.get("passage_id"))
        if action == "replace":
            if not target or target.get("table_id") or target.get("page", target["source_page"]) != page or target["text"] != correction.get("previous"):
                continue
            target["text"] = correction["text"]
        elif action == "add":
            origins = document.get("page_sources", [])
            source_page = origins[page - 1][0] if 0 < page <= len(origins) else page
            context = next((p for p in passages if p["source_page"] == source_page), {})
            prefix = f"doc:{document['id']}/tier:{document['tier']}/" if document.get("tier") else ""
            target = {"id": "p_" + decision["id"], "evidence_id": decision["id"], "page": page,
                      "source_page": source_page, "locator": decision["review_locator"] + ":" + decision["id"],
                      "citation": prefix + f"page:{page}", "section_path": context.get("section_path", []),
                      "bbox": decision["bbox"], "kind": "text", "role": "text", "text": correction["text"]}
            passages.append(target)
            by_id[target["id"]] = target
        elif action == "related":
            if not target or target.get("page", target["source_page"]) != page or not _contains(target["text"], decision["text"]):
                continue
        elif action != "context":
            continue
        decision.update(status="reviewed_" + action, reconciliation=correction)
        if action != "context":
            decision["passage_id"] = target["id"]
            target.setdefault("text_recovery", []).append({"id": decision["id"], "model": decision["model"],
                "bbox": decision["bbox"], "method": decision["status"], "review_locator": decision["review_locator"],
                "reading_status": "page_verified", "image_sha256": decision["image_sha256"]})
            target["normalized_text"] = normalize_for_search(target["text"])


def merge_released_text(passages: list[Record], sources: list[Record], reviews: list[Record], document: Record) -> tuple[list[Record], list[Record]]:
    """Produce one retrieval reading per source region, retaining every decision in the audit."""
    if not reviews:
        return passages, []
    by_page = defaultdict(list)
    local = defaultdict(list)
    for p in passages:
        by_page[p.get("page", p["source_page"])].append(p)
    for p in sources:
        local[p.get("page", p["source_page"])].append(p)
    audit = []
    supplements = defaultdict(list)
    added = []
    seen = set()

    for review in reviews:
        if review.get("status") not in {"candidate", "partial"} or type(review.get("page")) is not int:
            continue
        n = review["page"]
        for segment in review.get("segments", []):
            if not isinstance(segment, dict):
                audit.append({"page": n, "status": "withheld", "reason": "invalid_segment", "segment": segment})
                continue
            text, box = segment.get("text"), _box(segment)
            if not isinstance(text, str) or not text.strip() or box is None:
                audit.append({"page": n, "status": "withheld", "reason": "invalid_segment", "segment": segment})
                continue
            uid = _key(document["id"], n, tuple(round(v, 2) for v in box), search_key(text))
            decision = {"id": uid, "page": n, "text": text, "bbox": list(box), "review_locator": review["locator"],
                        "model": review.get("model"), "image_sha256": segment.get("image_sha256", review.get("image_sha256")), "status": "withheld"}
            audit.append(decision)
            if uid in seen:
                decision.update(status="duplicate", reason="same_segment")
                continue
            seen.add(uid)
            nearby = [p for p in by_page[n] if (bounds := _box(p)) is not None and _same_place(box, bounds)]
            if any(_contains(p["text"], text) or any(_contains(s, text) for s in supplements[p["id"]]) for p in nearby):
                decision.update(status="duplicate", reason="already_released")
                continue
            expanded = next((p for p in nearby if p in added and _contains(text, p["text"])), None)
            if expanded is not None:
                expanded["text"] = text
                decision.update(status="expanded", passage_id=expanded["id"])
                expanded["text_recovery"].append({"id": uid, "model": review.get("model"), "bbox": list(box), "method": "expanded",
                                                  "review_locator": review["locator"], "reading_status": review["status"],
                                                  "image_sha256": decision["image_sha256"]})
                continue
            if any("table_id" in p and _coverage(box, bounds) >= _MIN_TABLE_TEXT_CONTAINMENT for p in nearby if (bounds := _box(p)) is not None):
                decision["reason"] = "structured_table_region"
                continue

            locators = set(segment.get("local_locators", []))
            parents = [p for p in local[n] if p.get("locator") in locators and p.get("kind") == "text"
                       and (bounds := _box(p)) is not None and _same_place(box, bounds)]
            separate_source = None
            if len(parents) > 1:
                ranked = sorted(((max(_coverage(box, _box(p)), _coverage(_box(p), box)) +
                                  SequenceMatcher(None, _letters(p["text"]), _letters(text), autojunk=False).ratio(), p)
                                 for p in parents), key=lambda pair: pair[0], reverse=True)
                if ranked[0][0] - ranked[1][0] >= _MIN_CANDIDATE_SCORE_MARGIN and ranked[0][0] >= _MIN_CANDIDATE_SCORE:
                    parents = [ranked[0][1]]
                elif len({p["locator"] for p in parents}) == 1 and all(_distinct_line(p["text"], text, _box(p), box) for p in parents):
                    separate_source = parents[0]
                    parents = []
                else:
                    decision["reason"] = "ambiguous_local_alignment"
                    continue
            if parents:
                parent = parents[0]
                old = parent["text"]
                if _contains(old, text) and any(p["id"] == parent["id"] for p in nearby):
                    decision.update(status="duplicate", reason="already_read")
                    continue
                canonical = next((p for p in by_page[n] if p["id"] == parent["id"] or any(
                    c.get("id") == parent["id"] for c in p.get("continuations", []))), None)
                decision.update(local_locator=parent["locator"], original_text=old)
                # A numeric conflict remains available in the review audit. Never use both values as observations.
                old_numbers, new_numbers = _numbers(old), _numbers(text)
                # A page-number-only OCR fragment can span an entire contents row. Its number
                # and the section number from a separate labelled part of the row have distinct roles.
                separate_label = (not any(c.isalpha() for c in old) and any(c.isalpha() for c in text)
                                  and _coverage(_box(parent), box) < _MIN_CHILD_TEXT_CONTAINMENT)
                distinct = _distinct_line(old, text, _box(parent), box)
                if old_numbers and new_numbers and not (separate_label or distinct) and not (new_numbers <= old_numbers or old_numbers <= new_numbers):
                    decision["reason"] = "conflicting_numbers"
                    continue
                if distinct:
                    canonical = None
                elif canonical is not None and _safe_line(old, text, _box(parent), box) and canonical["text"].count(old) == 1:
                    canonical["text"] = canonical["text"].replace(old, text, 1)
                    decision.update(status="replaced_line", passage_id=canonical["id"])
                elif canonical is not None:
                    novel = _novel(old, text)
                    if not novel or _contains(canonical["text"], novel) or novel in supplements[canonical["id"]]:
                        decision.update(status="duplicate", reason="already_read")
                        continue
                    supplements[canonical["id"]].append(novel)
                    decision.update(status="supplemented", passage_id=canonical["id"], indexed_text=novel)
                else:
                    # A caption or figure label may have been removed by the native retrieval projection.
                    # Recover only its new reading, with the source page and location.
                    canonical = None
            else:
                canonical = None
                if locators and separate_source is None and segment.get("relationship") == "alternative_reading":
                    decision["reason"] = "missing_local_alignment"
                    continue
            if canonical is None:
                if not any(c.isalpha() for c in text) and not parents:
                    decision["reason"] = "unbound_number_or_symbol"
                    continue
                context = parents[0] if parents else separate_source or min(local[n], key=lambda p: abs((_box(p) or box).y0 - box.y0), default={})
                if separate_source:
                    decision["local_locator"] = separate_source["locator"]
                origins = document.get("page_sources", [])
                source_page = context.get("source_page", origins[n - 1][0] if 0 < n <= len(origins) else n)
                prefix = f"doc:{document['id']}/tier:{document['tier']}/" if document.get("tier") else ""
                canonical = {"id": "p_" + uid, "evidence_id": uid, "page": n, "source_page": source_page,
                             "locator": f"page:{n}:text-review:{uid}", "citation": prefix + f"page:{n}",
                             "section_path": context.get("section_path", []), "bbox": list(box), "kind": "text", "role": "text", "text": text}
                by_page[n].append(canonical)
                added.append(canonical)
                decision.update(status="added", passage_id=canonical["id"])
            canonical.setdefault("text_recovery", []).append({"id": uid, "model": review.get("model"), "bbox": list(box),
                "method": decision["status"], "review_locator": review["locator"], "reading_status": review["status"],
                "image_sha256": decision["image_sha256"],
                **({"local_locator": decision["local_locator"]} if "local_locator" in decision else {})})

    for p in [*passages, *added]:
        if parts := supplements.get(p["id"]):
            # Preserve the local line and attach only the additional tokens once, in that same retrieval passage.
            label = "قراءة إضافية من نفس الموضع" if re.search(r"[ء-ي]", p["text"]) else "Additional reading at the same location"
            p["text"] += "\n" + label + ": " + " | ".join(parts)
        if p.get("text_recovery"):
            p["normalized_text"] = normalize_for_search(p["text"])
    released = [*passages, *added]
    _reconcile_verified(released, audit, reviews, document)
    return sorted(released, key=lambda p: p.get("page", p["source_page"])), audit
