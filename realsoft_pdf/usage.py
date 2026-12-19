"""File-scoped processing metrics. Never store prompts, model output or file contents."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Iterator, TypeVar

if TYPE_CHECKING:
    from .pdf import ParseResult
    from .vision import Reading, RegionReader, Task


Record = dict[str, Any]
_T = TypeVar("_T")
_current: ContextVar[Record | None] = ContextVar("pdf_inference", default=None)
_visual: ContextVar[list | None] = ContextVar("pdf_visual_calls", default=None)


@contextmanager
def visual_calls() -> Iterator[list[Record]]:
    events: list[Record] = []
    token = _visual.set(events)
    try:
        yield events
    finally:
        _visual.reset(token)


@contextmanager
def measuring(record: Record) -> Iterator[None]:
    token = _current.set(record)
    try:
        yield
    finally:
        _current.reset(token)


def count(key: str) -> None:
    record = _current.get()
    if record is not None:
        record[key] = record.get(key, 0) + 1


def tokens(inputs: int, outputs: int) -> None:
    record = _current.get()
    if record is not None:
        record.update(input_tokens=int(inputs), output_tokens=int(outputs))


def recognize(reader: RegionReader, data: bytes, task: Task, page: int) -> Reading:
    return visual_request(task, page, lambda: reader.recognize(data, task))


def visual_request(task: str, page: int, run: Callable[[], _T]) -> _T:
    events = _visual.get()
    if events is None:
        return run()
    event: Record = {"task": task, "page": page}
    events.append(event)
    with measuring(event):
        try:
            return run()
        except Exception:
            event["failed"] = True
            raise


def model_usage(events: list[Record]) -> Record:
    # Missing counts from a custom reader are unknown, never estimated from text length.
    def total(key: str) -> int | None:
        if any(key not in event for event in events):
            return None
        return sum(event[key] for event in events)

    inputs, outputs = total("input_tokens"), total("output_tokens")
    return {
        "calls": len(events),
        "failed_calls": sum(bool(e.get("failed")) for e in events),
        "tasks": dict(Counter(e["task"] for e in events)),
        "pages": sorted({e["page"] for e in events}),
        "input_tokens": inputs,
        "output_tokens": outputs,
        "total_tokens": inputs + outputs if inputs is not None and outputs is not None else None,
    }


def generate_text(generate: Callable[[str], Any], prompt: str, page: int, events: list[Record]) -> str:
    """Support existing JSON string callbacks and responses with explicit token usage."""
    event: Record = {"task": "relations", "page": page}
    events.append(event)
    with measuring(event):
        reply = generate(prompt)
        usage = getattr(reply, "usage", None)
        if usage is not None:
            inputs = getattr(usage, "input_tokens", None)
            outputs = getattr(usage, "output_tokens", None)
            if isinstance(inputs, int) and isinstance(outputs, int):
                tokens(inputs, outputs)
        return getattr(reply, "output_text", reply)


def report(doc: ParseResult, requested: str, start: float, events: list[Record]) -> Record:
    def physical(n: int) -> int:
        return doc.page_sources[n - 1][0] if doc.page_sources else n

    vlm_counts = Counter(event["page"] for event in events)
    events = [dict(event, page=physical(event["page"])) for event in events]
    details = []
    engines = Counter()
    for p in doc.pages:
        plan = p.processing
        number = p.page_idx + 1
        calls = dict(plan.get("ocr_calls", {}))
        if plan.get("attempts"):
            calls["tesseract"] = calls.get("tesseract", 0) + plan["attempts"]
        engines.update(calls)
        details.append(
            {
                "page": number,
                "source_page": physical(number),
                "status": p.status,
                "route": plan.get("route", "native"),
                "tier": plan.get("tier", doc.tier),
                "tier_path": plan.get("tier_path", [doc.tier]),
                "tier_reasons": plan.get("tier_reasons", []),
                "layout": bool(plan.get("layout")),
                "layout_calls": plan.get("layout_calls", int(bool(plan.get("layout")))),
                "vlm_calls": vlm_counts[number],
                "visual_review_required": bool(
                    plan.get("visual_page_review", {}).get("required")
                    or plan.get("visual_auto_reason") and plan.get("blocked_reason")
                ),
                "ocr_calls": calls,
                "line_retries": plan.get("line_retries", 0),
                "issues": list(plan.get("issues", [])),
                **{
                    k: plan[k]
                    for k in (
                        "recovery",
                        "vision_fallback_error",
                        "visual_auto_reason",
                        "blocked_reason",
                        "layout_unavailable",
                        "layout_error",
                    )
                    if k in plan
                },
            }
        )

    def pages(predicate: Callable[[Record], bool]) -> list[int]:
        return sorted({p["source_page"] for p in details if predicate(p)})

    return {
        "requested_tier": requested,
        "tier": doc.tier,
        "mode": doc.parse_mode,
        "elapsed_ms": round((perf_counter() - start) * 1000, 2),
        "processed_pages": len(details),
        "final_tiers": dict(Counter(p["tier"] for p in details)),
        "source_pages": len({p["source_page"] for p in details}),
        "blank_pages": pages(lambda p: p["status"] == "blank"),
        "parsing": {
            "pages": pages(lambda p: True),
            "native_pages": pages(lambda p: p["status"] == "extracted" and not p["ocr_calls"]),
            "routes": dict(Counter(p["route"] for p in details)),
        },
        "layout": {"calls": sum(p["layout_calls"] for p in details), "pages": pages(lambda p: p["layout"])},
        "ocr": {
            "calls": sum(engines.values()),
            "engines": dict(engines),
            "pages": pages(lambda p: p["ocr_calls"] or p["status"] == "ocr_extracted"),
            "extracted_pages": pages(lambda p: p["status"] == "ocr_extracted"),
            "unresolved_pages": pages(lambda p: p["status"] == "needs_ocr"),
            "line_retries": sum(p["line_retries"] for p in details),
        },
        "vlm": model_usage(events),
        "llm": model_usage([]),
        "tables": len(doc.tables),
        "images": len(doc.images),
        "charts": len(doc.charts),
        "details": details,
    }


def summary(report: Record, language: str = "ar") -> str:
    """Short overview for both readers. Counts distinguish pages from model calls."""
    from .defaults import AUTO_STEPS
    from .resources import catalog

    labels = catalog(language)
    stages = report.get("final_tiers", {})
    counts = [f"{labels['ui.' + tier]} {stages[tier]}" for tier in AUTO_STEPS if stages.get(tier)]
    overview = labels["ui.usage_summary"].format(
        pages=report["processed_pages"],
        layout=report["layout"]["calls"],
        ocr=len(report["ocr"]["pages"]),
        vlm=report["vlm"]["calls"],
        llm=report["llm"]["calls"],
        seconds=round(report["elapsed_ms"] / 1000, 2) if "elapsed_ms" in report else "—",
    )
    return " · ".join([overview, *counts])
