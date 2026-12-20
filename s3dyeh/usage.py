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
_model_events: ContextVar[list[Record] | None] = ContextVar("pdf_model_calls", default=None)


@contextmanager
def model_calls() -> Iterator[list[Record]]:
    events: list[Record] = []
    token = _model_events.set(events)
    try:
        yield events
    finally:
        _model_events.reset(token)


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
    return model_request(task, page, lambda: reader.recognize(data, task))


def model_request(task: str, page: int, run: Callable[[], _T], events: list[Record] | None = None) -> _T:
    if events is None:
        events = _model_events.get()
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


def generate_text(
    generate: Callable[[str], Any], prompt: str, page: int, events: list[Record], task: str = "relations",
) -> str:
    """Support existing JSON string callbacks and responses with explicit token usage."""
    def run() -> str:
        reply = generate(prompt)
        usage = getattr(reply, "usage", None)
        if usage is not None:
            inputs = getattr(usage, "input_tokens", None)
            outputs = getattr(usage, "output_tokens", None)
            if isinstance(inputs, int) and isinstance(outputs, int):
                tokens(inputs, outputs)
        return getattr(reply, "output_text", reply)

    return model_request(task, page, run, events)


def merge_model_usage(first: Record, second: Record) -> Record:
    """Combine parsing and evidence-stage model usage, retaining unknown counts."""
    result = {
        "calls": first["calls"] + second["calls"],
        "failed_calls": first["failed_calls"] + second["failed_calls"],
        "tasks": dict(Counter(first["tasks"]) + Counter(second["tasks"])),
        "pages": sorted(set(first["pages"]) | set(second["pages"])),
    }
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        a, b = first.get(key), second.get(key)
        result[key] = a + b if a is not None and b is not None else None
    return result


def restore_report(report: Record) -> Record:
    """Migrate stored reports from the former two-counter format."""
    if "vlm" not in report and "llm" not in report:
        return report
    restored = {key: value for key, value in report.items() if key not in {"vlm", "llm"}}
    restored["vllm"] = merge_model_usage(report.get("vlm", model_usage([])), report.get("llm", model_usage([])))
    restored["details"] = [
        {**{key: value for key, value in detail.items() if key != "vlm_calls"},
         "vllm_calls": detail.get("vlm_calls", 0)} for detail in report.get("details", [])
    ]
    return restored


def report(doc: ParseResult, requested: str, start: float, events: list[Record]) -> Record:
    def physical(n: int) -> int:
        return doc.page_sources[n - 1][0] if doc.page_sources else n

    vllm_counts = Counter(event["page"] for event in events)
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
                "vllm_calls": vllm_counts[number],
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
        "vllm": model_usage(events),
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
        vllm=report["vllm"]["calls"],
        seconds=round(report["elapsed_ms"] / 1000, 2) if "elapsed_ms" in report else "—",
    )
    return " · ".join([overview, *counts])
