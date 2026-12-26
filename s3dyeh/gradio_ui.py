"""Optional local Gradio workbench for the Arabic document parser."""

import base64
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from html import escape
from pathlib import Path
from threading import Event
from typing import Any, Iterator

from . import DocumentParser, ParseResult, __version__, defaults
from .book import ParallelText, layout_items, normalize_for_search
from .formats import INPUTS, RAG_FORMATS, READER_FORMATS, download_extension
from .pdf import Formula, Image, Table
from .rag_markdown import SEPARATOR
from .resources import UI_LANGUAGE, catalog, message, ui
from .rtl import bidi_html
from .runtime import config_path, load_pdf_runtime, use_pdf_runtime
from .usage import summary as usage_summary
from .vision import RegionReader
from .vllm import KEY_ENV, MODEL, VLLM

_SESSION_LIFETIME_SECONDS = 3600
_UPLOAD_HEIGHT = 142
_QUERY_MIN_WIDTH = 80
_FIND_MIN_WIDTH = 66
_NAVIGATION_MIN_WIDTH = 72
_PAGE_MIN_WIDTH = 85
_SOURCE_LINES = 20
_MAX_SOURCE_LINES = 35
_DEFAULT_READER = object()
_HOSTED_MODELS = {
    "openai": MODEL,
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-latest",
    "ollama": "qwen2.5vl:7b",
    "local": "",
}

_FORMATS = {key: ui("format." + key) for key in READER_FORMATS}
_CSS = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
_WAITING = f'<div class="viewer-head"><h2 class="panel-title">{ui("ui.document_preview")}</h2><small>{ui("ui.waiting_for_a_file")}</small></div>'
_EMPTY = f'<div class="intro">\n<div class="illustration" aria-hidden="true"><span class="sheet back"></span>\n<span class="sheet"><i></i><i></i><i></i><i></i></span><span class="plot"><i></i><i></i><i></i><i></i></span></div>\n<h2>{ui("ui.upload_a_document_to_begin")}</h2>\n<p>{ui("ui.preview_hint")}.</p></div>'


def _summary(doc: ParseResult, name: str) -> str:
    counts = [
        (len(doc.pages), ui("ui.page")),
        (len(doc.tables), ui("ui.table")),
        (sum(im.role not in {"chart", "map"} for im in doc.images), ui("ui.image")),
        (len(doc.charts), ui("ui.chart")),
        (sum(im.role == "map" for im in doc.images), ui("ui.map")),
    ]
    metrics = ""
    if doc.usage:
        import json

        payload = escape(json.dumps(doc.usage, ensure_ascii=False, indent=2))
        overview = escape(usage_summary(doc.usage, UI_LANGUAGE))
        pending = sorted({d["source_page"] for d in doc.usage.get("details", []) if d.get("visual_review_required")})
        notice = escape(ui("ui.vllm_pending", pages=", ".join(map(str, pending)))) if pending else ""
        metrics = (
            f'<details><summary>{overview}</summary><p>{ui("ui.vllm_metrics")}</p><pre dir="ltr">{payload}</pre></details>'
            + (f'<p class="notice">{notice}</p>' if notice else "")
        )
    stats = "".join(f"<span><b>{n}</b>{label}</span>" for n, label in counts if n)
    return (
        f'<div class="viewer-head" id="summary"><strong dir="auto">{escape(name)}</strong>'
        f'<div class="counts">{stats}</div></div>{metrics}'
    )


def _visual_grid(title: str, rows: list[list[str]]) -> str:
    lines = []
    for heading in rows[0]:
        # The enclosing disclosure already labels the entire series as estimates.
        label = heading.removesuffix(f" ({catalog('ar')['evidence.estimate_bilingual']})")
        parts = "".join(f'<bdi dir="auto">{escape(part)}</bdi>' for part in label.split(" / "))
        lines.append(f'<th scope="col">{parts}</th>')
    lines = ["<thead><tr>" + "".join(lines) + "</tr></thead>"]
    for row in rows[1:]:
        lines.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>")
    return f'<details><summary>{title}</summary><div class="grid"><table>{"".join(lines)}</table></div></details>'


def _preview(doc: ParseResult, number: str) -> tuple[str, str]:
    page = next(p for p in doc.pages if str(p.page_idx + 1) == number)
    label = ui("ui.page_of", number=number, count=doc.total_pages)
    if page.printed_page and page.printed_page != int(number):
        label += f" · {ui('ui.printed_page')} {page.printed_page}"
    parts = [f'<div class="paper" dir="rtl"><div class="meta">{label}</div>']
    if page.status == "needs_ocr":
        parts.append(f'<p class="notice">{ui("ui.this_page_needs_ocr")}.</p>')
        primary = page.processing.get("nuqta_primary", {})
        if primary.get("status") == "needs_review" and not page.text.strip():
            reason = escape(str(primary.get("reading_status", "incomplete")))
            parts.append(f'<p class="notice">{ui("ui.nuqta_reading_failed")} ({reason}).</p>')
    elif page.status == "blank":
        parts.append(f"<p>{ui('ui.this_page_is_blank')}.</p>")
    if page.processing.get("visual_page_review", {}).get("required"):
        parts.append(f'<p class="notice">{ui("ui.visual_page_requires_review")}.</p>')
    for b in layout_items(page):
        if isinstance(b, ParallelText):
            parts.append(b.html())
        elif isinstance(b, Table):
            if b.requires_review and ":visual-panel:" in b.locator:
                parts.append(f'<p class="notice">{ui("ui.vision_extracted_table_awaiting_review")}.</p>')
            parts.append('<div class="grid">' + b.html() + "</div>")
        elif isinstance(b, (Image, Formula)) and b.data:
            mime = "jpeg" if b.data.startswith(b"\xff\xd8") else "png"
            data = base64.b64encode(b.data).decode("ascii")
            parts.append(f'<figure><img alt="{ui("ui.page_image")}" src="data:image/{mime};base64,{data}"></figure>')
            if isinstance(b, Image) and b.requires_review:
                parts.append(f'<p class="notice">{ui("ui.check_this_chart_against_the_source")}.</p>')
            if isinstance(b, Image) and b.visual_rows:
                parts.append(_visual_grid(ui("ui.show_extracted_data"), b.visual_rows))
            if isinstance(b, Image) and (estimates := b.estimated_rows):
                parts.append(_visual_grid(ui("ui.show_chart_estimates"), estimates))
            if b.text:
                parts.append(
                    f'<details><summary>{ui("ui.extracted_text")}</summary><p dir="auto">'
                    + bidi_html(b.text)
                    + "</p></details>"
                )
        else:
            tag = "h3" if b.role in {"doc_title", "paragraph_title"} else "p"
            parts.append(f'<{tag} dir="auto">{b.inline_html()}</{tag}>')
    parts.append(f'<div class="page-end">{ui("ui.page_end")} {number}</div></div>')
    return "".join(parts), page.markdown()


def _matches(doc: ParseResult, query: str) -> list[str]:
    key = normalize_for_search(query)
    return [str(p.page_idx + 1) for p in doc.pages if not query or (key and key in normalize_for_search(p.text))]


@dataclass(frozen=True)
class _ReviewItem:
    label: str
    locator: str
    reasons: tuple[str, ...]
    cell: tuple[int, int] | None = None
    value: str = ""
    has_cell_box: bool = False


def _review_items(doc: ParseResult) -> list[_ReviewItem]:
    evidence = doc.pre_ingest(
        extract_sentences=False, extract_table_facts=False, build_index=False, build_graph=False,
    )
    tables = {
        table["id"]: (table, ui("ui.review_table", page=table.get("source_page", table["page"]), table=index))
        for index, table in enumerate(evidence.tables, 1)
    }
    cells: dict[tuple[str, int, int], list[str]] = {}
    arithmetic_tables = set()
    for item in evidence.quality_report["statistical_review"]["cells"]:
        table_id = item["table_id"]
        arithmetic_tables.add(table_id)
        cells[table_id, item["row"], item["column"]] = [check["rule"] for check in item["checks"]]
    for table_id, (table, _) in tables.items():
        for row, column in table.get("ocrUnverifiedCells", []):
            if 0 <= row < len(table["cells"]) and 0 <= column < len(table["cells"][row]):
                cells.setdefault((table_id, row, column), []).append("unverified_ocr_cell")
    items = []
    for (table_id, row, column), reasons in cells.items():
        table, label = tables[table_id]
        items.append(_ReviewItem(
            f"{label} · {ui('ui.review_cell', row=row + 1, column=column + 1)}",
            table["locator"],
            tuple(dict.fromkeys(reasons)),
            (row, column),
            table["cells"][row][column],
            f"{row}:{column}" in table.get("valueBoxes", {}),
        ))
    for table_id, (table, label) in tables.items():
        if not table["requires_review"]:
            continue
        reasons = tuple(
            reason for reason in table["review_reasons"]
            if reason != "arithmetic_mismatch" or table_id not in arithmetic_tables
        )
        if reasons or table_id not in arithmetic_tables:
            items.append(_ReviewItem(label, table["locator"], reasons))
    return items


def _review_preview(doc: ParseResult, source: str | None, item: _ReviewItem) -> str:
    labels = catalog(UI_LANGUAGE)
    reasons = " · ".join(
        escape(labels.get(f"review.{code}", code.replace("_", " "))) for code in item.reasons
    )
    details = []
    if reasons:
        details.append(f'<p class="notice" dir="auto">{reasons}</p>')
    if item.cell is not None:
        details.append(f'<p>{ui("ui.extracted_text")} <bdi>{escape(item.value)}</bdi></p>')
    cell = item.cell if item.has_cell_box else None
    try:
        image = doc.crop(source, item.locator, cell=cell) if source else b""
    except (OSError, RuntimeError, ValueError):
        image = b""
    if image:
        caption = ui("ui.review_source_cell" if cell else "ui.review_source_table")
        data = base64.b64encode(image).decode("ascii")
        source_html = f'<figure><figcaption>{caption}</figcaption><img alt="{caption}" src="data:image/png;base64,{data}"></figure>'
    else:
        source_html = f'<p>{ui("ui.review_source_unavailable")}</p>'
    return (
        f'<div class="paper"><h3>{escape(item.label)}</h3>'
        f'<div class="review-comparison"><div>{"".join(details)}</div>{source_html}</div></div>'
    )


def _export(
    doc: ParseResult, fmt: str, folder: Path, separator: str = SEPARATOR, detailed: bool = True, title: str = ""
) -> str:
    if fmt not in _FORMATS and fmt != "rag_md_review":
        raise ValueError(message("error.unsupported_format"))
    options = {}
    if fmt in RAG_FORMATS:
        options = {"separator": separator, "detailed": detailed, "source_name": title}
    data = doc.render(fmt, **options)
    if not isinstance(data, (bytes, str)):
        data = json.dumps(data, ensure_ascii=False, indent=2)
    ext = download_extension(fmt)
    target = folder / ("s3dyeh-pdf." + ext)
    target.write_bytes(data.encode() if isinstance(data, str) else data)
    return str(target)


def _gradio_config(config: Path | None) -> Path | None:
    """Resolve the UI's model settings once, before work moves to a worker thread."""
    selected = config or config_path()
    if selected is not None:
        return selected.resolve()
    # Resolve relative to the checkout, never to a document or the launch directory.
    root = Path(__file__).resolve().parents[1]
    local = root / "config" / "pdf-parsers.json"
    if local.is_file():
        return local
    return None


def _checkout_env() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    # Never search the launch directory, upload directory or site-packages for credentials.
    return root / ".env" if (root / "pyproject.toml").is_file() else None


def _local_reader(env_file: Path | None, enabled: bool | None, config: Path | None = None) -> VLLM | None:
    """A fresh reader for each local Gradio job. Never modify the process environment."""
    if enabled is False:
        return None
    with use_pdf_runtime(config):
        runtime = load_pdf_runtime()
    if enabled is True and not runtime.key_env:
        return runtime.model_reader()
    key_env = runtime.key_env or "OPENAI_API_KEY"
    key = ""
    if env_file and env_file.is_file():
        from dotenv import dotenv_values

        values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        key = (values.get(key_env) or "").strip()
    if enabled is True and not key:
        # Preserve explicit opt-in via --config and an environment variable.
        key = os.environ.get(key_env, "").strip()
    if not key:
        return None
    return runtime.model_reader(api_key=key, page_context=True if enabled is None else None)


def create_ui(
    config: Path | None = None, book: Path | list[Path] | None = None, *,
    hosted: bool = False, vllm: RegionReader | None | object = _DEFAULT_READER,
) -> Any:
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(message("error.gradio_dependency")) from exc
    books = book if isinstance(book, list) else [book] if book else []
    if any(not path.is_file() for path in books):
        raise ValueError(message("error.missing_saved_book"))
    config = _gradio_config(config)
    # An embedding consumer owns its reader, including an explicit None.
    standalone = not hosted and vllm is _DEFAULT_READER
    env_file = _checkout_env() if standalone else None
    enabled = None
    if standalone and config and config.is_file():
        with use_pdf_runtime(config):
            runtime = load_pdf_runtime()
        if runtime.vllm_configured:
            enabled = runtime.vllm_enabled
    managed = hosted and vllm is _DEFAULT_READER
    provider_field = model_field = None
    with use_pdf_runtime(config):
        hosted_runtime = load_pdf_runtime() if managed else None
    default_provider = (
        hosted_runtime.vllm_provider if hosted_runtime and hosted_runtime.vllm_enabled
        and hosted_runtime.vllm_provider in _HOSTED_MODELS else "local"
    )

    def default_model(provider: str) -> str:
        if hosted_runtime and provider == hosted_runtime.vllm_provider:
            return hosted_runtime.vllm_model
        return _HOSTED_MODELS.get(provider, "")

    def hosted_reader(provider: str, model: str) -> VLLM | None:
        if provider == "local" or not hosted_runtime or not hosted_runtime.vllm_enabled:
            return None
        if provider not in _HOSTED_MODELS or not isinstance(model, str) or not model.strip():
            raise ValueError("Invalid VLLM provider or model")
        same_provider = provider == hosted_runtime.vllm_provider
        api_base = hosted_runtime.vllm_api_base if same_provider else None
        if provider == "ollama":
            api_base = api_base or os.environ.get("S3DYEH_OLLAMA_API_BASE")
            if not api_base:
                return None
        key_env = hosted_runtime.key_env if same_provider else KEY_ENV.get(provider)
        if key_env and not os.environ.get(key_env, "").strip():
            return None
        return VLLM(provider=provider, model=model, api_base=api_base, api_key_env=key_env,
                    timeout=hosted_runtime.vllm_timeout, page_context=hosted_runtime.vllm_page_context)

    def hosted_review_mode(provider: str, model: str) -> str:
        if provider == "local" or not hosted_runtime or not hosted_runtime.vllm_enabled:
            return ui("ui.vllm_local_only")
        try:
            reader = hosted_reader(provider, model)
        except ValueError:
            reader = None
        if not reader:
            return ui("ui.vllm_unavailable")
        return ui("ui.vllm_available" if reader.page_context else "ui.vllm_regions")

    def review_mode() -> str:
        return ui("ui.vllm_available") if _local_reader(env_file, enabled, config) else ui("ui.vllm_local_only")

    parser = DocumentParser(config=config, **({"vllm": vllm or False} if vllm is not _DEFAULT_READER else {}))
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s3dyeh-gradio")

    @lru_cache(maxsize=1)
    def cached(index: int) -> ParseResult:
        if not 0 <= index < len(books):
            raise gr.Error(f"{ui('ui.no_saved_book')}.")
        return ParseResult.from_zip(books[index].read_bytes())

    def verified_copy(source: Path) -> ParseResult | None:
        """Reuse an explicitly supplied, completely audited copy of identical bytes."""
        if not books or not source.is_file():
            return None
        with source.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        for index in range(len(books)):
            doc = cached(index)
            if (doc.document_id != identity or len(doc.pages) != doc.total_pages
                    or not any(p.processing.get("statistical_audit") for p in doc.pages)
                    or any(r.get("requires_review") for r in doc.vision_reviews)):
                continue
            evidence = doc.render("pre_ingestion_clean")
            if evidence["document"].get("audited_cells") != len(evidence["table_facts"]):
                continue
            if any(item.get("requires_review") for kind in ("tables", "figures")
                   for item in evidence["visual_evidence_audit"][kind]):
                continue
            return replace(doc, file_name=source.name, file_size_bytes=size)
        return None

    def show(doc: ParseResult, name: str) -> tuple:
        if not doc.pages:
            raise gr.Error(f"{ui('ui.no_pages_found')}.")
        numbers = _matches(doc, "")
        preview, raw = _preview(doc, numbers[0])
        summary = _summary(doc, name)
        return (
            doc,
            summary,
            gr.Dropdown(choices=numbers, value=numbers[0], interactive=True),
            preview,
            raw,
            "",
            numbers,
            None,
        )

    def controls(busy: bool, ready: bool) -> dict:
        changes = {c: gr.update(interactive=not busy) for c in [upload, run, pages, auto]}
        if managed:
            changes.update({c: gr.update(interactive=not busy) for c in (provider_field, model_field)})
        changes.update({c: gr.update(interactive=ready) for c in [find, query, prev, nxt, save, review_button]})
        changes[cancel] = gr.update(visible=busy)
        if demo is not None:
            changes[demo] = gr.update(interactive=not busy)
        return changes

    def reset_review(source: Path | None = None) -> dict:
        return {
            review_source: str(source) if source is not None else None,
            review_items: [],
            review_choice: gr.update(choices=[], value=None, interactive=False),
            review_panel: "",
        }

    def empty(message: str = "", busy: bool = False) -> dict:
        return {
            **controls(busy, False),
            **reset_review(),
            title: "",
            state: None,
            choices: [],
            number: gr.Dropdown(choices=[], value=None, interactive=False),
            summary: _WAITING if not message else "",
            status: message,
            preview: "",
            raw: "",
            output: None,
            query: gr.update(value="", interactive=False),
            active: None,
        }

    def ready(doc: ParseResult, name: str, source: Path | None = None) -> dict:
        values = dict(zip(targets, show(doc, name), strict=True))
        return {
            **controls(False, True),
            **reset_review(source),
            title: name,
            **values,
            query: gr.update(value="", interactive=True),
            status: "",
            active: None,
        }

    def extract(
        path: str | None, pages: str, automatic: bool, evt: gr.EventData,
        *, provider: str | None = None, model_id: str | None = None,
    ) -> Iterator[dict]:
        if not path:
            yield empty(f'<div class="status error">{ui("ui.choose_a_file_first")}.</div>')
            return
        source = Path(path)
        name = escape(source.name)
        if evt.target is upload and not automatic:
            yield empty(
                f'<div class="status">{ui("ui.uploaded")} <bdi>{name}</bdi> · {ui("ui.select_extract_content_to_begin")}.</div>'
            )
            return
        reader = _local_reader(env_file, enabled, config) if standalone else None
        if managed:
            try:
                reader = hosted_reader(provider, model_id) or False
            except (ValueError, TypeError):
                yield empty(f'<div class="status error">{ui("ui.vllm_unavailable")}</div>')
                return
        if standalone and enabled is True and reader is None:
            yield empty(f'<div class="status error">{ui("error.vllm_api_key")}.</div>')
            return
        stop = Event()
        counts = (0, 0)
        vision_counts = (0, 0)
        ocr_counts = (0, 0)
        reused = False

        def update(done: int, total: int) -> None:
            nonlocal counts
            if stop.is_set():
                raise CancelledError()
            counts = done, total

        def update_vision(done: int, total: int) -> None:
            nonlocal vision_counts
            if stop.is_set():
                raise CancelledError()
            vision_counts = done, total

        def update_ocr(page: int, characters: int) -> None:
            nonlocal ocr_counts
            if stop.is_set():
                raise CancelledError()
            ocr_counts = page, characters

        def process() -> ParseResult:
            nonlocal reused
            if stop.is_set():
                raise CancelledError()
            if not pages.strip() and (copy := verified_copy(source)) is not None:
                reused = True
                return copy
            return parser.parse(
                source,
                page_range=pages.strip().replace("،", ","),
                tier=defaults.DEFAULT_TIER,
                ocr_mode="auto",
                split_long_pages=False,
                preserve_styles=True,
                on_progress=update,
                on_vision_progress=update_vision,
                on_ocr_progress=update_ocr,
                **({"vllm": reader} if reader is not None else {}),
            )

        initial = empty(
            f'<div class="status">{ui("ui.uploaded")} <bdi>{name}</bdi> · {ui("ui.preparing")}…</div>', busy=True
        )
        initial[active] = stop
        yield initial
        start = time.monotonic()
        task = worker.submit(process)
        try:
            while not task.done():
                if stop.is_set():
                    task.cancel()
                    raise CancelledError()
                done, total = counts
                label = ui("ui.waiting_for_the_previous_request") if not task.running() else ui("ui.opening_document")
                if total:
                    label = ui("ui.progress", current=done, count=total) if done < total else ui("ui.preparing_result")
                if vision_counts[1]:
                    done, total = vision_counts
                    label = ui("ui.vllm_review_progress", current=done, count=total)
                if ocr_counts[0]:
                    label = ui("ui.nuqta_progress", page=ocr_counts[0], characters=ocr_counts[1])
                elapsed = int(time.monotonic() - start)
                bar = f'value="{done}" max="{total}"' if total else ""
                yield {
                    status: f'<div class="status" role="status"><bdi>{name}</bdi> · {label} · {elapsed} {ui("ui.seconds_short")}<progress {bar}></progress></div>'
                }
                stop.wait(defaults.UI_PROGRESS_SECONDS)
            doc = task.result()
            if stop.is_set():
                raise CancelledError()
            result = ready(doc, source.name, source)
            unread = [p for p in doc.pages if not p.text.strip() and p.processing.get("nuqta_primary", {}).get("status") == "needs_review"]
            if unread:
                detail = ui("ui.nuqta_incomplete_pages", count=len(unread), total=len(doc.pages))
                result[status] = f'<div class="status error" role="alert">{escape(detail)}</div>'
            elif reused:
                result[status] = f'<div class="status">{escape(ui("ui.reused_verified_copy"))}</div>'
            elif standalone or managed or isinstance(vllm, VLLM):
                stats = doc.usage.get("vllm", {})
                if stats.get("calls"):
                    detail = ui("ui.vllm_calls", count=stats["calls"], failed=stats["failed_calls"],
                                pages=", ".join(map(str, stats["pages"])))
                elif managed:
                    detail = hosted_review_mode(provider, model_id)
                    if reader:
                        detail = ui("ui.vllm_no_calls")
                elif reader or isinstance(vllm, VLLM):
                    detail = ui("ui.vllm_no_calls")
                else:
                    detail = ui("ui.vllm_local_only")
                result[status] = f'<div class="status">{escape(detail)}</div>'
            yield result
        except CancelledError:
            yield empty(f'<div class="status">{ui("ui.request_cancelled_you_can_run_extraction")}.</div>')
        except Exception as exc:
            yield empty(
                f'<div class="status error" role="alert">{ui("ui.could_not_read_file")}. {escape(str(exc))}</div>'
            )
        finally:
            stop.set()
            task.cancel()

    def hosted_extract(
        path: str | None, pages: str, automatic: bool, provider: str, model_id: str, evt: gr.EventData,
    ) -> Iterator[dict]:
        yield from extract(path, pages, automatic, evt, provider=provider, model_id=model_id)

    def cancel_job(stop: Event | None) -> None:
        if stop is not None:
            stop.set()

    def open_book(index: int = 0) -> dict:
        try:
            return ready(cached(index), books[index].stem)
        except Exception as exc:
            raise gr.Error(f"{ui('ui.could_not_open_saved_copy')}. {exc}") from exc

    def search(doc: ParseResult | None, query: str) -> tuple:
        if doc is None:
            raise gr.Error(f"{ui('ui.open_a_document_first')}.")
        numbers = _matches(doc, query)
        if not numbers:
            return (
                gr.Dropdown(choices=[], value=None),
                f'<div class="intro">{ui("ui.no_results_clear_the_search_to")}.</div>',
                "",
                [],
            )
        return gr.Dropdown(choices=numbers, value=numbers[0], interactive=True), *_preview(doc, numbers[0]), numbers

    def navigate(doc: ParseResult | None, number: str, choices: list[str], delta: int) -> tuple:
        if not doc or not choices or number not in choices:
            raise gr.Error(f"{ui('ui.select_a_page_from_the_results')}.")
        current = choices[max(0, min(len(choices) - 1, choices.index(number) + delta))]
        return current, *_preview(doc, current)

    def inspect(doc: ParseResult | None, source: str | None) -> tuple:
        if doc is None or not (items := _review_items(doc)):
            return [], gr.update(choices=[], value=None, interactive=False), f'<p>{ui("ui.review_empty")}</p>'
        options = [(item.label, str(i)) for i, item in enumerate(items)]
        return items, gr.update(choices=options, value="0", interactive=True), _review_preview(doc, source, items[0])

    def select_review(doc: ParseResult | None, source: str | None, items: list[_ReviewItem], index: int | None) -> str:
        if doc is None or index is None or not 0 <= index < len(items):
            return ""
        return _review_preview(doc, source, items[index])

    def download(
        doc: ParseResult | None, fmt: str, separator: str = SEPARATOR, detailed: bool = False, title: str = ""
    ) -> str:
        if doc is None:
            raise gr.Error(f"{ui('ui.open_a_document_first')}.")
        try:
            folder = Path(tempfile.mkdtemp(prefix="s3dyeh-", dir=app.GRADIO_CACHE))
            return _export(doc, fmt, folder, separator, detailed, title)
        except Exception as exc:
            raise gr.Error(f"{ui('ui.export_failed')}. {exc}") from exc

    with gr.Blocks(
        title=ui("ui.reader_title"),
        fill_width=True,
        analytics_enabled=False,
        delete_cache=(defaults.UI_CACHE_CLEANUP_SECONDS, defaults.UI_CACHE_RETENTION_SECONDS),
    ) as app:
        state = gr.State(None, time_to_live=_SESSION_LIFETIME_SECONDS)
        review_source = gr.State(None, time_to_live=_SESSION_LIFETIME_SECONDS)
        review_items = gr.State([], time_to_live=_SESSION_LIFETIME_SECONDS)
        choices = gr.State([])
        active = gr.State(None)
        gr.HTML(
            f"""<header id="topbar" lang="{UI_LANGUAGE}">
            <div id="brand" dir="ltr"><span class="mark" aria-hidden="true"></span>
            <span>S3dyeh <em>PDF</em></span></div>
            <h1>{ui("ui.document_reader")}</h1>
            <span class="local">{ui("ui.server_processing") if hosted else ui("ui.automatic_processing")}</span>
            <span class="version" dir="ltr">v{escape(__version__)}</span></header>""",
            elem_id="mast",
        )
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="sidebar", min_width=0):
                with gr.Column(elem_id="setup", min_width=0):
                    gr.HTML(f'<h2 class="panel-title">{ui("ui.document_setup")}</h2>')
                    if managed:
                        mode = gr.HTML(hosted_review_mode(default_provider, default_model(default_provider)), elem_id="vllm-mode")
                        provider_field = gr.Dropdown(
                            [("OpenAI", "openai"), ("Gemini", "gemini"), ("Anthropic", "anthropic"),
                             ("Ollama", "ollama"), (ui("ui.vllm_local_only"), "local")],
                            value=default_provider, label=ui("ui.vllm_provider"), elem_id="vllm-provider",
                        )
                        model_field = gr.Textbox(value=default_model(default_provider), label=ui("ui.vllm_model"),
                                                 elem_id="vllm-model")
                        provider_field.change(
                            lambda p: (default_model(p), hosted_review_mode(p, default_model(p))),
                            provider_field, [model_field, mode], queue=False, api_visibility="private",
                        )
                        model_field.change(hosted_review_mode, [provider_field, model_field], mode,
                                           queue=False, api_visibility="private")
                    elif standalone:
                        mode = gr.HTML(review_mode(), elem_id="vllm-mode")
                    upload = gr.File(
                        label=ui("ui.upload_document"),
                        show_label=False,
                        height=_UPLOAD_HEIGHT,
                        file_types=["." + s for s in sorted(INPUTS)],
                        type="filepath",
                        elem_id="upload",
                    )
                    auto = gr.Checkbox(label=ui("ui.extract_on_upload"), value=True, elem_id="auto")
                    pages = gr.Textbox(
                        label=ui("ui.page_range"),
                        placeholder=ui("ui.page_range_example"),
                        info=f"{ui('ui.leave_empty_to_extract_all_pages')}.",
                        elem_id="range",
                    )
                    run = gr.Button(ui("ui.extract_content"), variant="primary", elem_id="run")
                    if standalone:
                        gr.on(
                            triggers=[app.load, upload.upload, run.click], fn=review_mode, outputs=mode,
                            queue=False, api_visibility="private", show_progress="hidden",
                        )
                    cancel = gr.Button(ui("ui.cancel_extraction"), visible=False, elem_id="cancel")
                    selector = (
                        gr.Dropdown(
                            [(p.stem, i) for i, p in enumerate(books)],
                            value=0,
                            label=ui("ui.saved_books"),
                            elem_id="books",
                        )
                        if len(books) > 1
                        else None
                    )
                    demo = (
                        gr.Button(
                            ui("ui.open_saved_book") + (" · " + books[0].stem if len(books) == 1 else ""),
                            elem_id="saved",
                        )
                        if books
                        else None
                    )
                with gr.Column(elem_id="exports", min_width=0):
                    gr.HTML(f'<h2 class="panel-title">{ui("ui.export_result")}</h2>')
                    fmt = gr.Dropdown(
                        [(label, k) for k, label in _FORMATS.items()],
                        value="zip",
                        label=ui("ui.export_format"),
                        elem_id="format",
                        filterable=False,
                    )
                    with gr.Column(visible=False, min_width=0, elem_id="rag-options") as rag_options:
                        separator = gr.Textbox(
                            label=ui("ui.chunk_separator"),
                            value=SEPARATOR,
                            max_lines=1,
                            info=f"{ui('ui.delimiter_hint')}.",
                            elem_id="rag-separator",
                        )
                        # Keep the fifth position for existing clients. The UI
                        # now supplies the basename for publication citations.
                        title = gr.Textbox(value="", visible=False, label="title")
                        detailed = gr.Checkbox(label=ui("ui.comparison_appendix"), value=False)
                    save = gr.Button(ui("ui.prepare_download"), interactive=False, elem_id="save")
                    output = gr.File(
                        label=ui("ui.download_result"), interactive=False, elem_id="download", show_label=False
                    )
            with gr.Column(elem_id="viewer", min_width=0):
                summary = gr.HTML(_WAITING, elem_id="doc-info")
                status = gr.HTML("", elem_id="job-status")
                gr.HTML(_EMPTY, elem_id="intro")
                with gr.Column(elem_id="results", min_width=0):
                    with gr.Row(elem_id="toolbar"):
                        with gr.Row(elem_id="search-row", scale=2):
                            query = gr.Textbox(
                                interactive=False,
                                label=ui("ui.search_document"),
                                show_label=False,
                                placeholder=f"{ui('ui.search_placeholder')}…",
                                scale=5,
                                container=False,
                                min_width=_QUERY_MIN_WIDTH,
                                elem_id="query",
                                rtl=UI_LANGUAGE == "ar",
                            )
                            find = gr.Button(ui("ui.search"), min_width=_FIND_MIN_WIDTH, scale=0, interactive=False, elem_id="find")
                        with gr.Row(elem_id="nav-row", scale=1):
                            prev = gr.Button(ui("ui.previous"), min_width=_NAVIGATION_MIN_WIDTH, interactive=False, elem_id="prev")
                            number = gr.Dropdown(
                                [],
                                value=None,
                                label=ui("ui.page_number"),
                                show_label=False,
                                container=False,
                                interactive=False,
                                scale=1,
                                min_width=_PAGE_MIN_WIDTH,
                                elem_id="page",
                            )
                            nxt = gr.Button(ui("ui.next"), min_width=_NAVIGATION_MIN_WIDTH, interactive=False, elem_id="next")
                    with gr.Tab(ui("ui.page_preview")):
                        preview = gr.HTML("", elem_id="reader")
                    with gr.Tab(f"{ui('ui.text_and')} {ui('ui.markdown')}"):
                        raw = gr.Textbox(
                            lines=_SOURCE_LINES, max_lines=_MAX_SOURCE_LINES, interactive=False, show_label=False, buttons=["copy"], elem_id="raw"
                        )
                    with gr.Tab(ui("ui.review_tab")):
                        review_button = gr.Button(ui("ui.review_load"), interactive=False, elem_id="review-load")
                        review_choice = gr.Dropdown(
                            label=ui("ui.review_tab"), choices=[], type="index", interactive=False, show_label=False,
                        )
                        review_panel = gr.HTML("", elem_id="review-panel")
        targets = [state, summary, number, preview, raw, query, choices, output]
        outputs = [
            *targets,
            status,
            upload,
            run,
            pages,
            auto,
            cancel,
            find,
            prev,
            nxt,
            save,
            active,
            title,
        ]
        if demo is not None:
            outputs.append(demo)
        if managed:
            outputs.extend([provider_field, model_field])
        outputs.extend([review_source, review_items, review_choice, review_panel, review_button])
        gr.on(
            triggers=[upload.upload, run.click],
            fn=hosted_extract if managed else extract,
            inputs=[upload, pages, auto, provider_field, model_field] if managed else [upload, pages, auto],
            outputs=outputs,
            show_progress="hidden",
            concurrency_limit=None,
            api_name="extract",
        )
        upload.clear(lambda: empty(), [], outputs, queue=False, show_progress="hidden")
        cancel.click(cancel_job, active, [], queue=False, show_progress="hidden")
        if demo:
            demo.click(
                open_book,
                [selector] if selector is not None else [],
                outputs,
                api_name="open_book",
                show_progress_on=[preview],
            )
        for event in [find.click, query.submit]:
            event(search, [state, query], [number, preview, raw, choices], show_progress="hidden")
        number.input(
            lambda d, n, c: navigate(d, n, c, 0),
            [state, number, choices],
            [number, preview, raw],
            show_progress="hidden",
        )
        prev.click(
            lambda d, n, c: navigate(d, n, c, -1),
            [state, number, choices],
            [number, preview, raw],
            show_progress="hidden",
        )
        nxt.click(
            lambda d, n, c: navigate(d, n, c, 1),
            [state, number, choices],
            [number, preview, raw],
            show_progress="hidden",
        )
        review_button.click(inspect, [state, review_source], [review_items, review_choice, review_panel], api_name=False)
        review_choice.input(select_review, [state, review_source, review_items, review_choice], review_panel, api_name=False)
        save.click(download, [state, fmt, separator, detailed, title], output, api_name="export_file")
        fmt.input(
            lambda value: (gr.update(visible=value == "rag_md"), None),
            [fmt],
            [rag_options, output],
            show_progress="hidden",
        )
        for control in (separator, detailed):
            control.input(lambda: None, [], output, show_progress="hidden", queue=False)
    return app


def launch(
    port: int | None = defaults.UI_PORT, config: Path | None = None, book: Path | list[Path] | None = None, *,
    vllm: RegionReader | None | object = _DEFAULT_READER,
) -> None:
    app = create_ui(config, book, **({"vllm": vllm} if vllm is not _DEFAULT_READER else {}))
    import gradio as gr

    Path(app.GRADIO_CACHE).mkdir(parents=True, exist_ok=True)
    env_file = _checkout_env()
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        blocked_paths=[str(env_file)] if env_file else [],
        footer_links=[],
        css=_CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate",
            font=["Segoe UI", "Dubai", "Tahoma", "Arial", "sans-serif"],
            font_mono=["Consolas", "monospace"],
        ),
    )
