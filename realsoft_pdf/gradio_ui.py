"""Optional local Gradio workbench for the Arabic document parser."""

import base64
import json
import os
import tempfile
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import lru_cache
from html import escape
from pathlib import Path
from threading import Event
from typing import Any, Iterator

from . import DocumentParser, ParseResult, __version__
from .book import ParallelText, layout_items, normalize_for_search
from .documents import FORMATS
from .library import INPUTS
from .pdf import Formula, Image, Table
from .rag_markdown import SEPARATOR
from .rtl import bidi_html
from .runtime import config_path, diagnostics

_FORMATS = {
    "zip": "النتيجة الكاملة · ZIP",
    "html": "كتاب مستقل · HTML",
    "docx": "Word · DOCX",
    "epub": "كتاب إلكتروني · EPUB",
    "markdown": "Markdown",
    "rag_md": "Markdown تفصيلي للبحث · RAG MD",
    "rag_md_review": "RAG MD مع ملحق القيم غير المتحقّق منها للمراجعة",
    "pre_ingestion": "أدلة قبل الإدخال · JSON",
    "structured_content": "بيانات منظّمة · JSON",
    "pdf": "PDF معاد التنسيق",
    "latex_zip": "LaTeX · ZIP",
}
_CSS = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
_WAITING = """<div class="viewer-head"><h2 class="panel-title">معاينة المستند</h2><small>بانتظار ملف</small></div>"""
_EMPTY = """<div class="intro">
<div class="illustration" aria-hidden="true"><span class="sheet back"></span>
<span class="sheet"><i></i><i></i><i></i><i></i></span><span class="plot"><i></i><i></i><i></i><i></i></span></div>
<h2>ابدأ برفع مستند</h2>
<p>ستظهر الصفحات هنا لتتصفّح النصوص والجداول والرسوم وتبحث في محتواها.</p></div>"""


def _summary(doc: ParseResult, name: str) -> str:
    counts = [
        (len(doc.pages), "صفحة"),
        (len(doc.tables), "جدول"),
        (sum(im.role not in {"chart", "map"} for im in doc.images), "صورة"),
        (len(doc.charts), "رسم بياني"),
        (sum(im.role == "map" for im in doc.images), "خريطة"),
    ]
    stats = "".join(f"<span><b>{n}</b>{label}</span>" for n, label in counts if n)
    return (
        f'<div class="viewer-head" id="summary"><strong dir="auto">{escape(name)}</strong>'
        f'<div class="counts">{stats}</div></div>'
    )


def _visual_grid(title: str, rows: list[list[str]]) -> str:
    lines = []
    for heading in rows[0]:
        # The enclosing disclosure already labels the entire series as estimates.
        label = heading.removesuffix(" (تقديري / estimate)")
        parts = "".join(f'<bdi dir="auto">{escape(part)}</bdi>' for part in label.split(" / "))
        lines.append(f'<th scope="col">{parts}</th>')
    lines = ["<thead><tr>" + "".join(lines) + "</tr></thead>"]
    for row in rows[1:]:
        lines.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>")
    return f'<details><summary>{title}</summary><div class="grid"><table>{"".join(lines)}</table></div></details>'


def _preview(doc: ParseResult, number: str) -> tuple[str, str]:
    page = next(p for p in doc.pages if str(p.page_idx + 1) == number)
    label = f"صفحة {number} من {doc.total_pages}"
    if page.printed_page and page.printed_page != int(number):
        label += f" · الرقم المطبوع {page.printed_page}"
    parts = [f'<div class="paper" dir="rtl"><div class="meta">{label}</div>']
    if page.status == "needs_ocr":
        parts.append('<p class="notice">تحتاج الصفحة إلى قراءة بصرية.</p>')
    elif page.status == "blank":
        parts.append("<p>هذه الصفحة فارغة.</p>")
    for b in layout_items(page):
        if isinstance(b, ParallelText):
            parts.append(b.html())
        elif isinstance(b, Table):
            parts.append('<div class="grid">' + b.html() + "</div>")
        elif isinstance(b, (Image, Formula)) and b.data:
            mime = "jpeg" if b.data.startswith(b"\xff\xd8") else "png"
            data = base64.b64encode(b.data).decode("ascii")
            parts.append(f'<figure><img alt="صورة الصفحة" src="data:image/{mime};base64,{data}"></figure>')
            if isinstance(b, Image) and b.requires_review:
                parts.append('<p class="notice">راجع أرقام هذا الرسم مع الصورة الأصلية.</p>')
            if isinstance(b, Image) and b.visual_rows:
                parts.append(_visual_grid("عرض البيانات المستخرجة", b.visual_rows))
            if isinstance(b, Image) and (estimates := b.estimated_rows):
                parts.append(_visual_grid("عرض القيم التقديرية من الرسم", estimates))
            if b.text:
                parts.append(
                    '<details><summary>النص المستخرج</summary><p dir="auto">' + bidi_html(b.text) + "</p></details>"
                )
        else:
            tag = "h3" if b.role in {"doc_title", "paragraph_title"} else "p"
            parts.append(f'<{tag} dir="auto">{b.inline_html()}</{tag}>')
    parts.append(f'<div class="page-end">نهاية الصفحة {number}</div></div>')
    return "".join(parts), page.markdown()


def _matches(doc: ParseResult, query: str) -> list[str]:
    key = normalize_for_search(query)
    return [str(p.page_idx + 1) for p in doc.pages if not query or (key and key in normalize_for_search(p.text))]


def _export(
    doc: ParseResult, fmt: str, folder: Path, separator: str = SEPARATOR, detailed: bool = True, title: str = ""
) -> str:
    if fmt not in _FORMATS:
        raise ValueError("Unsupported format")
    options = {"separator": separator, "detailed": detailed, "title": title} if fmt in {"rag_md", "rag_md_review"} else {}
    data = doc.render(fmt, **options)
    if not isinstance(data, (bytes, str)):
        data = json.dumps(data, ensure_ascii=False, indent=2)
    ext = {
        "markdown": "md",
        "rag_md": "rag.md",
        "rag_md_review": "rag.review.md",
        "structured_content": "json",
        "pre_ingestion": "pre_ingestion.json",
        "latex_zip": "tex.zip",
    }.get(fmt, fmt)
    target = folder / ("realsoft." + ext)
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
    if root.name == "RealKnowledgeHub-PDF":
        shared = root.parent / "RealKnowledgeHub-FastAPI" / "config" / "pdf-parsers.json"
        if shared.is_file():
            return shared
    return None


def create_ui(config: Path | None = None, book: Path | list[Path] | None = None, *, hosted: bool = False) -> Any:
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install realsoft-pdf[gradio] to run the workbench") from exc
    books = book if isinstance(book, list) else [book] if book else []
    if any(not path.is_file() for path in books):
        raise ValueError("Missing saved book")
    config = _gradio_config(config)
    resources = diagnostics(config)
    parser = DocumentParser(config=config)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="realsoft-gradio")

    @lru_cache(maxsize=1)
    def cached(index: int) -> ParseResult:
        if not 0 <= index < len(books):
            raise gr.Error("لا يوجد كتاب محفوظ.")
        return ParseResult.from_zip(books[index].read_bytes())

    def show(doc: ParseResult, name: str) -> tuple:
        if not doc.pages:
            raise gr.Error("لم يتم العثور على صفحات.")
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
        changes.update({c: gr.update(interactive=ready) for c in [find, query, prev, nxt, save]})
        changes[cancel] = gr.update(visible=busy)
        if demo is not None:
            changes[demo] = gr.update(interactive=not busy)
        return changes

    def empty(message: str = "", busy: bool = False) -> dict:
        return {
            **controls(busy, False),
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

    def ready(doc: ParseResult, name: str) -> dict:
        values = dict(zip(targets, show(doc, name), strict=True))
        return {
            **controls(False, True),
            **values,
            query: gr.update(value="", interactive=True),
            status: "",
            active: None,
        }

    def extract(path: str | None, pages: str, automatic: bool, evt: gr.EventData) -> Iterator[dict]:
        if not path:
            yield empty('<div class="status error">اختر ملفًا أولًا.</div>')
            return
        source = Path(path)
        name = escape(source.name)
        if evt.target is upload and not automatic:
            yield empty(f'<div class="status">تم رفع <bdi>{name}</bdi> · اضغط على استخراج المحتوى للبدء.</div>')
            return
        stop = Event()
        counts = (0, 0)

        def update(done: int, total: int) -> None:
            nonlocal counts
            if stop.is_set():
                raise CancelledError()
            counts = done, total

        def process() -> ParseResult:
            if stop.is_set():
                raise CancelledError()
            if source.suffix.lower().lstrip(".") not in FORMATS and not resources["layout_files"]:
                raise ValueError("يتطلب تحليل التخطيط توفر الملفين layout.onnx وlayout.yml في مجلد النماذج.")
            return parser.parse(
                source,
                page_range=pages.strip().replace("،", ","),
                tier="basic",
                layout_pages="all",
                ocr_mode="auto",
                split_long_pages=False,
                preserve_styles=True,
                on_progress=update,
            )

        initial = empty(f'<div class="status">تم رفع <bdi>{name}</bdi> · جارٍ التحضير…</div>', busy=True)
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
                label = "بانتظار انتهاء الطلب السابق" if not task.running() else "جارٍ فتح المستند"
                if total:
                    label = f"تمت معالجة {done} من {total} صفحة" if done < total else "جارٍ تجهيز النتيجة"
                elapsed = int(time.monotonic() - start)
                bar = f'value="{done}" max="{total}"' if total else ""
                yield {
                    status: f'<div class="status" role="status"><bdi>{name}</bdi> · {label} · {elapsed} ث<progress {bar}></progress></div>'
                }
                stop.wait(0.8)
            doc = task.result()
            if stop.is_set():
                raise CancelledError()
            yield ready(doc, source.name)
        except CancelledError:
            yield empty('<div class="status">تم إلغاء الطلب. يمكنك إعادة الاستخراج.</div>')
        except Exception as exc:
            yield empty(f'<div class="status error" role="alert">تعذّرت قراءة الملف. {escape(str(exc))}</div>')
        finally:
            stop.set()
            task.cancel()

    def cancel_job(stop: Event | None) -> None:
        if stop is not None:
            stop.set()

    def open_book(index: int = 0) -> dict:
        try:
            return ready(cached(index), books[index].stem)
        except Exception as exc:
            raise gr.Error(f"تعذر فتح النسخة المحفوظة. {exc}") from exc

    def search(doc: ParseResult | None, query: str) -> tuple:
        if doc is None:
            raise gr.Error("افتح مستندًا أولًا.")
        numbers = _matches(doc, query)
        if not numbers:
            return (
                gr.Dropdown(choices=[], value=None),
                '<div class="intro">لا توجد نتائج. امسح العبارة وابحث مجددًا لعرض كل الصفحات.</div>',
                "",
                [],
            )
        return gr.Dropdown(choices=numbers, value=numbers[0], interactive=True), *_preview(doc, numbers[0]), numbers

    def navigate(doc: ParseResult | None, number: str, choices: list[str], delta: int) -> tuple:
        if not doc or not choices or number not in choices:
            raise gr.Error("اختر صفحة من نتائج المستند.")
        current = choices[max(0, min(len(choices) - 1, choices.index(number) + delta))]
        return current, *_preview(doc, current)

    def download(
        doc: ParseResult | None, fmt: str, separator: str = SEPARATOR, detailed: bool = False, title: str = ""
    ) -> str:
        if doc is None:
            raise gr.Error("افتح مستندًا أولًا.")
        try:
            folder = Path(tempfile.mkdtemp(prefix="realsoft-", dir=app.GRADIO_CACHE))
            return _export(doc, fmt, folder, separator, detailed, title)
        except Exception as exc:
            raise gr.Error(f"تعذّر التصدير. {exc}") from exc

    with gr.Blocks(
        title="RealSoft PDF | قارئ المستندات", fill_width=True, analytics_enabled=False, delete_cache=(3600, 86400)
    ) as app:
        state = gr.State(None, time_to_live=3600)
        choices = gr.State([])
        active = gr.State(None)
        gr.HTML(
            f"""<header id="topbar" lang="ar">
            <div id="brand" dir="ltr"><span class="mark" aria-hidden="true"></span>
            <span>RealSoft <em>PDF</em></span></div>
            <h1>قارئ المستندات</h1>
            <span class="local">{"المعالجة على الخادم" if hosted else "المعالجة على جهازك"}</span>
            <span class="version" dir="ltr">v{escape(__version__)}</span></header>""",
            elem_id="mast",
        )
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="sidebar", min_width=0):
                with gr.Column(elem_id="setup", min_width=0):
                    gr.HTML('<h2 class="panel-title">إعداد المستند</h2>')
                    upload = gr.File(
                        label="رفع المستند",
                        show_label=False,
                        height=142,
                        file_types=["." + s for s in sorted(INPUTS)],
                        type="filepath",
                        elem_id="upload",
                    )
                    auto = gr.Checkbox(label="استخراج تلقائي عند الرفع", value=True, elem_id="auto")
                    pages = gr.Textbox(
                        label="نطاق الصفحات",
                        placeholder="1, 3-5, 193",
                        info="اتركه فارغًا لاستخراج جميع الصفحات.",
                        elem_id="range",
                    )
                    run = gr.Button("استخراج المحتوى", variant="primary", elem_id="run")
                    cancel = gr.Button("إلغاء الاستخراج", visible=False, elem_id="cancel")
                    selector = (
                        gr.Dropdown(
                            [(p.stem, i) for i, p in enumerate(books)], value=0, label="الكتب المحفوظة", elem_id="books"
                        )
                        if len(books) > 1
                        else None
                    )
                    demo = (
                        gr.Button(
                            "فتح الكتاب المحفوظ" + (" · " + books[0].stem if len(books) == 1 else ""), elem_id="saved"
                        )
                        if books
                        else None
                    )
                with gr.Column(elem_id="exports", min_width=0):
                    gr.HTML('<h2 class="panel-title">تصدير النتيجة</h2>')
                    fmt = gr.Dropdown(
                        [(label, k) for k, label in _FORMATS.items()],
                        value="zip",
                        label="صيغة التصدير",
                        elem_id="format",
                        filterable=False,
                    )
                    with gr.Column(visible=False, min_width=0, elem_id="rag-options") as rag_options:
                        separator = gr.Textbox(label="فاصل المقاطع", value=SEPARATOR, max_lines=1,
                            info="أدخل الفاصل نفسه في نظام الاسترجاع مع تداخل صفر.", elem_id="rag-separator")
                        title = gr.Textbox(label="عنوان المستند (اختياري)", max_lines=1, elem_id="rag-title")
                        detailed = gr.Checkbox(label="إضافة فهارس المقارنات والسلاسل الزمنية", value=False)
                    save = gr.Button("تجهيز الملف للتنزيل", interactive=False, elem_id="save")
                    output = gr.File(label="تنزيل النتيجة", interactive=False, elem_id="download", show_label=False)
            with gr.Column(elem_id="viewer", min_width=0):
                summary = gr.HTML(_WAITING, elem_id="doc-info")
                status = gr.HTML("", elem_id="job-status")
                gr.HTML(_EMPTY, elem_id="intro")
                with gr.Column(elem_id="results", min_width=0):
                    with gr.Row(elem_id="toolbar"):
                        with gr.Row(elem_id="search-row", scale=2):
                            query = gr.Textbox(
                                interactive=False,
                                label="بحث في المستند",
                                show_label=False,
                                placeholder="ابحث في المستند…",
                                scale=5,
                                container=False,
                                min_width=80,
                                elem_id="query",
                                rtl=True,
                            )
                            find = gr.Button("بحث", min_width=66, scale=0, interactive=False, elem_id="find")
                        with gr.Row(elem_id="nav-row", scale=1):
                            prev = gr.Button("السابقة", min_width=72, interactive=False, elem_id="prev")
                            number = gr.Dropdown(
                                [],
                                value=None,
                                label="الصفحة",
                                show_label=False,
                                container=False,
                                interactive=False,
                                scale=1,
                                min_width=85,
                                elem_id="page",
                            )
                            nxt = gr.Button("التالية", min_width=72, interactive=False, elem_id="next")
                    with gr.Tab("معاينة الصفحة"):
                        preview = gr.HTML("", elem_id="reader")
                    with gr.Tab("النص و Markdown"):
                        raw = gr.Textbox(
                            lines=20, max_lines=35, interactive=False, show_label=False, buttons=["copy"], elem_id="raw"
                        )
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
        ]
        if demo is not None:
            outputs.append(demo)
        gr.on(
            triggers=[upload.upload, run.click],
            fn=extract,
            inputs=[upload, pages, auto],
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
        save.click(download, [state, fmt, separator, detailed, title], output, api_name="export_file")
        fmt.input(
            lambda value: (gr.update(visible=value in {"rag_md", "rag_md_review"}), None),
            [fmt], [rag_options, output], show_progress="hidden"
        )
        for control in (separator, title, detailed):
            control.input(lambda: None, [], output, show_progress="hidden", queue=False)
        upload.change(lambda: "", [], title, show_progress="hidden", queue=False)
    return app


def launch(port: int | None = 7860, config: Path | None = None, book: Path | list[Path] | None = None) -> None:
    app = create_ui(config, book)
    import gradio as gr

    Path(app.GRADIO_CACHE).mkdir(parents=True, exist_ok=True)
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        footer_links=[],
        css=_CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate",
            font=["Segoe UI", "Dubai", "Tahoma", "Arial", "sans-serif"],
            font_mono=["Consolas", "monospace"],
        ),
    )
