from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from realsoft_pdf import Image, Page, ParseResult, parse


def test_parallel_preview_wraps_text_inside_each_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    playwright = pytest.importorskip("playwright.sync_api")
    from realsoft_pdf.book import ParallelText
    from realsoft_pdf.gradio_ui import _CSS

    monkeypatch.chdir(tmp_path)  # Keep Chromium's debug.log out of the checkout.
    table = ParallelText(
        [
            ("Introduction", "المقدمة", True),
            (
                "Foreign trade indicators in the Sultanate of Oman. " * 4,
                "مؤشرات التجارة الخارجية في سلطنة عمان. " * 4,
                False,
            ),
        ]
    )
    # Gradio rewrites selectors when scoping the stylesheet. Raw HTML alone misses the conflict.
    with gr.Blocks(analytics_enabled=False) as app:
        gr.HTML(f'<div class="paper" dir="rtl">{table.html()}</div>', elem_id="reader")
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Playwright Chromium is not installed")
        browser = pw.chromium.launch(channel="chromium")
        try:
            app.launch(server_name="127.0.0.1", prevent_thread_lock=True, css=_CSS, ssr_mode=False, share=False)
            page = browser.new_page()
            page.route(
                "**/*",
                lambda route: route.continue_() if route.request.url.startswith(app.local_url) else route.abort(),
            )
            page.goto(app.local_url, wait_until="domcontentloaded")
            cells = page.locator("#reader tbody tr:last-child td")
            cells.first.wait_for()
            assert cells.count() == 2
            for width in (1112, 390):
                page.set_viewport_size({"width": width, "height": 800})
                for cell in cells.all():
                    content, column = cell.evaluate("td => [td.scrollWidth, td.clientWidth]")
                    assert content <= column + 1
                    assert cell.evaluate("td => td.offsetHeight > td.parentElement.previousElementSibling.offsetHeight")
        finally:
            browser.close()
            app.close()


def test_gradio_finds_workspace_config_without_changing_other_parsers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from realsoft_pdf import gradio_ui, runtime

    root = tmp_path / "RealKnowledgeHub-PDF"
    monkeypatch.setattr(gradio_ui, "__file__", str(root / "realsoft_pdf" / "gradio_ui.py"))
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    monkeypatch.chdir(tmp_path)
    assert gradio_ui._gradio_config(None) is None
    shared = tmp_path / "RealKnowledgeHub-FastAPI" / "config" / "pdf-parsers.json"
    shared.parent.mkdir(parents=True)
    shared.write_text('{"version":1}', encoding="utf8")
    assert gradio_ui._gradio_config(None) == shared
    local = root / "config" / "pdf-parsers.json"
    local.parent.mkdir(parents=True)
    local.write_text('{"version":1}', encoding="utf8")
    assert gradio_ui._gradio_config(None) == local
    with runtime.use_pdf_runtime(shared):
        assert gradio_ui._gradio_config(None) == shared
        assert gradio_ui._gradio_config(local) == local
    assert runtime.config_path() is None


@pytest.mark.parametrize("layout,vision", [(False, False), (True, False), (True, True)])
def test_gradio_uses_fixed_reading_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: bool, vision: bool
) -> None:
    gr = pytest.importorskip("gradio")
    from realsoft_pdf import gradio_ui, runtime

    root = tmp_path / "RealKnowledgeHub-PDF"
    monkeypatch.setattr(gradio_ui, "__file__", str(root / "realsoft_pdf" / "gradio_ui.py"))
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    config = tmp_path / "RealKnowledgeHub-FastAPI" / "config" / "pdf-parsers.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"version":1}', encoding="utf8")
    received = []

    def resources(path: Path) -> dict:
        received.append(path)
        return {"layout_files": layout, "vision_files": vision, "installed": {"torch": True, "transformers": True}}

    monkeypatch.setattr(gradio_ui, "diagnostics", resources)
    parser = Mock()
    parser.parse.return_value = ParseResult([Page(0, "", "extracted", [])], 1)
    factory = Mock(return_value=parser)
    monkeypatch.setattr(gradio_ui, "DocumentParser", factory)
    app = gradio_ui.create_ui()
    assert app.config["title"] == "S3dyeh PDF | قارئ المستندات"
    mast = next(c["props"]["value"] for c in app.config["components"] if c["props"].get("elem_id") == "mast")
    assert "S3dyeh <em>PDF</em>" in mast
    assert received == [config]
    factory.assert_called_once_with(config=config)
    ids = {c["props"].get("elem_id") for c in app.config["components"]}
    assert ids.isdisjoint({"tier", "options"})
    assert not any(c["type"] == "radio" for c in app.config["components"])
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    assert [c.elem_id for c in fn.inputs] == ["upload", "range", "auto"]
    for target, auto in [(fn.inputs[0], True), (next(c for c in fn.outputs if c.elem_id == "run"), False)]:
        result = list(fn.fn("book.pdf", "1،3", auto, gr.EventData(target, {})))[-1]
        if not layout:
            parser.parse.assert_not_called()
            assert any("layout.onnx" in v for v in result.values() if isinstance(v, str))
            continue
        assert result[fn.outputs[0]] is parser.parse.return_value
        kwargs = parser.parse.call_args.kwargs
        assert kwargs["tier"] == "basic" and kwargs["layout_pages"] == "all"
        assert kwargs["ocr_mode"] == "auto" and kwargs["preserve_styles"] is True
        assert kwargs["split_long_pages"] is False and kwargs["page_range"] == "1,3"
        parser.parse.reset_mock()


def test_selected_page_progress_and_cancellation() -> None:
    with pymupdf.open() as source:
        for idx in range(4):
            source.new_page().insert_text((30, 30), str(idx))
        data = source.tobytes()
    events = []
    parse(data, page_range="1,3-4", ocr_mode="txt", on_progress=lambda count, total: events.append((count, total)))
    assert events == [(0, 3), (1, 3), (2, 3), (3, 3)]

    def stop(count: int, total: int) -> None:
        if count == 1:
            raise InterruptedError("stop")

    with pytest.raises(InterruptedError, match="stop"):
        parse(data, ocr_mode="txt", on_progress=stop)


def test_upload_replaces_old_result_and_allows_manual_mode(tmp_path: Path) -> None:
    gr = pytest.importorskip("gradio")
    from realsoft_pdf.gradio_ui import create_ui

    app = create_ui()
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    upload = fn.inputs[0]
    path = tmp_path / "report.txt"
    path.write_text("التجارة الخارجية", "utf8")
    assert any(event == "upload" for _, event in fn.targets)
    state = fn.outputs[0]
    trigger = gr.EventData(upload, {})
    manual = list(fn.fn(str(path), "", False, trigger))
    assert len(manual) == 1 and manual[0][state] is None
    automatic = list(fn.fn(str(path), "", True, trigger))
    assert automatic[0][state] is None
    assert automatic[-1][state].pages[0].text == "التجارة الخارجية"
    invalid = list(fn.fn(str(path), "8", True, trigger))
    assert invalid[-1][state] is None
    assert any("تعذّرت قراءة الملف" in v for v in invalid[-1].values() if isinstance(v, str))
    info = next(c for c in fn.outputs if c.elem_id == "doc-info")
    save = next(c for c in fn.outputs if c.elem_id == "save")
    for event, ready in [(manual[0], False), (automatic[-1], True), (invalid[-1], False)]:
        assert ('id="summary"' in event[info]) is ready
        assert event[save]["interactive"] is ready


def test_chart_preview_distinguishes_estimates_and_escapes_labels() -> None:
    from realsoft_pdf.gradio_ui import _preview, _summary

    chart = Image(
        1,
        "chart",
        None,
        "",
        "plot.png",
        2,
        2,
        b"data",
        role="chart",
        chart_data={
            "kind": "line",
            "categories": ["2025"],
            "series": [{"label": "الواردات / Imports <img>", "estimates": [17.2], "requires_review": True}],
        },
    )
    doc = ParseResult([Page(0, "", "extracted", [chart])], total_pages=1)
    summary = _summary(doc, "<report>.pdf")
    assert "&lt;report&gt;.pdf" in summary and "رسم بياني" in summary and "صورة" not in summary
    preview, raw = _preview(doc, "1")
    assert "عرض القيم التقديرية" in preview and "Imports &lt;img&gt;" in preview
    assert "الواردات" in preview and "17.2" in preview and "17.2" in raw
    assert "عرض البيانات المستخرجة" not in preview
