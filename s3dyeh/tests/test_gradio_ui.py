import base64
import io
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest
from PIL import Image as PILImage

from s3dyeh import Image, Page, ParseResult, parse


def test_review_source_preview_crops_numeric_cells_and_falls_back_to_table() -> None:
    from s3dyeh.examples.sample import example_source
    from s3dyeh.gradio_ui import _review_items, _review_preview, ui

    with example_source(None) as source:
        result = parse(source, tier="basic", ocr_mode="txt", auto_models=False)
        (table,) = result.tables
        table.value_boxes["1:2"] = [270, 115, 350, 140]
        table.ocr_unverified_cells.append([1, 2])
        entry, *_ = _review_items(result)
        assert entry.cell == (1, 2) and entry.value == "135" and entry.reasons == ("unverified_ocr_cell",)
        entry = replace(entry, value='<img src="test">')

        def size(html: str) -> tuple[int, int]:
            match = re.search(r'src="data:image/png;base64,([^"]+)"', html)
            assert match
            with PILImage.open(io.BytesIO(base64.b64decode(match[1]))) as crop:
                return crop.size

        html = _review_preview(result, str(source), entry)
        assert ui("ui.review_source_cell") in html and "&lt;img" in html
        table_html = _review_preview(result, str(source), replace(entry, has_cell_box=False))
        assert ui("ui.review_source_table") in table_html and size(html)[0] < size(table_html)[0]
        assert ui("ui.review_source_unavailable") in _review_preview(result, None, entry)
        with pytest.raises(ValueError):
            result.crop(source, table.locator, cell=(2, 2))


def test_parallel_preview_wraps_text_inside_each_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    playwright = pytest.importorskip("playwright.sync_api")
    from s3dyeh.book import ParallelText
    from s3dyeh.gradio_ui import _CSS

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
    from s3dyeh import gradio_ui, runtime

    root = tmp_path / "RealKnowledgeHub-PDF"
    monkeypatch.setattr(gradio_ui, "__file__", str(root / "s3dyeh" / "gradio_ui.py"))
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    monkeypatch.chdir(tmp_path)
    assert gradio_ui._gradio_config(None) is None
    shared = tmp_path / "RealKnowledgeHub-FastAPI" / "config" / "pdf-parsers.json"
    shared.parent.mkdir(parents=True)
    shared.write_text('{"version":1}', encoding="utf8")
    assert gradio_ui._gradio_config(None) is None
    local = root / "config" / "pdf-parsers.json"
    local.parent.mkdir(parents=True)
    local.write_text('{"version":1}', encoding="utf8")
    assert gradio_ui._gradio_config(None) == local
    with runtime.use_pdf_runtime(shared):
        assert gradio_ui._gradio_config(None) == shared
        assert gradio_ui._gradio_config(local) == local
    assert runtime.config_path() is None


def test_gradio_uses_automatic_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    from s3dyeh import gradio_ui, runtime

    root = tmp_path / "RealKnowledgeHub-PDF"
    monkeypatch.setattr(gradio_ui, "__file__", str(root / "s3dyeh" / "gradio_ui.py"))
    monkeypatch.setattr(runtime, "DEFAULT_CONFIG_PATH", None)
    config = tmp_path / "RealKnowledgeHub-FastAPI" / "config" / "pdf-parsers.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"version":1}', encoding="utf8")
    parser = Mock()
    parser.parse.return_value = ParseResult([Page(0, "", "extracted", [])], 1)
    factory = Mock(return_value=parser)
    monkeypatch.setattr(gradio_ui, "DocumentParser", factory)
    app = gradio_ui.create_ui(config=config)
    assert app.config["title"] == "S3dyeh PDF | قارئ المستندات"
    mast = next(c["props"]["value"] for c in app.config["components"] if c["props"].get("elem_id") == "mast")
    assert "S3dyeh <em>PDF</em>" in mast
    factory.assert_called_once_with(config=config)
    assert not any(c["props"].get("elem_id") == "tier" for c in app.config["components"])
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    assert [c.elem_id for c in fn.inputs] == ["upload", "range", "auto"]
    review_load = next(dep for dep in app.fns.values() if getattr(dep.fn, "__name__", "") == "inspect")
    review_button = next(c for c in fn.outputs if c.elem_id == "review-load")
    for target, auto in [(fn.inputs[0], True), (next(c for c in fn.outputs if c.elem_id == "run"), False)]:
        result = list(fn.fn("book.pdf", "1،3", auto, gr.EventData(target, {})))[-1]
        assert result[fn.outputs[0]] is parser.parse.return_value
        assert result[review_button]["interactive"] is True
        items, selection, empty_review = review_load.fn(parser.parse.return_value, None)
        assert not items and not selection["interactive"]
        assert gradio_ui.ui("ui.review_empty") in empty_review
        kwargs = parser.parse.call_args.kwargs
        assert kwargs["tier"] == "auto" and not kwargs.get("layout_pages")
        assert kwargs["ocr_mode"] == "auto" and kwargs["preserve_styles"] is True
        assert kwargs["split_long_pages"] is False and kwargs["page_range"] == "1,3"
        parser.parse.reset_mock()


def test_local_gradio_reloads_only_checkout_key_per_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    gr = pytest.importorskip("gradio")
    pytest.importorskip("dotenv")
    from s3dyeh import VLLM, gradio_ui

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").touch()
    monkeypatch.setattr(gradio_ui, "__file__", str(root / "s3dyeh" / "gradio_ui.py"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=wrong-directory", encoding="utf8")
    monkeypatch.setenv("OPENAI_API_KEY", "other-consumer")
    parser = Mock()
    parser.parse.return_value = ParseResult([Page(0, "", "extracted", [])], 1)
    monkeypatch.setattr(gradio_ui, "DocumentParser", Mock(return_value=parser))
    app = gradio_ui.create_ui()
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    status = next(c for c in fn.outputs if c.elem_id == "job-status")

    def run() -> str:
        result = list(fn.fn("sample.pdf", "", True, gr.EventData(fn.inputs[0], {})))[-1]
        return result[status]

    assert gradio_ui.ui("ui.vllm_local_only") in run()
    assert "vllm" not in parser.parse.call_args.kwargs
    env = root / ".env"
    for key in ("first-credential", "rotated-credential"):
        env.write_text(f'OPENAI_API_KEY="{key}" # local\n', encoding="utf-8-sig")
        assert gradio_ui.ui("ui.vllm_no_calls") in run()
        reader = parser.parse.call_args.kwargs["vllm"]
        assert isinstance(reader, VLLM) and reader.page_context and reader._key == key
        assert os.environ["OPENAI_API_KEY"] == "other-consumer"
        assert key not in str(app.config)
    assert gradio_ui._local_reader(env, False) is None
    env.write_text("OPENAI_API_KEY=   ", encoding="utf8")
    assert gradio_ui.ui("ui.vllm_local_only") in run()
    assert "vllm" not in parser.parse.call_args.kwargs


def test_gradio_leaves_credentials_to_host_and_injected_consumers(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gradio")
    from s3dyeh import VLLM, gradio_ui

    lookup = Mock(side_effect=AssertionError("Must not look up the checkout key"))
    monkeypatch.setattr(gradio_ui, "_checkout_env", lookup)
    gradio_ui.create_ui(hosted=True)
    gradio_ui.create_ui(vllm=None)
    gradio_ui.create_ui(vllm=VLLM(api_key="injected", page_context=True))
    lookup.assert_not_called()


def test_hosted_model_choice_is_per_document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gr = pytest.importorskip("gradio")
    from s3dyeh import VLLM, gradio_ui

    config = tmp_path / "models.json"
    config.write_text('{"version":1,"vllm":{"enabled":true,"provider":"openai","model":"gpt-6.1-terra","pageContext":true}}')
    monkeypatch.setenv("OPENAI_API_KEY", "openai-fixture")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fixture")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    parser = Mock()
    parser.parse.return_value = ParseResult([Page(0, "", "extracted", [])], 1)
    monkeypatch.setattr(gradio_ui, "DocumentParser", Mock(return_value=parser))
    app = gradio_ui.create_ui(config, hosted=True)
    fn = next(dep for dep in app.fns.values() if dep.api_name == "extract")
    for provider, model in (("openai", "gpt-6.1-terra"), ("gemini", "gemini-test-model")):
        list(fn.fn("sample.pdf", "", True, provider, model, gr.EventData(fn.inputs[0], {})))
        reader = parser.parse.call_args.kwargs["vllm"]
        assert isinstance(reader, VLLM) and reader.provider == provider and reader.model == model
    list(fn.fn("sample.pdf", "", True, "anthropic", "claude-test", gr.EventData(fn.inputs[0], {})))
    assert parser.parse.call_args.kwargs["vllm"] is False
    assert "gemini-fixture" not in str(app.config) and "openai-fixture" not in str(app.config)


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
    from s3dyeh.gradio_ui import create_ui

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
    assert automatic[-1][state].usage["requested_tier"] == "auto"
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
    from s3dyeh.gradio_ui import _preview, _summary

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
