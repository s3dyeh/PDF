from pathlib import Path

import pymupdf
import pytest

from realsoft_pdf import Image, Page, ParseResult, parse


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


@pytest.mark.parametrize("layout,vision,count", [(False, False, 1), (True, False, 2), (True, True, 4)])
def test_gradio_levels_use_same_config_as_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: bool, vision: bool, count: int
) -> None:
    pytest.importorskip("gradio")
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
    monkeypatch.setattr(gradio_ui, "DocumentParser", lambda config: received.append(config))
    app = gradio_ui.create_ui()
    tier = next(c for c in app.config["components"] if c["props"].get("elem_id") == "tier")
    assert [v for _, v in tier["props"]["choices"]] == ["flash", "basic", "standard", "advanced"][:count]
    assert received == [config, config]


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
    inputs = [str(path), "", "flash", "auto", False, False]
    manual = list(fn.fn(*inputs, False, trigger))
    assert len(manual) == 1 and manual[0][state] is None
    automatic = list(fn.fn(*inputs, True, trigger))
    assert automatic[0][state] is None
    assert automatic[-1][state].pages[0].text == "التجارة الخارجية"
    invalid = list(fn.fn(str(path), "8", *inputs[2:], True, trigger))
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
