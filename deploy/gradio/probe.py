"""Exercise the release in a disposable, isolated container before activation."""

import hashlib
import json
import os
import secrets

import gradio
import pymupdf
from fastapi.testclient import TestClient
from pdf_gradio import ORIGIN, application

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.gradio_ui import _CSS
from realsoft_pdf.rag_markdown import SEPARATOR

password = secrets.token_hex(24)
os.environ["PDF_PASSWORD_SHA256"] = hashlib.sha256(password.encode()).hexdigest()
assert gradio.__version__ == "6.17.3"
with TestClient(application(), base_url=ORIGIN) as client:
    for path in ("/", "/config", "/health", "/gradio_api/info", "/_pdf_jobs"):
        assert client.get(path).status_code == 401, path
    assert client.post("/gradio_api/upload", content=b"x").status_code == 401
    assert client.get("/", auth=("pdf", "bad")).status_code == 401
    client.auth = ("pdf", password)
    assert client.get("/", headers={"Origin": "https://unexpected.invalid"}).status_code == 403
    assert client.get("/health").json()["active"] == 0
    front = client.get("/")
    assert front.status_code == 200 and "S3dyeh PDF" in front.text
    cfg = client.get("/config").json()
    assert cfg["title"] == "S3dyeh PDF | قارئ المستندات" and cfg["title"] in front.text
    print("Gradio", cfg["version"], "root", cfg.get("root"), "css", len(cfg.get("css") or ""))
    assert cfg.get("root", "").rstrip("/") == ORIGIN
    assert cfg["css"].strip() == _CSS.strip()
    components = {c["props"].get("elem_id"): c for c in cfg["components"]}
    assert {"upload", "range", "auto", "reader", "run", "save", "download", "find", "workspace"} <= components.keys()
    assert "tier" not in components
    assert "المعالجة على الخادم" in components["mast"]["props"]["value"]
    assert "S3dyeh <em>PDF</em>" in components["mast"]["props"]["value"]
    assert any(d["api_name"] == "extract" for d in cfg["dependencies"])
    assert any(d["api_name"] == "export_file" for d in cfg["dependencies"])
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((120, 380), "PDF service test 2026", fontname="hebo")
        page.insert_text((120, 440), "Italic", fontname="heit")
        data = doc.tobytes()
    upload = client.post("/gradio_api/upload", files={"files": ("test.pdf", data, "application/pdf")})
    assert upload.status_code == 200 and len(upload.json()) == 1, upload.text[:240]
    r = client.post(
        "/parse?suffix=pdf&ocr_mode=txt&format=zip", headers={"Content-Type": "application/octet-stream"}, content=data
    )
    assert r.status_code == 200 and ParseResult.from_zip(r.content).search("service test 2026")
    print("PASS: auth, Gradio, theme, tools, upload and PDF API")

    session = secrets.token_hex(10)

    def predict(name: str, inputs: list) -> list:
        dep = next(d for d in cfg["dependencies"] if d["api_name"] == name)
        assert len(inputs) == len(dep["inputs"]), (
            f"{name} probe sent {len(inputs)} inputs, but the hosted UI expects {len(dep['inputs'])}"
        )
        r = client.post(
            "/gradio_api/queue/join",
            json={
                "fn_index": dep["id"],
                "data": inputs,
                "session_hash": session,
                "trigger_id": dep["targets"][0][0],
                "event_data": {},
            },
        )
        assert r.status_code == 200, r.text[:100]
        result = client.get("/gradio_api/queue/data", params={"session_hash": session})
        messages = [json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: {")]
        msg = next(m for m in messages if m["msg"] == "process_completed")
        assert msg["success"], str(msg)[:260]
        return msg["output"]["data"]

    def export_file(fmt: str, *, separator: str = SEPARATOR, detailed: bool = False, title: str = "") -> bytes:
        # Raw queue calls must include hidden controls even for non-RAG formats.
        files = predict("export_file", [None, fmt, separator, detailed, title])
        url = files[0]["url"]
        assert url.startswith(ORIGIN + "/"), url
        response = client.get(url)
        assert response.status_code == 200, (fmt, response.status_code, response.text[:240])
        return response.content

    fd = {"path": upload.json()[0], "orig_name": "test.pdf", "meta": {"_type": "gradio.FileData"}}
    out = predict("extract", [fd, "", True])
    assert "service test 2026" in str(out), str(out)[:800]
    print("PASS: Gradio extract")
    assert b"service test 2026" in export_file("markdown")
    markdown = export_file("rag_md", separator="---PROBE---", detailed=True, title="Release check").decode("utf-8")
    assert "service test 2026" in markdown and "Release check" not in markdown and "\n---PROBE---\n" in markdown
    assert "PDF 1" in markdown and "rag-title" not in components
    rag_choices = [value for _, value in components["format"]["props"]["choices"] if value.startswith("rag_md")]
    assert rag_choices == ["rag_md"]
    assert b"service test 2026" in export_file("rag_md")
    print("PASS: Gradio RAG Markdown settings")
    result = ParseResult.from_zip(export_file("zip"))
    assert result.tier == "auto" and result.parse_mode == "auto"
    assert result.usage["requested_tier"] == "auto" and result.usage["processed_pages"] == 1
    assert result.pages[0].processing["tier_path"] == ["flash"] and not result.pages[0].processing["layout"]
    runs = [r for b in result.pages[0].blocks for r in b.runs]
    assert any(r.bold for r in runs) and any(r.italic for r in runs)
    print("PASS: Flash text, automatic routing, bold and italic")
    print("PASS: Gradio authenticated export")
    evidence = json.loads(export_file("pre_ingestion"))
    assert evidence["knowledge_graph"]["nodes"] and evidence["chunks"][0]["embedding_text"]

    rows = [["Item", "2024", "2023"], ["Exports", "12", "10"]]
    table = Table(1, "probe", None, "", rows, 1, [], "probe.csv")
    checked = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    (current,) = checked.search_facts("Exports 2024")
    (prior,) = checked.related_facts(current["id"], "previous_year")
    assert prior["value"] == "10"
    print("GRAPH PASS")

    with pymupdf.open() as scan:
        page = scan.new_page(width=500, height=240)
        page.insert_htmlbox((30, 30, 470, 100), '<div dir="rtl" style="font-size:28pt">إجمالي الصادرات</div>')
        page.insert_text((60, 155), "PDF TEST 2025", fontsize=24)
        image = page.get_pixmap(dpi=200).tobytes("png")
    response = client.post(
        "/parse?suffix=png&tier=basic&ocr_mode=ocr&format=zip",
        headers={"Content-Type": "application/octet-stream"},
        content=image,
    )
    assert response.status_code == 200
    parsed = ParseResult.from_zip(response.content)
    first = parsed.pages[0]
    assert first.processing.get("layout") and first.processing.get("route") == "forced_ocr"
    assert first.status == "ocr_extracted" and parsed.search("اجمالي") and "2025" in first.text
    print("ONNX PASS")

with TestClient(application(), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 45221)) as local:
    assert local.get("/_pdf_jobs").json() == {"busy": False}
    assert local.get("/health").json()["active"] == 0
