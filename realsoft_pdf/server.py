"""Optional loopback API with an Arabic workbench and bounded in-memory jobs."""

import json
import secrets
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from . import DocumentParser, ParseResult, __version__
from .documents import FORMATS
from .rag_markdown import SEPARATOR

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, Response
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ImportError as exc:
    raise RuntimeError("Install realsoft-pdf[server] to run the local API") from exc

_TYPES = {
    "pdf": "application/pdf",
    "epub": "application/epub+zip",
    "html": "text/html",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "zip": "application/zip",
    "latex_zip": "application/zip",
    "markdown": "text/markdown",
    "rag_md": "text/markdown",
    "rag_md_review": "text/markdown",
    "latex": "text/plain",
}
_UI = """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S3dyeh PDF | قارئ المستندات</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#163639;font:17px/1.7 system-ui}main{max-width:970px;margin:auto;padding:5vh 4vw}
header{border-bottom:2px solid #196460;display:flex;justify-content:space-between;align-items:center}small{color:#146561}
section{background:white;padding:1.4em;margin:1.3em 0;border:1px solid #dce5e1;border-radius:10px}
form,nav{display:flex;gap:1em;flex-wrap:wrap;align-items:end}input,button,select,a{font:inherit;border:1px solid #9db8b3;padding:.4em .7em;border-radius:6px;max-width:100%}
label{display:grid;gap:.35em}button{cursor:pointer;background:#145e59;color:white}button:disabled{opacity:.5}a{color:#17544f;text-decoration:none}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}nav{font-size:14px}strong{color:#17544f}
</style><main><header><h1>قارئ المستندات</h1><small dir="ltr">S3dyeh PDF</small></header>
<section><form id="upload"><label>اختر ملفاً من جهازك<input required type="file" id="file"></label><label>الصفحات<input id="pages" size="10" dir="ltr" placeholder="1,3-5"></label>
<label>مستوى التحليل<select id="tier"><option value="flash">سريع</option><option value="basic">تخطيط</option><option value="standard">بصري</option><option value="advanced">متقدّم</option></select></label><button id="start">استخراج</button></form>
<label>فاصل مقاطع RAG Markdown<input id="separator" value="%%%%%%%%%%%%%%" dir="ltr"></label>
<label><input id="detailed" type="checkbox"> إضافة فهارس المقارنات والسلاسل الزمنية</label>
<p role="status" id="status">عند بدء الاستخراج يُرسل الملف إلى خادم المعالجة ويُحفظ مؤقتًا في الذاكرة.</p><nav id="links"></nav></section>
<section id="reader" hidden><form id="search"><input id="query" aria-label="عبارة البحث" placeholder="ابحث في الكتاب"><button>بحث</button></form><div id="text"></div><button id="next">المزيد</button></section></main>
<script>
const el=id=>document.getElementById(id);let task='',offset=0;
async function call(url,options){const res=await fetch(url,options);const x=await res.json();if(!res.ok)throw Error(x.detail||res.status);return x}
function fail(e){el('status').textContent='تعذّرت المعالجة · '+e.message}
async function read(){const x=await call(task+'/read?'+new URLSearchParams({query:el('query').value,offset,limit:4500}));
if(!offset)el('text').replaceChildren();for(const b of x.blocks){let title=document.createElement('strong'),p=document.createElement('pre');title.textContent='صفحة '+b.page+' · '+b.kind;title.title=b.citation;p.dir='auto';p.textContent=b.text;el('text').append(title,p)}
offset=x.next_offset;el('next').hidden=offset===null;el('reader').hidden=false}
el('search').onsubmit=e=>{e.preventDefault();offset=0;read().catch(fail)};el('next').onclick=()=>read().catch(fail);
el('upload').onsubmit=async e=>{e.preventDefault();el('start').disabled=true;el('links').replaceChildren();el('reader').hidden=true;el('status').textContent='جاري الاستخراج…';
try{const f=el('file').files[0],opts=new URLSearchParams({suffix:f.name.split('.').pop(),pages:el('pages').value,tier:el('tier').value});
const x=await call('/tasks?'+opts,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:f});task='/tasks/'+x.id;
for(;;){const job=await call(task);if(job.state==='failed')throw Error(job.error);if(job.state==='ready'){el('status').textContent=job.pages+' صفحة · '+job.tables+' جدول · '+job.images+' صورة';break}await new Promise(r=>setTimeout(r,900))}
for(const kind of ['zip','docx','epub','html','pdf','latex_zip','markdown','rag_md','rag_md_review','pre_ingestion','structured_content']){const a=document.createElement('a');a.href=task+'/result?format='+kind;a.textContent=kind.toUpperCase();
if(kind==='rag_md'||kind==='rag_md_review')a.dataset.rag=kind;
el('links').append(a)}
const refresh=()=>el('links').querySelectorAll('a[data-rag]').forEach(link=>{
link.href=task+'/result?'+new URLSearchParams({format:link.dataset.rag,separator:el('separator').value,detailed:el('detailed').checked})});
el('separator').oninput=el('detailed').onchange=refresh;refresh()
if(f.name.toLowerCase().endsWith('.pdf')){const link=document.createElement('a');link.href=task+'/result?format=pdf&layout=original';link.textContent='PDF بالتخطيط الأصلي';el('links').append(link)}offset=0;el('query').value='';await read()}catch(e){fail(e)}finally{el('start').disabled=false}}
</script></html>"""


def create_app(config: Path | None = None, *, max_bytes: int = 128 * 1024 * 1024, max_jobs: int = 4) -> FastAPI:
    if min(max_bytes, max_jobs) < 1:
        raise ValueError("Invalid service limits")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="realsoft")
    jobs: dict[str, Future[ParseResult]] = {}
    sources: dict[str, bytes] = {}
    parser = DocumentParser()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            jobs.clear()
            sources.clear()
            parser.close()

    app = FastAPI(title="S3dyeh PDF", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])

    @app.get("/")
    async def viewer() -> HTMLResponse:
        return HTMLResponse(_UI)

    @app.get("/health")
    async def health() -> dict:
        return {"version": __version__, "active": sum(not f.done() for f in jobs.values())}

    def job(key: str) -> Future[ParseResult]:
        if key not in jobs:
            raise HTTPException(404, "Unknown or expired task")
        return jobs[key]

    def settled(key: str) -> ParseResult:
        future = job(key)
        if not future.done():
            raise HTTPException(409, "Task is still running")
        if future.exception():
            raise HTTPException(422, str(future.exception()))
        return future.result()

    async def enqueue(request: Request, suffix: str, pages: str, tier: str, ocr_mode: str, split: bool) -> str:
        suffix = suffix.lower()
        if suffix not in FORMATS | set("pdf jpg jpeg png gif webp jp2 tif tiff bmp".split()):
            raise HTTPException(415, "Unsupported document type")
        if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
            raise HTTPException(415, "Send the file as application/octet-stream")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > max_bytes:
                raise HTTPException(413, "File too large")
            data.extend(chunk)
        if not data:
            raise HTTPException(422, "Empty document")
        if len(jobs) >= max_jobs:
            old = next((k for k, v in jobs.items() if v.done()), None)
            if old is None:
                raise HTTPException(429, "Queue full")
            del jobs[old]
            sources.pop(old, None)
        key = secrets.token_urlsafe(20)
        sources[key] = bytes(data)
        jobs[key] = pool.submit(
            parser.parse,
            sources[key],
            file_suffix=suffix,
            page_range=pages,
            tier=tier,
            ocr_mode=ocr_mode,
            config=config,
            split_long_pages=split,
        )
        return key

    @app.post("/tasks", status_code=202)
    async def submit(
        request: Request,
        suffix: str = "pdf",
        pages: str = "",
        tier: str = "flash",
        ocr_mode: str = "auto",
        split: bool = False,
    ) -> dict:
        return {"id": await enqueue(request, suffix, pages, tier, ocr_mode, split)}

    @app.get("/tasks/{key}")
    async def status(key: str) -> dict:
        f = job(key)
        if not f.done():
            return {"state": "running" if f.running() else "queued"}
        if f.exception():
            return {"state": "failed", "error": str(f.exception())}
        d = f.result()
        return {
            "state": "ready",
            "pages": len(d.pages),
            "tables": len(d.tables),
            "images": len(d.images),
            "document_id": d.document_id,
        }

    @app.delete("/tasks/{key}")
    async def forget(key: str) -> dict:
        f = job(key)
        if not f.done() and not f.cancel():
            raise HTTPException(409, "Running task cannot be cancelled")
        del jobs[key]
        sources.pop(key, None)
        return {"removed": True}

    @app.get("/tasks/{key}/read")
    async def read(
        key: str,
        page: int | None = None,
        locator: str = "",
        query: str = "",
        offset: int = 0,
        limit: int = 12000,
        context: int = 0,
    ) -> dict:
        try:
            return settled(key).window(
                page=page, locator=locator, query=query, offset=offset, limit=limit, context=context
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def source_image(d: ParseResult, data: bytes, locator: str, dpi: int) -> bytes:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="realsoft-read-") as tmp:
            path = Path(tmp) / ("source." + d.file_suffix)
            path.write_bytes(data)
            return d.crop(path, locator, dpi=dpi)

    @app.get("/tasks/{key}/image")
    async def image(key: str, locator: str, dpi: int = 144) -> Response:
        try:
            payload = await run_in_threadpool(source_image, settled(key), sources[key], locator, dpi)
            return Response(payload, media_type="image/png", headers={"Cache-Control": "no-store"})
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def original(d: ParseResult, data: bytes) -> bytes:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="realsoft-original-") as tmp:
            path = Path(tmp) / "source.pdf"
            path.write_bytes(data)
            return d.render("pdf", source=path, layout="original")

    async def download(d: ParseResult, format: str, data: bytes, layout: str, separator: str, detailed: bool) -> Response:
        if format.lower().replace("-", "_") in {"rag_md", "rag_markdown"}:
            format = "rag_md"
        options = {"separator": separator, "detailed": detailed} if format in {"rag_md", "rag_md_review"} else {}
        try:
            if layout not in {"original", "reflow"}:
                raise ValueError("Invalid PDF layout")
            payload = (
                await run_in_threadpool(original, d, data)
                if format == "pdf" and layout == "original"
                else await run_in_threadpool(d.render, format, **options)
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        ext = {"latex_zip": "zip", "markdown": "md", "rag_md": "rag.md",
               "rag_md_review": "rag.review.md", "latex": "tex"}.get(format, format)
        if not isinstance(payload, (bytes, str)):
            payload = json.dumps(payload, ensure_ascii=False)
            ext = "json"
        return Response(
            payload,
            media_type=_TYPES.get(format, "application/json"),
            headers={
                "Content-Disposition": f'attachment; filename="document.{ext}"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/tasks/{key}/result")
    async def result(key: str, format: str = "zip", layout: str = "reflow",
                     separator: str = SEPARATOR, detailed: bool = True) -> Response:
        return await download(settled(key), format, sources[key], layout, separator, detailed)

    @app.post("/parse")
    async def sync(
        request: Request,
        suffix: str = "pdf",
        pages: str = "",
        tier: str = "flash",
        ocr_mode: str = "auto",
        split: bool = False,
        format: str = "zip",
        layout: str = "reflow",
        separator: str = SEPARATOR,
        detailed: bool = True,
    ) -> Response:
        import asyncio

        key = await enqueue(request, suffix, pages, tier, ocr_mode, split)
        future = jobs[key]
        data = sources[key]
        try:
            try:
                d = await asyncio.shield(asyncio.wrap_future(future))
            except Exception as exc:
                raise HTTPException(422, str(exc)) from exc
            return await download(d, format, data, layout, separator, detailed)
        finally:
            jobs.pop(key, None)
            sources.pop(key, None)

    return app


def serve(port: int = 8765, config: Path | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(config), host="127.0.0.1", port=port, access_log=False)
