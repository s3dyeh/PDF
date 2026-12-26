"""Optional loopback API with an Arabic workbench and bounded in-memory jobs."""

import asyncio
import json
import secrets
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import AsyncIterator, Literal

from . import METADATA_NODES, DocumentParser, ParseResult, __version__, defaults, enrich_metadata
from .formats import INPUTS, RAG_FORMATS, download_extension, normalize_format
from .rag_markdown import SEPARATOR
from .resources import message, viewer_html

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, Response
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ImportError as exc:
    raise RuntimeError(message("error.server_dependency")) from exc

_TYPES = {
    "pdf": "application/pdf",
    "epub": "application/epub+zip",
    "html": "text/html",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "zip": "application/zip",
    "latex_zip": "application/zip",
    "markdown": "text/markdown",
    "metadata_md": "text/markdown",
    "rag_md": "text/markdown",
    "rag_md_review": "text/markdown",
    "latex": "text/plain",
}
_UI = viewer_html(SEPARATOR)


@dataclass
class _Task:
    source: bytes
    future: Future[ParseResult] = field(init=False)
    progress: tuple[int, int | None] = (0, None)

    def update(self, completed: int, total: int) -> None:
        self.progress = completed, total


def create_app(
    config: Path | None = None, *, max_bytes: int = defaults.MAX_UPLOAD_BYTES, max_jobs: int = defaults.MAX_JOBS
) -> FastAPI:
    if min(max_bytes, max_jobs) < 1:
        raise ValueError(message("error.invalid_service_limits"))
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s3dyeh")
    jobs: dict[str, _Task] = {}
    parser = DocumentParser()
    metadata_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            jobs.clear()
            parser.close()

    app = FastAPI(title="S3dyeh PDF", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])

    @app.get("/")
    async def viewer() -> HTMLResponse:
        return HTMLResponse(_UI)

    @app.get("/health")
    async def health() -> dict:
        return {"version": __version__, "active": sum(not task.future.done() for task in jobs.values())}

    def job(key: str) -> _Task:
        if key not in jobs:
            raise HTTPException(HTTPStatus.NOT_FOUND, message("error.unknown_or_expired_task"))
        return jobs[key]

    def settled(key: str) -> ParseResult:
        future = job(key).future
        if not future.done():
            raise HTTPException(HTTPStatus.CONFLICT, message("error.task_is_still_running"))
        if future.exception():
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(future.exception()))
        return future.result()

    async def enqueue(
        request: Request, suffix: str, pages: str, tier: defaults.ParsingTier, ocr_mode: str, split: bool, file_name: str,
    ) -> str:
        suffix = suffix.lower()
        if suffix not in INPUTS:
            raise HTTPException(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, message("error.unsupported_document_type"))
        if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
            raise HTTPException(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, message("error.request_content_type"))
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > max_bytes:
                raise HTTPException(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, message("error.file_too_large"))
            data.extend(chunk)
        if not data:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, message("error.empty_document"))
        if len(jobs) >= max_jobs:
            old = next((k for k, task in jobs.items() if task.future.done()), None)
            if old is None:
                raise HTTPException(HTTPStatus.TOO_MANY_REQUESTS, message("error.queue_full"))
            del jobs[old]
        key = secrets.token_urlsafe(defaults.TASK_ID_BYTES)
        task = _Task(bytes(data))
        task.future = pool.submit(
            parser.parse,
            task.source,
            file_suffix=suffix,
            file_name=file_name,
            page_range=pages,
            tier=tier,
            ocr_mode=ocr_mode,
            config=config,
            split_long_pages=split,
            on_progress=task.update,
        )
        jobs[key] = task
        return key

    @app.post("/tasks", status_code=HTTPStatus.ACCEPTED)
    async def submit(
        request: Request,
        suffix: str = "pdf",
        pages: str = "",
        tier: defaults.ParsingTier = defaults.DEFAULT_TIER,
        ocr_mode: str = "auto",
        split: bool = False,
        file_name: str = "",
    ) -> dict:
        return {"id": await enqueue(request, suffix, pages, tier, ocr_mode, split, file_name)}

    @app.get("/tasks/{key}")
    async def status(key: str) -> dict:
        task = job(key)
        f = task.future
        completed, total = task.progress
        progress = {"completed": completed, "total": total}
        if not f.done():
            return {"state": "running" if f.running() else "queued", "progress": progress}
        if f.exception():
            return {"state": "failed", "error": str(f.exception()), "progress": progress}
        d = f.result()
        return {
            "state": "ready",
            "pages": len(d.pages),
            "tables": len(d.tables),
            "images": len(d.images),
            "document_id": d.document_id,
            "usage": d.usage,
            "progress": {"completed": len(d.pages), "total": len(d.pages)},
        }

    @app.delete("/tasks/{key}")
    async def forget(key: str) -> dict:
        f = job(key).future
        if not f.done() and not f.cancel():
            raise HTTPException(HTTPStatus.CONFLICT, message("error.running_task_cannot_be_cancelled"))
        del jobs[key]
        return {"removed": True}

    @app.get("/tasks/{key}/read")
    async def read(
        key: str,
        page: int | None = None,
        locator: str = "",
        query: str = "",
        offset: int = 0,
        limit: int = defaults.READ_CHARACTERS,
        context: int = 0,
    ) -> dict:
        try:
            return settled(key).window(
                page=page, locator=locator, query=query, offset=offset, limit=limit, context=context
            )
        except ValueError as exc:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc

    def source_image(d: ParseResult, data: bytes, locator: str, dpi: int) -> bytes:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="s3dyeh-read-") as tmp:
            path = Path(tmp) / ("source." + d.file_suffix)
            path.write_bytes(data)
            return d.crop(path, locator, dpi=dpi)

    @app.get("/tasks/{key}/image")
    async def image(key: str, locator: str, dpi: int = defaults.CROP_DPI) -> Response:
        try:
            payload = await run_in_threadpool(source_image, settled(key), job(key).source, locator, dpi)
            return Response(payload, media_type="image/png", headers={"Cache-Control": "no-store"})
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc

    def original(d: ParseResult, data: bytes) -> bytes:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="s3dyeh-original-") as tmp:
            path = Path(tmp) / "source.pdf"
            path.write_bytes(data)
            return d.render("pdf", source=path, layout="original")

    async def download(
        d: ParseResult, format: str, data: bytes, layout: str, separator: str, detailed: bool
    ) -> Response:
        format = normalize_format(format)
        options = {"separator": separator, "detailed": detailed} if format in RAG_FORMATS else {}
        try:
            if layout not in {"original", "reflow"}:
                raise ValueError(message("error.invalid_pdf_layout"))
            payload = (
                await run_in_threadpool(original, d, data)
                if format == "pdf" and layout == "original"
                else await run_in_threadpool(d.render, format, **options)
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc
        ext = download_extension(format)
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
    async def result(
        key: str, format: str = "zip", layout: str = "reflow", separator: str = SEPARATOR, detailed: bool = True
    ) -> Response:
        return await download(settled(key), format, job(key).source, layout, separator, detailed)

    @app.post("/tasks/{key}/metadata")
    async def metadata(
        key: str, nodes: str = ",".join(METADATA_NODES), ocr: bool = True, format: Literal["json", "md"] = "json",
    ) -> Response:
        extraction = settled(key)
        source = job(key).source
        if metadata_lock.locked():
            raise HTTPException(HTTPStatus.TOO_MANY_REQUESTS, "A metadata request is already running.")
        try:
            async with metadata_lock:
                enriched = await run_in_threadpool(enrich_metadata, extraction, source,
                                                   nodes=nodes.split(","), ocr=ocr, config=config)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc
        if format == "md":
            return Response(enriched.metadata_markdown(), media_type="text/markdown",
                            headers={"Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="metadata.md"'})
        return Response(json.dumps(enriched.metadata(), ensure_ascii=False), media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    @app.post("/parse")
    async def sync(
        request: Request,
        suffix: str = "pdf",
        pages: str = "",
        tier: defaults.ParsingTier = defaults.DEFAULT_TIER,
        ocr_mode: str = "auto",
        split: bool = False,
        format: str = "zip",
        layout: str = "reflow",
        separator: str = SEPARATOR,
        detailed: bool = True,
        file_name: str = "",
    ) -> Response:
        key = await enqueue(request, suffix, pages, tier, ocr_mode, split, file_name)
        task = job(key)
        try:
            try:
                d = await asyncio.shield(asyncio.wrap_future(task.future))
            except Exception as exc:
                raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc
            return await download(d, format, task.source, layout, separator, detailed)
        finally:
            jobs.pop(key, None)

    return app


def serve(port: int = defaults.SERVICE_PORT, config: Path | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(config), host="127.0.0.1", port=port, access_log=False)
