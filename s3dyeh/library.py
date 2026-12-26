"""An opt-in, local and transactional index of saved document bundles."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from typing import Any, Iterator

from . import __version__, defaults
from .book import normalize_for_search
from .engine import parse, validate_tier
from .formats import INPUTS, RAG_FORMATS
from .pdf import ParseResult
from .resources import message


class Library:
    """Keep one full result per content hash and tier, with Arabic search keys."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    ref TEXT PRIMARY KEY,name TEXT,version TEXT,settings TEXT,pages INTEGER,bundle BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS blocks(
                    ref TEXT REFERENCES documents(ref) ON DELETE CASCADE,
                    page INTEGER,ordinal INTEGER,kind TEXT,body TEXT,normalized TEXT,
                    PRIMARY KEY(ref,page,ordinal)
                );
                CREATE TABLE IF NOT EXISTS index_metadata(name TEXT PRIMARY KEY,value TEXT);
            """)
            # Re-key existing rows atomically, without re-parsing PDFs or touching saved bundles.
            with db:
                version = db.execute("SELECT value FROM index_metadata WHERE name='search_key'").fetchone()
                if version != ("2",):
                    db.create_function("normalize_for_search", 1, normalize_for_search)
                    db.execute("UPDATE blocks SET normalized=normalize_for_search(body)")
                    db.execute("INSERT OR REPLACE INTO index_metadata VALUES ('search_key','2')")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=defaults.DB_TIMEOUT_SECONDS)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def index(
        self, path: str | Path, *, tier: defaults.ParsingTier = defaults.DEFAULT_TIER, config: Path | None = None, force: bool = False
    ) -> dict[str, Any]:
        validate_tier(tier)
        src = Path(path)
        with src.open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        ref = f"doc:{identity}/tier:{tier}"
        settings = (
            src.suffix.lower()
            + ":"
            + (str(config.resolve()) + hashlib.sha256(config.read_bytes()).hexdigest() if config else "")
        )
        with closing(self._connect()) as db:
            if (
                not force
                and db.execute(
                    "SELECT 1 FROM documents WHERE ref=? AND version=? AND settings=?", (ref, __version__, settings)
                ).fetchone()
            ):
                return {"ref": ref, "cached": True}
        d = parse(src, tier=tier, config=config)
        if d.document_id != identity:
            raise ValueError(message("error.document_changed_while_being_indexed"))
        payload = d.render("zip")
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM documents WHERE ref=?", (ref,))
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?)",
                (ref, src.name, __version__, settings, d.total_pages, payload),
            )
            db.executemany(
                "INSERT INTO blocks VALUES (?,?,?,?,?,?)",
                (
                    (ref, p.page_idx + 1, i, b.kind, b.text, b.normalized_text)
                    for p in d.pages
                    for i, b in enumerate(p.blocks, 1)
                ),
            )
        return {"ref": ref, "cached": False}

    def get(self, locator: str) -> ParseResult:
        with closing(self._connect()) as db:
            row = db.execute("SELECT bundle FROM documents WHERE ref=?", (locator.partition("/page:")[0],)).fetchone()
            if not row:
                raise ValueError(message("error.document_is_not_indexed"))
            return ParseResult.from_zip(row[0])

    def documents(self) -> list[dict]:
        with closing(self._connect()) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT ref,name,version,pages FROM documents ORDER BY name,ref")]

    def search(self, query: str, *, limit: int = defaults.SEARCH_RESULTS, offset: int = 0) -> list[dict]:
        key = normalize_for_search(query)
        if not key or limit < 1 or offset < 0:
            raise ValueError(message("error.invalid_search_or_continuation"))
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT ref,name,page,ordinal,kind,body FROM blocks JOIN documents USING(ref)
            WHERE instr(normalized,?)>0 ORDER BY name,ref,page,ordinal LIMIT ? OFFSET ?""",
                (key, limit, offset),
            )
            return [
                {"citation": f"{ref}/page:{page}/block:{i}", "name": name, "page": page, "kind": kind, "text": body}
                for ref, name, page, i, kind, body in rows
            ]

    def forget(self, ref: str) -> bool:
        """Remove the exact cached entry only. The source file is never changed."""
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM documents WHERE ref=?", (ref,)).rowcount == 1

    def scan(self, directory: Path, *, interval: float = 0, **options: Any) -> Iterator[dict]:
        if interval < 0:
            raise ValueError(message("error.invalid_watch_interval"))
        seen: dict[Path, tuple[int, int]] = {}
        while True:
            for path in sorted(directory.iterdir()):
                if not path.is_file() or path.suffix[1:].lower() not in INPUTS:
                    continue
                try:
                    info = path.stat()
                    stamp = (info.st_size, info.st_mtime_ns)
                    if seen.get(path) == stamp:
                        continue
                    result = self.index(path, **options)
                    seen[path] = stamp
                    yield {"file": path.name, "ok": True, **result}
                except Exception as exc:
                    yield {"file": path.name, "ok": False, "error": str(exc)}
            if not interval:
                return
            time.sleep(interval)


class Client:
    """Client for an explicitly configured document service. No automatic redirects."""

    def __init__(
        self,
        endpoint: str = defaults.LOCAL_ENDPOINT,
        *,
        timeout: float = defaults.CLIENT_TIMEOUT_SECONDS,
        token: str = "",
    ) -> None:
        from urllib.parse import urlsplit

        parsed = urlsplit(endpoint)
        if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or timeout <= 0:
            raise ValueError(message("error.invalid_service_endpoint"))
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError(message("error.use_https_for_non_local_endpoints"))
        self._endpoint = parsed
        self._token = token
        self.timeout = timeout

    def _request(self, method: str, path: str, body: bytes | None = None, **params: Any) -> bytes:
        from http.client import HTTPConnection, HTTPSConnection
        from urllib.parse import urlencode

        url = self._endpoint
        connection = (HTTPSConnection if url.scheme == "https" else HTTPConnection)(
            url.hostname, url.port, timeout=self.timeout
        )
        headers = {"Content-Type": "application/octet-stream"} if body is not None else {}
        if self._token:
            headers["Authorization"] = "Bearer " + self._token
        query = urlencode({k: v for k, v in params.items() if v is not None})
        try:
            connection.request(method, url.path.rstrip("/") + path + ("?" + query if query else ""), body, headers)
            response = connection.getresponse()
            if not HTTPStatus.OK <= response.status < HTTPStatus.MULTIPLE_CHOICES:
                raise RuntimeError(
                    message("error.document_service_returned_http_status", status=response.status)
                    + response.read(defaults.ERROR_BODY_BYTES).decode(errors="replace")
                )
            return response.read()
        finally:
            connection.close()

    @staticmethod
    def _path(key: str) -> str:
        import re

        if not re.fullmatch("[A-Za-z0-9_-]+", key):
            raise ValueError(message("error.invalid_task_identifier"))
        return "/tasks/" + key

    def submit(
        self,
        source: Path | str | bytes,
        *,
        suffix: str = "",
        file_name: str = "",
        pages: str = "",
        tier: defaults.ParsingTier = defaults.DEFAULT_TIER,
        ocr_mode: str = "auto",
        split: bool = False,
    ) -> str:
        import json

        validate_tier(tier)
        if not isinstance(source, bytes):
            path = Path(source)
            suffix = suffix or path.suffix
            file_name = file_name or path.name
            source = path.read_bytes()
        suffix = suffix or Path(file_name).suffix
        return json.loads(
            self._request(
                "POST",
                "/tasks",
                source,
                suffix=suffix.lstrip(".") or "pdf",
                file_name=file_name,
                pages=pages,
                tier=tier,
                ocr_mode=ocr_mode,
                split=split,
            )
        )["id"]

    def status(self, key: str) -> dict:
        import json

        return json.loads(self._request("GET", self._path(key)))

    def wait(
        self, key: str, *, timeout: float = defaults.CLIENT_TIMEOUT_SECONDS, interval: float = defaults.POLL_SECONDS
    ) -> dict:
        if interval <= 0 or timeout <= 0:
            raise ValueError(message("error.invalid_wait_interval_or_timeout"))
        deadline = time.monotonic() + timeout
        while True:
            state = self.status(key)
            if state["state"] == "ready":
                return state
            if state["state"] == "failed":
                raise RuntimeError(state["error"])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(message("error.document_task_has_not_finished"))
            time.sleep(min(interval, remaining))

    def read(self, key: str, **selection: Any) -> dict:
        import json

        return json.loads(self._request("GET", self._path(key) + "/read", **selection))

    def image(self, key: str, locator: str, *, dpi: int = defaults.CROP_DPI) -> bytes:
        return self._request("GET", self._path(key) + "/image", locator=locator, dpi=dpi)

    def download(
        self,
        key: str,
        format: str = "zip",
        *,
        layout: str = "reflow",
        separator: str | None = None,
        detailed: bool = True,
    ) -> bytes:
        params = {"format": format, "layout": layout}
        if format.lower().replace("-", "_") in RAG_FORMATS:
            params["detailed"] = str(detailed).lower()
            if separator is not None:
                params["separator"] = separator
        return self._request("GET", self._path(key) + "/result", **params)

    def result(self, key: str) -> ParseResult:
        return ParseResult.from_zip(self.download(key))

    def metadata(self, key: str, *, nodes: tuple[str, ...] | None = None, ocr: bool = True, markdown: bool = False) -> dict | str:
        """Request descriptive metadata for a completed extraction task."""
        import json

        payload = self._request("POST", self._path(key) + "/metadata", nodes=",".join(nodes) if nodes is not None else None,
                                ocr=str(ocr).lower(), format="md" if markdown else "json")
        return payload.decode("utf-8") if markdown else json.loads(payload)

    def remove(self, key: str) -> None:
        self._request("DELETE", self._path(key))
