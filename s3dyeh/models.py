"""Provision the pinned public model bundle without sending documents to the Hub."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from filelock import FileLock


class ModelAssetsError(RuntimeError):
    """The configured public model bundle could not be verified or installed."""


_MANIFEST = Path(__file__).with_name("resources") / "models.json"
_CONFIG_NAME = "models.json"
_DIGEST_CACHE_SIZE = 128


@lru_cache(maxsize=1)
def _manifest() -> tuple[dict[str, Any], str]:
    data = _MANIFEST.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def model_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the user-owned cache, independent of the current working directory."""
    value = cache_dir or os.environ.get("S3DYEH_MODEL_CACHE") or Path.home() / ".cache" / "s3dyeh"
    return Path(value).expanduser().resolve()


def automatic_download_enabled() -> bool:
    return os.environ.get("S3DYEH_AUTO_DOWNLOAD", "1").strip().lower() not in {"0", "false", "off", "no"}


def _bundle(cache_dir: str | Path | None) -> Path:
    return model_cache_dir(cache_dir) / _manifest()[1]


@lru_cache(maxsize=_DIGEST_CACHE_SIZE)
def _file_hash(path: Path, size: int, modified: int, changed: int, inode: int) -> str:
    # The file metadata forms the cache key, so replacing or modifying a model
    # causes its digest to be recalculated even in a long-lived parser process.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verified(path: Path, asset: dict[str, Any]) -> bool:
    try:
        stat = path.stat()
        return path.is_file() and stat.st_size == asset["bytes"] and _file_hash(
            path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino
        ) == asset["sha256"]
    except OSError:
        return False


def _configuration() -> bytes:
    manifest, revision = _manifest()
    config = {**manifest["configuration"], "local": {
        **manifest["configuration"]["local"], "modelRevision": f"sha256:{revision}",
    }}
    return (json.dumps(config, indent=2) + "\n").encode("utf-8")


def cached_model_config(cache_dir: str | Path | None = None) -> Path | None:
    """Find a complete, verified bundle without attempting any network access."""
    bundle = _bundle(cache_dir)
    config = bundle / _CONFIG_NAME
    try:
        if config.read_bytes() != _configuration():
            return None
    except OSError:
        return None
    return config if all(_verified(bundle / a["path"], a) for a in _manifest()[0]["assets"]) else None


def model_status(cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Describe the local model cache without downloading any files."""
    bundle = _bundle(cache_dir)
    assets = _manifest()[0]["assets"]
    files = [{"path": a["path"], "bytes": a["bytes"], "ready": _verified(bundle / a["path"], a)} for a in assets]
    config = cached_model_config(cache_dir)
    return {"cache_dir": str(bundle), "ready": config is not None, "config": str(config) if config else None,
            "automatic_download": automatic_download_enabled(), "bytes": sum(a["bytes"] for a in assets), "files": files}


def _install_asset(bundle: Path, asset: dict[str, Any]) -> None:
    from huggingface_hub import hf_hub_download

    target = bundle / asset["path"]
    staging = bundle / ".downloads" / asset["repo_id"] / asset["revision"]
    options = {"repo_id": asset["repo_id"], "filename": asset["filename"], "revision": asset["revision"],
               "local_dir": staging, "token": False}
    try:
        downloaded = Path(hf_hub_download(**options))
        if not _verified(downloaded, asset):
            downloaded = Path(hf_hub_download(**options, force_download=True))
        if not _verified(downloaded, asset):
            raise ModelAssetsError(f"SHA-256 verification failed for {asset['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(downloaded, target)
    except ModelAssetsError:
        raise
    except Exception as exc:
        raise ModelAssetsError(f"Could not install {asset['path']} from Hugging Face: {exc}") from exc


def download_models(cache_dir: str | Path | None = None, *, local_files_only: bool = False) -> Path:
    """Install the exact model revisions used by S3DYEH and return their local config."""
    if ready := cached_model_config(cache_dir):
        return ready
    bundle = _bundle(cache_dir)
    assets = _manifest()[0]["assets"]
    if local_files_only and not all(_verified(bundle / a["path"], a) for a in assets):
        raise ModelAssetsError(f"The verified model bundle is not installed in {bundle}")
    try:
        bundle.mkdir(parents=True, exist_ok=True)
        with FileLock(str(bundle / ".install.lock")):
            if ready := cached_model_config(cache_dir):
                return ready
            for asset in assets:
                if _verified(bundle / asset["path"], asset):
                    continue
                if local_files_only:
                    raise ModelAssetsError(f"Missing or invalid model file: {asset['path']}")
                _install_asset(bundle, asset)
            config = bundle / _CONFIG_NAME
            with NamedTemporaryFile(dir=bundle, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(_configuration())
            try:
                os.replace(temporary, config)
            finally:
                temporary.unlink(missing_ok=True)
            return config
    except OSError as exc:
        raise ModelAssetsError(f"Could not write the model cache at {bundle}: {exc}") from exc
