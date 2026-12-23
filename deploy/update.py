"""Deploy the checked-out PDF revision to the existing isolated Compose project."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path("/opt/s3dyeh-pdf-runtime")
PROJECT = "s3dyeh-pdf"
APP = "s3dyeh-pdf-app"
SITE = "pdf.s3dyeh.com"
OVERRIDE = "docker-compose.override.yml"
COMPOSE = ("docker", "compose", "-p", PROJECT, "-f", "docker-compose.yml")
DEPS = "s3dyeh-pdf:gradio-deps-6.17.3"
FALLBACK = "s3dyeh-pdf:9a68b04"
SOURCE = ("s3dyeh", "pyproject.toml", "deploy/gradio")
MODELS = ("layout.onnx", "layout.yml", "detection.onnx", "recognition.onnx", "recognition.yml")
LEGACY_CONFIG = "config-onnx.json"
PREVIOUS_CONFIG = "config-onnx-v4.json"
MODEL_CONFIG = "config-onnx-v6.json"
VLLM_CONFIG = "config-onnx-v6-vllm.json"
NUQTA_CONFIG = "config-onnx-v6-nuqta4b.json"
NUQTA_VLLM_CONFIG = "config-onnx-v6-nuqta4b-vllm.json"
EXTERNAL_NUQTA_CONFIG = "config-onnx-v6-nuqta-external.json"
EXTERNAL_NUQTA_VLLM_CONFIG = "config-onnx-v6-nuqta-external-vllm.json"
VLLM_CONFIGS = {VLLM_CONFIG, NUQTA_VLLM_CONFIG, EXTERNAL_NUQTA_VLLM_CONFIG}
EXTERNAL_NUQTA_CONFIGS = {EXTERNAL_NUQTA_CONFIG, EXTERNAL_NUQTA_VLLM_CONFIG}
NUQTA_CONFIGS = {NUQTA_CONFIG, NUQTA_VLLM_CONFIG, *EXTERNAL_NUQTA_CONFIGS}
EGRESS_CONFIGS = VLLM_CONFIGS | EXTERNAL_NUQTA_CONFIGS
CONFIGS = (LEGACY_CONFIG, PREVIOUS_CONFIG, MODEL_CONFIG, VLLM_CONFIG, NUQTA_CONFIG, NUQTA_VLLM_CONFIG,
           EXTERNAL_NUQTA_CONFIG, EXTERNAL_NUQTA_VLLM_CONFIG)
VLLM_ENV = "vllm.env"
NUQTA_ENV = "nuqta.env"
PRIVATE_NETWORK = "s3dyeh-pdf-private"
EGRESS_NETWORK = "s3dyeh-pdf-egress"
MODEL_DIRECTORY = "layout-v4"
TABLE_DIRECTORY = "table-structure-v6"
TABLE_REVISION = "table-transformer-v6-trained-source-geometry"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def run(*args: str, data: bytes | None = None, show: bool = False, timeout: int = 60) -> bytes:
    # Never include resolved Compose configuration or credentials in the transcript.
    result = subprocess.run(
        args, cwd=RUNTIME, input=data, stdout=None if show else subprocess.PIPE, check=True, timeout=timeout
    )
    return result.stdout or b""


def git(*args: str) -> bytes:
    return run("git", "-C", str(ROOT), *args)


def compose(*args: str, override: str = OVERRIDE, show: bool = False, timeout: int = 60) -> bytes:
    return run(*COMPOSE, "-f", override, *args, show=show, timeout=timeout)


def save(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def image_id(tag: str) -> str:
    return run("docker", "image", "inspect", "-f", "{{.Id}}", tag).decode().strip()


def validate(override: Path, tag: str) -> str:
    cfg = json.loads(compose("config", "--format", "json", override=str(override)))
    require(cfg["name"] == PROJECT and set(cfg["services"]) == {"pdf"}, "Unexpected Compose project")
    service = cfg["services"]["pdf"]
    require(service["container_name"] == APP and service["image"] == tag, "Unexpected PDF service image")
    network = cfg["networks"]["pdf_only"]
    service_networks = set(service["networks"])
    egress = cfg["networks"].get("pdf_egress")
    require(
        (service_networks == {"pdf_only"} or (
            service_networks == {"pdf_only", "pdf_egress"} and egress
            and egress["name"] == EGRESS_NETWORK and not egress.get("internal", False)
        ))
        and network["name"] == PRIVATE_NETWORK
        and network["internal"]
        and not service.get("ports")
        and not service.get("network_mode"),
        "Expected private PDF network without host ports",
    )
    require(
        "pdf_gradio:application" in service["command"]
        and service.get("read_only")
        and not service.get("privileged")
        and "ALL" in service.get("cap_drop", [])
        and 0 < float(service["cpus"]) <= 1.5
        and 0 < int(service["mem_limit"]) <= 3 * 1024**3,
        "Unexpected PDF command, isolation or limits",
    )
    secret = (RUNTIME / "pdf.password").read_bytes().strip()
    require(
        bool(secret) and hashlib.sha256(secret).hexdigest() == service["environment"]["PDF_PASSWORD_SHA256"],
        "The PDF password file and authentication settings differ",
    )
    mounts = {m["target"]: m for m in service["volumes"]}
    allowed = {
        "/app/config.json": set(CONFIGS),
        "/models": {"models"},
        "/app/pdf_gateway.py": {"pdf_gateway.py"},
    }
    require({"/app/config.json", "/models"} <= mounts.keys() <= allowed.keys(), "Unexpected PDF mounts")
    for target, mount in mounts.items():
        require(
            mount.get("read_only") and mount["type"] == "bind"
            and Path(mount["source"]) in {RUNTIME / name for name in allowed[target]},
            "Unexpected PDF bind mount",
        )
    # Detect changes to the merged runtime configuration between staging and activation.
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    candidate = Path(mounts["/app/config.json"]["source"])
    require((candidate.name in EGRESS_CONFIGS) == ("pdf_egress" in service_networks), "Remote model configuration and egress must match")
    if candidate.name in set(CONFIGS) - {LEGACY_CONFIG}:
        digest.update(candidate.read_bytes())
    return digest.hexdigest()


def running(*, require_healthy: bool = True) -> tuple[str, str]:
    info = json.loads(run("docker", "inspect", "--type", "container", APP))[0]
    labels = info["Config"]["Labels"]
    tag = info["Config"]["Image"]
    require(
        labels.get("com.docker.compose.project") == PROJECT
        and labels.get("com.docker.compose.service") == "pdf"
        and re.fullmatch(r"s3dyeh-pdf:(?:gradio-[a-f0-9]{12}(?:-[a-f0-9]{7})?|git-[a-f0-9]{12})", tag)
        and set(info["NetworkSettings"]["Networks"]) in ({PRIVATE_NETWORK}, {PRIVATE_NETWORK, EGRESS_NETWORK})
        and not info["HostConfig"]["PortBindings"],
        "Unexpected running container or network",
    )
    if require_healthy:
        require(info["State"]["Health"]["Status"] == "healthy", "PDF container is not healthy")
    require(image_id(tag) == info["Image"], "Running image tag changed, cannot guarantee rollback")
    return tag, info["Image"]


def check_idle(tag: str) -> None:
    code = """
import json,sys,urllib.request
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:8765/'+path,timeout=8) as r:
        return json.load(r)
if get('health')['active'] or (sys.argv[1]=='new' and get('_pdf_jobs')['busy']):
    sys.exit('PDF is busy. Wait for jobs to finish and run the update again.')
"""
    compose("exec", "-T", "pdf", "python", "-c", code, "new" if ":git-" in tag else "legacy")


def verify_nuqta(*, external: bool = False) -> None:
    if external:
        code = """
from pathlib import Path
from s3dyeh.book_ocr import check_book_server
from s3dyeh.runtime import load_pdf_runtime, use_pdf_runtime
with use_pdf_runtime(Path('/app/config.json')):
    runtime = load_pdf_runtime()
    assert check_book_server(runtime), 'External Nuqta model or authentication check failed'
print('NUQTA 4B PASS')
"""
        compose("exec", "-T", "pdf", "python", "-c", code, show=True, timeout=30)
        return
    code = """
import json, urllib.error, urllib.request
base = 'http://nuqta-ocr:8080'
with urllib.request.urlopen(base + '/health', timeout=10) as reply:
    assert json.load(reply)
with urllib.request.urlopen(base + '/v1/models', timeout=10) as reply:
    assert any(row['id'] == 'nuqta-arabic-ocr-4b' for row in json.load(reply)['data'])
with urllib.request.urlopen(base + '/props', timeout=10) as reply:
    sleeping = json.load(reply).get('is_sleeping', False)
if not sleeping:
    try:
        with urllib.request.urlopen(base + '/slots?fail_on_no_slot=1', timeout=10) as reply:
            slots = json.load(reply)
            assert any(not slot['is_processing'] for slot in slots), 'Nuqta has no available inference slot'
    except urllib.error.HTTPError as error:
        if error.code == 503:
            raise SystemExit('Nuqta is occupied. Wait for the active OCR request before updating.')
        raise
print('NUQTA 4B PASS')
"""
    compose("exec", "-T", "pdf", "python", "-c", code, show=True, timeout=30)


def verify(tag: str) -> None:
    require(running()[0] == tag, "Unexpected live PDF revision")
    curl = ("curl", "--disable", "--noproxy", "*", "--resolve", SITE + ":443:127.0.0.1", "-sS", "--max-time", "12")
    url = "https://" + SITE + "/"
    require(run(*curl, "-o", "/dev/null", "-w", "%{http_code}", url) == b"401", "Expected an authentication challenge")
    token = base64.b64encode(b"pdf:" + (RUNTIME / "pdf.password").read_bytes().strip())
    auth = b'header = "Authorization: Basic ' + token + b'"\n'
    health = json.loads(run(*curl, "-f", "-K", "-", url + "health", data=auth))
    cfg = json.loads(run(*curl, "-f", "-K", "-", url + "config", data=auth))
    controls = {c["props"].get("elem_id") for c in cfg["components"]}
    require(
        bool(health["version"])
        and cfg["root"].rstrip("/") == url.rstrip("/")
        and {"workspace", "reader", "upload", "save"} <= controls
        and not {"tier", "options"} & controls
        and "المعالجة على الخادم" in str(cfg),
        "PDF health or live Gradio checks failed",
    )
    # A rollback can serve an earlier brand. Match the page to its own Gradio configuration.
    title = cfg.get("title", "")
    require(
        title.endswith(" PDF | قارئ المستندات") and title.encode() in run(*curl, "-f", "-K", "-", url, data=auth),
        "Unexpected PDF page",
    )
    override = (RUNTIME / OVERRIDE).read_bytes()
    if any(name.encode() in override for name in NUQTA_CONFIGS):
        verify_nuqta(external=any(name.encode() in override for name in EXTERNAL_NUQTA_CONFIGS))
    print("LIVE PASS", tag, flush=True)


def deploy(tag: str) -> None:
    compose(
        "up",
        "-d",
        "--no-deps",
        "--no-build",
        "--pull",
        "never",
        "--wait",
        "--wait-timeout",
        "150",
        "pdf",
        show=True,
        timeout=200,
    )
    # The shared proxy caches Docker DNS for 15 seconds.
    for attempt in range(7):
        try:
            verify(tag)
            return
        except (RuntimeError, subprocess.SubprocessError, ValueError, KeyError):
            if attempt == 6:
                raise
            time.sleep(5)


def build(rev: str, tag: str, config_name: str = MODEL_CONFIG) -> None:
    try:
        image_id(DEPS)
        base = DEPS
    except subprocess.CalledProcessError:
        image_id(FALLBACK)
        base = FALLBACK
    # A committed source snapshot only. The runtime, password and models stay outside the build.
    archive = git("archive", "--format=tar", rev, "--", *SOURCE, ":(exclude)s3dyeh/tests")
    run(
        "docker",
        "build",
        "--pull=false",
        "-t",
        tag,
        "--build-arg",
        "REVISION=" + rev,
        "--build-arg",
        "BASE_IMAGE=" + base,
        "-f",
        "deploy/gradio/Dockerfile",
        "-",
        data=archive,
        show=True,
        timeout=1200,
    )
    run(
        "docker",
        "run",
        "--init",
        "--rm",
        "--network",
        "none",
        "--memory=2400m",
        "--cpus=1",
        "--pids-limit=192",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "-v",
        f"{RUNTIME}/{config_name}:/app/config.json:ro",
        "-v",
        f"{RUNTIME}/models:/models:ro",
        tag,
        "python",
        "/app/release/probe.py",
        show=True,
        timeout=420,
    )


def candidate_config(settings: dict, base_config: str = MODEL_CONFIG) -> str:
    env = RUNTIME / VLLM_ENV
    if not env.is_file():
        return base_config
    if os.name != "nt":
        require(not env.stat().st_mode & 0o077, f"Restrict {VLLM_ENV} to mode 600")
    require(any(line.startswith("OPENAI_API_KEY=") and line.split("=", 1)[1].strip()
                for line in env.read_text(encoding="utf-8").splitlines()), "Configure OPENAI_API_KEY in vllm.env")
    selected = {NUQTA_CONFIG: NUQTA_VLLM_CONFIG, EXTERNAL_NUQTA_CONFIG: EXTERNAL_NUQTA_VLLM_CONFIG}.get(base_config, VLLM_CONFIG)
    path = RUNTIME / selected
    if not path.is_file():
        previous = next((RUNTIME / name for name in (NUQTA_VLLM_CONFIG, VLLM_CONFIG) if (RUNTIME / name).is_file()), None)
        vllm = settings.get("vllm") if settings.get("vllm", {}).get("enabled") else None
        if not vllm and base_config in NUQTA_CONFIGS and previous:
            vllm = json.loads(previous.read_bytes()).get("vllm")
        settings["vllm"] = vllm or {
            "enabled": True, "provider": "openai", "model": "gpt-6.1-terra", "pageContext": True, "timeout": 120,
        }
        save(path, json.dumps(settings, indent=2).encode() + b"\n")
        path.chmod(0o644)
    return selected


def include_env_file(override: bytes, filename: str) -> bytes:
    """Add the provider file to the existing service property, if needed."""
    fields = list(re.finditer(
        rb"(?m)^    env_file:[ \t]*([^\r\n]*)(?:\r?\n(?: {5,}[^\r\n]*| {4}-[^\r\n]*))*", override,
    ))
    require(len(fields) <= 1, "Expected a single PDF env_file property")
    if not fields:
        override, count = re.subn(
            rb"(?m)^    networks:[ \t]*\[[ \t]*pdf_only,[ \t]*pdf_egress[ \t]*\][ \t]*\r?$",
            b"    networks: [pdf_only, pdf_egress]\n    env_file: [./" + filename.encode() + b"]", override,
        )
        require(count == 1, "Expected the PDF egress service network in the override")
        return override

    field = fields[0]
    value = field[1].strip()
    body = field[0].split(b":", 1)[1]
    path = rb"(?:\./|" + re.escape(RUNTIME.as_posix().encode()) + rb"/)?" + re.escape(filename.encode())
    if re.search(
        rb"(?m)(?:^[ \t]*(?:-[ \t]*)?|[,\[{])[ \t]*(?:path:[ \t]*)?['\"]?"
        + path + rb"['\"]?(?=[ \t]*(?:$|[,}\]#\r]))", body,
    ):
        return override

    newline = b"\r\n" if b"\r\n" in override else b"\n"
    if value.startswith(b"["):
        flow = re.fullmatch(rb"\[(.*)\]([ \t]*(?:#.*)?)", value)
        require(flow is not None, "Expected a single-line PDF env_file list")
        entries = flow[1].strip().rstrip(b",")
        replacement = b"    env_file: [" + (entries + b", " if entries else b"") + b"./" + filename.encode() + b"]" + flow[2]
    elif not value or value.startswith(b"#"):
        item = re.search(rb"(?m)^( +)-", field[0])
        indent = item[1] if item else b"      "
        replacement = field[0] + newline + indent + b"- ./" + filename.encode()
    else:
        replacement = newline.join([b"    env_file:", b"      - " + value, b"      - ./" + filename.encode()])
    return override[:field.start()] + replacement + override[field.end():]


def enable_egress(override: bytes, env_files: tuple[str, ...] = (VLLM_ENV,)) -> bytes:
    if b"pdf_egress" not in override:
        override, count = re.subn(
            rb"(?m)^    networks:[ \t]*\[[ \t]*pdf_only[ \t]*\][ \t]*\r?$",
            b"    networks: [pdf_only, pdf_egress]", override,
        )
        require(count == 1, "Expected the private PDF service network in the override")
        override, count = re.subn(
            rb"(?m)^networks:[ \t]*\r?$",
            b"networks:\n  pdf_egress:\n    name: s3dyeh-pdf-egress\n    driver: bridge", override,
        )
        require(count == 1, "Expected the PDF networks section in the override")
    for filename in env_files:
        override = include_env_file(override, filename)
    return override


def external_nuqta_env(settings: dict) -> tuple[str, ...]:
    book = settings.get("ocr", {}).get("arabicBook", {})
    base = book.get("apiBase")
    require(isinstance(base, str) and bool(base.strip()), "Configure the external Nuqta API endpoint")
    url = urlsplit(base)
    require(url.scheme in {"https", "http"} and bool(url.hostname) and not url.username and not url.password
            and not url.query and not url.fragment and bool(book.get("modelId")) and bool(book.get("revision")),
            "Configure the external Nuqta API endpoint, modelId and revision")
    require(book.get("apiDialect", "llama.cpp") in {"llama.cpp", "vllm"}, "Invalid external Nuqta API dialect")
    require(type(book.get("checkSlots", True)) is bool, "Invalid external Nuqta slot-check setting")
    key = book.get("apiKeyEnv")
    if key is None:
        return ()
    require(isinstance(key, str) and bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)), "Invalid Nuqta API key environment name")
    env = RUNTIME / NUQTA_ENV
    require(env.is_file(), f"Configure {NUQTA_ENV} with the Nuqta API key")
    if os.name != "nt":
        require(not env.stat().st_mode & 0o077, f"Restrict {NUQTA_ENV} to mode 600")
    require(any(line.startswith(key + "=") and line.split("=", 1)[1].strip()
                for line in env.read_text(encoding="utf-8").splitlines()), f"Configure {key} in {NUQTA_ENV}")
    return (NUQTA_ENV,)


def stage(rev: str, tag: str, old: str, old_id: str) -> Path:
    override = RUNTIME / OVERRIDE
    digest = validate(override, old)
    base_config = next((name for name in (EXTERNAL_NUQTA_CONFIG, NUQTA_CONFIG, MODEL_CONFIG) if (RUNTIME / name).is_file()), MODEL_CONFIG)
    config = RUNTIME / base_config
    require(config.is_file(), f"Upload the versioned model bundle and {base_config} before staging")
    settings = json.loads(config.read_bytes())
    if base_config == NUQTA_CONFIG:
        book = settings.get("ocr", {}).get("arabicBook", {})
        require(book.get("apiBase") == "http://nuqta-ocr:8080/v1" and book.get("modelId") == "nuqta-arabic-ocr-4b",
                "Run deploy/nuqta/prepare.sh to configure the pinned Nuqta 4B service")
        verify_nuqta()
    if base_config == EXTERNAL_NUQTA_CONFIG:
        external_nuqta_env(settings)
    local = settings.get("local", {})
    require(
        local.get("modelDirectory") == f"/models/{MODEL_DIRECTORY}"
        and local.get("tableStructureDirectory") == f"/models/{MODEL_DIRECTORY}/{TABLE_DIRECTORY}",
        "The versioned configuration must select the LayoutV4 and table model directories",
    )
    model_dir = RUNTIME / "models" / MODEL_DIRECTORY
    for name in (MODELS[:2] if base_config in NUQTA_CONFIGS else MODELS):
        require((model_dir / name).is_file() and (model_dir / name).stat().st_size > 0, "Missing ONNX file " + name)
    require("PP-DocLayoutV4" in (model_dir / "layout.yml").read_text(encoding="utf-8"), "Expected PP-DocLayoutV4")
    for name in ("table_visual.onnx", "model_config.json"):
        file = model_dir / TABLE_DIRECTORY / name
        require(file.is_file() and file.stat().st_size > 0, "Missing table model file " + name)
    table_config = json.loads((model_dir / TABLE_DIRECTORY / "model_config.json").read_bytes())
    require(table_config.get("model_revision") == TABLE_REVISION, "Expected the trained V6 table model")
    config_name = candidate_config(settings, base_config)
    before = override.read_bytes()
    after, count = re.subn(
        rb"(?m)^(    image:[ \t]+)" + re.escape(old.encode()) + rb"(?=[ \t]*\r?$)", rb"\g<1>" + tag.encode(), before
    )
    require(count == 1, "Expected a single PDF image line in the override")
    # The prior image retains its own model configuration until activation.
    after, count = re.subn(
        rb"(?m)^(\s*-\s*\./)(?:" + b"|".join(re.escape(name.encode()) for name in CONFIGS) + rb")(?=:/app/config\.json:ro[ \t]*\r?$)",
        rb"\g<1>" + config_name.encode(),
        after,
    )
    require(count == 1 or (
        count == 0 and f"./{config_name}:/app/config.json:ro".encode() in after
    ), "Expected the PDF configuration mount in the override")
    if config_name in EGRESS_CONFIGS:
        candidate = json.loads((RUNTIME / config_name).read_bytes())
        env_files = (VLLM_ENV,) if config_name in VLLM_CONFIGS else ()
        if config_name in EXTERNAL_NUQTA_CONFIGS:
            env_files += external_nuqta_env(candidate)
        after = enable_egress(after, env_files)
    folder = Path(tempfile.mkdtemp(prefix="release-", dir=RUNTIME / "updates"))
    save(folder / "before.yml", before)
    save(folder / "after.yml", after)
    new_digest = validate(folder / "after.yml", tag)
    print("Building", tag, "from", rev, flush=True)
    build(rev, tag, config_name)
    state = {"old": old, "old_id": old_id, "new": tag, "new_id": image_id(tag), "before": digest, "after": new_digest}
    save(folder / "state.json", json.dumps(state).encode())
    save(folder.parent / "candidate", folder.name.encode())
    print("STAGE PASS - active site unchanged", flush=True)
    return folder


def read_release(pointer: Path) -> Path:
    name = pointer.read_text().strip()
    require(bool(re.fullmatch("release-[a-z0-9_]+", name)), "Invalid PDF release pointer")
    return pointer.parent / name


def rollback(folder: Path, *, recovery: bool) -> None:
    state = json.loads((folder / "state.json").read_bytes())
    override = RUNTIME / OVERRIDE
    before = folder / "before.yml"
    require(
        image_id(state["old"]) == state["old_id"] and validate(before, state["old"]) == state["before"],
        "Previous PDF release changed, cannot restore it safely",
    )
    if override.read_bytes() == (folder / "after.yml").read_bytes():
        require(validate(override, state["new"]) == state["after"], "Runtime changed since activation")
        if not recovery:
            require(running(require_healthy=False) == (state["new"], state["new_id"]), "Running release changed")
            if run("docker", "inspect", "-f", "{{.State.Health.Status}}", APP).strip() == b"healthy":
                check_idle(state["new"])
            save(folder.parent / "pending", folder.name.encode())
        save(override, before.read_bytes())
    else:
        require(recovery and override.read_bytes() == before.read_bytes(), "Override changed, refusing rollback")
    deploy(state["old"])
    (folder.parent / "pending").unlink(missing_ok=True)
    print("ROLLBACK PASS", state["old"])


def activate(folder: Path, tag: str) -> None:
    state = json.loads((folder / "state.json").read_bytes())
    override = RUNTIME / OVERRIDE
    require(tag == state["new"] and image_id(tag) == state["new_id"], "Candidate changed, stage again")
    require(
        running() == (state["old"], state["old_id"])
        and override.read_bytes() == (folder / "before.yml").read_bytes()
        and validate(override, state["old"]) == state["before"]
        and validate(folder / "after.yml", tag) == state["after"],
        "PDF runtime changed, stage again",
    )
    check_idle(state["old"])
    pending = folder.parent / "pending"
    print("PDF backup:", folder / "before.yml", flush=True)
    save(pending, folder.name.encode())
    try:
        save(override, (folder / "after.yml").read_bytes())
        deploy(tag)
        if any(name.encode() in override.read_bytes() for name in VLLM_CONFIGS):
            compose("exec", "-T", "pdf", "python", "-c",
                    "import json; from pathlib import Path; from s3dyeh import VLLM; "
                    "m=VLLM.from_config(Path('/app/config.json')); "
                    "assert json.loads(m.generate('Return exactly an empty JSON array.')) == []; "
                    "print('VLLM PASS', m.provider, m.model)", show=True, timeout=150)
    except BaseException:
        print("PDF activation failed. Restoring previous PDF image.", file=sys.stderr)
        rollback(folder, recovery=True)
        raise
    os.replace(pending, folder.parent / "previous")
    print("UPDATE PASS", tag)


def main(mode: str) -> None:
    require(mode in {"update", "stage", "activate", "rollback", "verify"}, "Unknown operation")
    root = RUNTIME / "updates"
    root.mkdir(mode=0o700, exist_ok=True)
    pending = root / "pending"
    if mode == "rollback":
        recovery = pending.exists()
        rollback(read_release(pending if recovery else root / "previous"), recovery=recovery)
        return
    require(not pending.exists(), "Interrupted deployment. Run bash deploy/update.sh rollback")
    old, old_id = running()
    if mode == "verify":
        verify(old)
        return
    rev = git("rev-parse", "--verify", "HEAD").decode().strip()
    require(
        not git(
            "status", "--porcelain", "--untracked-files=normal", "--", *SOURCE, "deploy/update.py", "deploy/update.sh"
        ),
        "Uncommitted PDF deployment files. Check git status before building.",
    )
    tag = PROJECT + ":git-" + rev[:12]
    if old == tag:
        verify(tag)
        print("Already running this revision. No restart.")
        return
    if mode == "activate":
        folder = read_release(root / "candidate")
    else:
        folder = stage(rev, tag, old, old_id)
        if mode == "stage":
            return
    activate(folder, tag)


def interrupted(signum: int, frame: object) -> None:
    raise InterruptedError(f"Deployment interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        main(sys.argv[1])
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print("PDF update stopped:", exc, file=sys.stderr)
        if (RUNTIME / "updates" / "pending").exists():
            print("Check the PDF service and run bash deploy/update.sh rollback", file=sys.stderr)
        sys.exit(1)
