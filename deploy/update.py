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

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path("/opt/s3dyeh-pdf-runtime")
PROJECT = "s3dyeh-pdf"
APP = "s3dyeh-pdf-app"
SITE = "pdf.s3dyeh.com"
OVERRIDE = "docker-compose.override.yml"
COMPOSE = ("docker", "compose", "-p", PROJECT, "-f", "docker-compose.yml")
DEPS = "s3dyeh-pdf:gradio-deps-6.17.3"
FALLBACK = "s3dyeh-pdf:9a68b04"
SOURCE = ("realsoft_pdf", "pyproject.toml", "deploy/gradio")
MODELS = ("layout.onnx", "layout.yml", "detection.onnx", "recognition.onnx", "recognition.yml")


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
    require(
        set(service["networks"]) == {"pdf_only"}
        and network["name"] == "s3dyeh-pdf-private"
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
    allowed = {"/app/config.json": "config-onnx.json", "/models": "models", "/app/pdf_gateway.py": "pdf_gateway.py"}
    require({"/app/config.json", "/models"} <= mounts.keys() <= allowed.keys(), "Unexpected PDF mounts")
    for target, mount in mounts.items():
        require(
            mount.get("read_only") and mount["type"] == "bind" and Path(mount["source"]) == RUNTIME / allowed[target],
            "Unexpected PDF bind mount",
        )
    # Detect changes to the merged runtime configuration between staging and activation.
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def running(*, require_healthy: bool = True) -> tuple[str, str]:
    info = json.loads(run("docker", "inspect", "--type", "container", APP))[0]
    labels = info["Config"]["Labels"]
    tag = info["Config"]["Image"]
    require(
        labels.get("com.docker.compose.project") == PROJECT
        and labels.get("com.docker.compose.service") == "pdf"
        and re.fullmatch(r"s3dyeh-pdf:(?:gradio-[a-f0-9]{12}(?:-[a-f0-9]{7})?|git-[a-f0-9]{12})", tag)
        and set(info["NetworkSettings"]["Networks"]) == {"s3dyeh-pdf-private"}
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


def build(rev: str, tag: str) -> None:
    try:
        image_id(DEPS)
        base = DEPS
    except subprocess.CalledProcessError:
        image_id(FALLBACK)
        base = FALLBACK
    # A committed source snapshot only. The runtime, password and models stay outside the build.
    archive = git("archive", "--format=tar", rev, "--", *SOURCE, ":(exclude)realsoft_pdf/tests")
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
        f"{RUNTIME}/config-onnx.json:/app/config.json:ro",
        "-v",
        f"{RUNTIME}/models:/models:ro",
        tag,
        "python",
        "/app/release/probe.py",
        show=True,
        timeout=420,
    )


def stage(rev: str, tag: str, old: str, old_id: str) -> Path:
    override = RUNTIME / OVERRIDE
    digest = validate(override, old)
    for name in MODELS:
        require((RUNTIME / "models" / name).stat().st_size > 0, "Missing ONNX file " + name)
    before = override.read_bytes()
    after, count = re.subn(
        rb"(?m)^(    image:[ \t]+)" + re.escape(old.encode()) + rb"(?=[ \t]*\r?$)", rb"\g<1>" + tag.encode(), before
    )
    require(count == 1, "Expected a single PDF image line in the override")
    folder = Path(tempfile.mkdtemp(prefix="release-", dir=RUNTIME / "updates"))
    save(folder / "before.yml", before)
    save(folder / "after.yml", after)
    new_digest = validate(folder / "after.yml", tag)
    print("Building", tag, "from", rev, flush=True)
    build(rev, tag)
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
