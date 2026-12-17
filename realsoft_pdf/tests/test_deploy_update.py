"""Drive the production updater against a fake Docker daemon in a private runtime directory."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from deploy import update

OLD = "s3dyeh-pdf:gradio-cffff5fbca39-011549c"
REV = "bd455ac11301" + "1" * 28
NEW = "s3dyeh-pdf:git-" + REV[:12]


class Host:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.override = root / update.OVERRIDE
        self.before = f"services:\n  pdf:\n    image: {OLD}\n    read_only: true\n".encode()
        self.override.write_bytes(self.before)
        (root / "pdf.password").write_bytes(b"local-test-password\n")
        (root / "models").mkdir()
        for name in update.MODELS:
            (root / "models" / name).write_text("test")
        self.image = OLD
        self.rev = REV
        self.published = False
        self.fail = ""
        self.builds = []
        self.switches = []

    def config(self, path: Path) -> dict:
        tag = path.read_text().split("image: ")[1].split()[0]
        return {
            "name": update.PROJECT,
            "services": {
                "pdf": {
                    "container_name": update.APP,
                    "image": tag,
                    "networks": {"pdf_only": None},
                    "read_only": True,
                    "cpus": 1.5,
                    "mem_limit": 3221225472,
                    "cap_drop": ["ALL"],
                    "command": ["python", "-m", "uvicorn", "pdf_gradio:application"],
                    "ports": [8765] if self.published else [],
                    "environment": {"PDF_PASSWORD_SHA256": hashlib.sha256(b"local-test-password").hexdigest()},
                    "volumes": [
                        {"type": "bind", "source": str(self.root / src), "target": dest, "read_only": True}
                        for src, dest in [("models", "/models"), ("config-onnx.json", "/app/config.json")]
                    ],
                }
            },
            "networks": {"pdf_only": {"internal": True, "name": "s3dyeh-pdf-private"}},
        }

    def run(self, *args: str, data: bytes | None = None, **kwargs: object) -> bytes:
        if args[0] == "git":
            assert args[1:3] == ("-C", str(update.ROOT))
            if args[3] == "archive":
                assert self.rev in args and "realsoft_pdf" in args and "deploy/gradio" in args
                return b"source archive"
            if args[3] == "status":
                return b"M realsoft_pdf/pdf.py" if self.fail == "dirty" else b""
            assert args[3] == "rev-parse"
            return self.rev.encode()
        if args[:2] == ("docker", "inspect"):
            assert args[-1] == update.APP
            if args[2] == "-f":
                return b"healthy"
            return json.dumps(
                [
                    {
                        "Config": {
                            "Image": self.image,
                            "Labels": {
                                "com.docker.compose.project": update.PROJECT,
                                "com.docker.compose.service": "pdf",
                            },
                        },
                        "Image": "id:" + self.image,
                        "NetworkSettings": {"Networks": {"s3dyeh-pdf-private": {}}},
                        "HostConfig": {"PortBindings": {}},
                        "State": {"Health": {"Status": "healthy"}},
                    }
                ]
            ).encode()
        if args[:3] == ("docker", "image", "inspect"):
            return ("id:" + args[-1]).encode()
        if args[:2] == ("docker", "build"):
            assert data == b"source archive" and args[-1] == "-"
            self.builds.append(args[args.index("-t") + 1])
            return b""
        if args[:2] == ("docker", "run"):
            assert args[args.index("--network") + 1] == "none" and "--read-only" in args
            assert "--cpus=1" in args and "--memory=2400m" in args
            if self.fail == "probe":
                raise subprocess.CalledProcessError(1, args)
            return b""
        if args[:2] == ("docker", "compose"):
            assert args[:7] == ("docker", "compose", "-p", "s3dyeh-pdf", "-f", "docker-compose.yml", "-f")
            if args[8] == "config":
                return json.dumps(self.config(Path(args[7]))).encode()
            if args[8] == "exec":
                assert args[9:11] == ("-T", "pdf")
                assert args[-1] == ("legacy" if self.image == OLD else "new")
                if self.fail == "busy":
                    raise subprocess.CalledProcessError(1, args)
                return b""
            assert args[8] == "up" and args[-1] == "pdf" and "--no-deps" in args and "--no-build" in args
            self.image = self.config(self.override)["services"]["pdf"]["image"]
            self.switches.append(self.image)
            if self.fail == "up" and self.image == NEW:
                raise subprocess.CalledProcessError(1, args)
            return b""
        if args[0] == "curl":
            assert update.SITE + ":443:127.0.0.1" in args and "local-test-password" not in str(args)
            if not data:
                return b"500" if self.fail == "verify" and self.image == NEW else b"401"
            assert b"Authorization: Basic" in data
            if args[-1].endswith("/health"):
                return b'{"version":"1.4.0"}'
            title = ("Legacy" if self.image == OLD else "S3dyeh") + " PDF | قارئ المستندات"
            if args[-1].endswith("/config"):
                return json.dumps(
                    {
                        "root": "https://" + update.SITE,
                        "title": title,
                        "label": "المعالجة على الخادم",
                        "components": [{"props": {"elem_id": x}} for x in ["workspace", "reader", "upload", "save"]],
                    }
                ).encode()
            return title.encode()
        pytest.fail(f"Unexpected command {args[:3]}")


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Host:
    host = Host(tmp_path)
    monkeypatch.setattr(update, "RUNTIME", tmp_path)
    monkeypatch.setattr(update, "run", host.run)
    monkeypatch.setattr(update.time, "sleep", lambda _: None)
    return host


def test_update_repeat_next_revision_and_manual_rollback(host: Host) -> None:
    update.main("update")
    assert host.override.read_bytes() == host.before.replace(OLD.encode(), NEW.encode())
    update.main("update")
    update.main("verify")
    assert host.switches == host.builds == [NEW]
    host.rev = "2" * 40
    update.main("update")
    assert host.image == "s3dyeh-pdf:git-" + "2" * 12
    update.main("rollback")
    assert host.image == NEW


@pytest.mark.parametrize("failure", ["up", "verify"])
def test_failed_activation_restores_old_release(host: Host, failure: str) -> None:
    host.fail = failure
    with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
        update.main("update")
    assert host.switches == [NEW, OLD]
    assert host.override.read_bytes() == host.before
    assert not (host.root / "updates" / "pending").exists()


@pytest.mark.parametrize("failure", ["dirty", "probe", "busy", "ports", "password"])
def test_refuses_unsafe_stage_or_busy_switch(host: Host, failure: str) -> None:
    host.fail = failure
    host.published = failure == "ports"
    if failure == "password":
        (host.root / "pdf.password").write_text("stale")
    with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
        update.main("update")
    assert not host.switches and host.override.read_bytes() == host.before


def test_stage_detects_drift(host: Host) -> None:
    update.main("stage")
    assert not host.switches and host.override.read_bytes() == host.before
    changed = host.before + b"# external edit\n"
    host.override.write_bytes(changed)
    with pytest.raises(RuntimeError, match="runtime changed"):
        update.main("activate")
    assert not host.switches and host.override.read_bytes() == changed


def test_recover_interrupted_switch(host: Host) -> None:
    update.main("stage")
    root = host.root / "updates"
    folder = update.read_release(root / "candidate")
    (root / "pending").write_text(folder.name)
    host.override.write_bytes((folder / "after.yml").read_bytes())
    with pytest.raises(RuntimeError, match="Interrupted"):
        update.main("update")
    update.main("rollback")
    assert host.override.read_bytes() == host.before
    assert host.switches == [OLD]
