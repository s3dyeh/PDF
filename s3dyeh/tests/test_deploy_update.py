"""Drive the production updater against a fake Docker daemon in a private runtime directory."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from deploy import update

OLD = "s3dyeh-pdf:gradio-cffff5fbca39-011549c"
REV = "bd455ac11301" + "1" * 28
NEW = "s3dyeh-pdf:git-" + REV[:12]


class Host:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.override = root / update.OVERRIDE
        self.before = (
            f"services:\n  pdf:\n    image: {OLD}\n    read_only: true\n"
            f"    volumes:\n      - ./{update.LEGACY_CONFIG}:/app/config.json:ro\n"
            "      - ./models:/models:ro\n    networks: [pdf_only]\n"
            "networks:\n  pdf_only:\n    name: s3dyeh-pdf-private\n    internal: true\n"
        ).encode()
        self.override.write_bytes(self.before)
        (root / "pdf.password").write_bytes(b"local-test-password\n")
        model_dir = root / "models" / update.MODEL_DIRECTORY
        model_dir.mkdir(parents=True)
        for name in update.MODELS:
            (model_dir / name).write_text("PP-DocLayoutV4" if name == "layout.yml" else "test")
        table_dir = model_dir / update.TABLE_DIRECTORY
        table_dir.mkdir()
        for name in ("table_visual.onnx", "model_config.json"):
            (table_dir / name).write_text(
                json.dumps({"model_revision": update.TABLE_REVISION}) if name == "model_config.json" else "test"
            )
        (root / update.MODEL_CONFIG).write_text(json.dumps({
            "version": 1,
            "local": {
                "modelDirectory": f"/models/{update.MODEL_DIRECTORY}",
                "tableStructureDirectory": f"/models/{update.MODEL_DIRECTORY}/{update.TABLE_DIRECTORY}",
            },
        }))
        self.image = OLD
        self.rev = REV
        self.published = False
        self.fail = ""
        self.builds = []
        self.switches = []

    def config(self, path: Path) -> dict:
        contents = path.read_text()
        tag = contents.split("image: ")[1].split()[0]
        config = next(
            name for name in update.CONFIGS
            if f"./{name}:/app/config.json:ro" in contents
        )
        egress = "pdf_egress" in contents
        return {
            "name": update.PROJECT,
            "services": {
                "pdf": {
                    "container_name": update.APP,
                    "image": tag,
                    "networks": {"pdf_only": None, **({"pdf_egress": None} if egress else {})},
                    "read_only": True,
                    "cpus": 1.5,
                    "mem_limit": 3221225472,
                    "cap_drop": ["ALL"],
                    "command": ["python", "-m", "uvicorn", "pdf_gradio:application"],
                    "ports": [8765] if self.published else [],
                    "environment": {"PDF_PASSWORD_SHA256": hashlib.sha256(b"local-test-password").hexdigest()},
                    "volumes": [
                        {"type": "bind", "source": str(self.root / src), "target": dest, "read_only": True}
                        for src, dest in [("models", "/models"), (config, "/app/config.json")]
                    ],
                }
            },
            "networks": {"pdf_only": {"internal": True, "name": "s3dyeh-pdf-private"},
                         **({"pdf_egress": {"internal": False, "name": update.EGRESS_NETWORK}} if egress else {})},
        }

    def run(self, *args: str, data: bytes | None = None, **kwargs: object) -> bytes:
        if args[0] == "git":
            assert args[1:3] == ("-C", str(update.ROOT))
            if args[3] == "archive":
                assert self.rev in args and "s3dyeh" in args and "deploy/gradio" in args
                return b"source archive"
            if args[3] == "status":
                return b"M s3dyeh/pdf.py" if self.fail == "dirty" else b""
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
                        "NetworkSettings": {"Networks": {
                            update.PRIVATE_NETWORK: {},
                            **({update.EGRESS_NETWORK: {}} if "pdf_egress" in self.override.read_text() else {}),
                        }},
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
            assert any(f"{self.root}/{name}:/app/config.json:ro" in args for name in update.CONFIGS)
            if self.fail == "probe":
                raise subprocess.CalledProcessError(1, args)
            return b""
        if args[:2] == ("docker", "compose"):
            assert args[:7] == ("docker", "compose", "-p", "s3dyeh-pdf", "-f", "docker-compose.yml", "-f")
            if args[8] == "config":
                return json.dumps(self.config(Path(args[7]))).encode()
            if args[8] == "exec":
                assert args[9:11] == ("-T", "pdf")
                if "VLLM PASS" in args[-1]:
                    return b"VLLM PASS"
                if "NUQTA 4B PASS" in args[-1]:
                    if self.fail == "nuqta":
                        raise subprocess.CalledProcessError(1, args)
                    return b"NUQTA 4B PASS"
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
    assert host.override.read_bytes() == host.before.replace(OLD.encode(), NEW.encode()).replace(
        update.LEGACY_CONFIG.encode(), update.MODEL_CONFIG.encode()
    )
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


def test_stage_detects_candidate_model_configuration_drift(host: Host) -> None:
    update.main("stage")
    path = host.root / update.MODEL_CONFIG
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="runtime changed"):
        update.main("activate")
    assert host.override.read_bytes() == host.before and not host.switches


def test_nuqta_stage_uses_private_service_and_supports_rollback(host: Host) -> None:
    settings = json.loads((host.root / update.MODEL_CONFIG).read_text())
    settings["ocr"] = {"arabicBook": {"apiBase": "http://nuqta-ocr:8080/v1", "modelId": "nuqta-arabic-ocr-4b"}}
    (host.root / update.NUQTA_CONFIG).write_text(json.dumps(settings))
    update.main("stage")
    folder = update.read_release(host.root / "updates" / "candidate")
    after = (folder / "after.yml").read_bytes()
    assert update.NUQTA_CONFIG.encode() in after and b"pdf_egress" not in after
    update.main("activate")
    assert update.NUQTA_CONFIG.encode() in host.override.read_bytes()
    update.main("rollback")
    assert host.override.read_bytes() == host.before


def test_nuqta_backend_failure_stops_stage(host: Host) -> None:
    settings = json.loads((host.root / update.MODEL_CONFIG).read_text())
    settings["ocr"] = {"arabicBook": {"apiBase": "http://nuqta-ocr:8080/v1", "modelId": "nuqta-arabic-ocr-4b"}}
    (host.root / update.NUQTA_CONFIG).write_text(json.dumps(settings))
    host.fail = "nuqta"
    with pytest.raises(subprocess.CalledProcessError):
        update.main("stage")
    assert not host.builds and not host.switches and host.override.read_bytes() == host.before


@pytest.mark.parametrize("with_vllm", [False, True])
def test_external_nuqta_enables_egress_and_preserves_env_files(host: Host, with_vllm: bool) -> None:
    settings = json.loads((host.root / update.MODEL_CONFIG).read_text())
    settings["ocr"] = {"arabicBook": {"apiBase": "https://ocr.example.test/nuqta/v1", "modelId": "nuqta-4b",
                                      "revision": "test-revision", "apiKeyEnv": "NUQTA_API_KEY", "apiDialect": "vllm"}}
    (host.root / update.EXTERNAL_NUQTA_CONFIG).write_text(json.dumps(settings))
    env = host.root / update.NUQTA_ENV
    env.write_text("NUQTA_API_KEY=fixture-token\n")
    env.chmod(0o600)
    if with_vllm:
        env = host.root / update.VLLM_ENV
        env.write_text("OPENAI_API_KEY=fixture-key\n")
        env.chmod(0o600)
    update.main("stage")
    folder = update.read_release(host.root / "updates" / "candidate")
    after = (folder / "after.yml").read_bytes()
    selected = update.EXTERNAL_NUQTA_VLLM_CONFIG if with_vllm else update.EXTERNAL_NUQTA_CONFIG
    assert selected.encode() in after and b"pdf_egress" in after
    assert after.count(b"    env_file:") == 1
    files = yaml.safe_load(after)["services"]["pdf"]["env_file"]
    assert files == (["./vllm.env", "./nuqta.env"] if with_vllm else ["./nuqta.env"])
    assert b"fixture-token" not in after
    update.main("activate")
    assert host.image == NEW
    update.main("rollback")
    assert host.override.read_bytes() == host.before


def test_external_nuqta_missing_key_prevents_staging(host: Host) -> None:
    settings = json.loads((host.root / update.MODEL_CONFIG).read_text())
    settings["ocr"] = {"arabicBook": {"apiBase": "https://ocr.example.test/v1", "modelId": "nuqta-4b",
                                      "revision": "test-revision", "apiKeyEnv": "NUQTA_API_KEY"}}
    (host.root / update.EXTERNAL_NUQTA_CONFIG).write_text(json.dumps(settings))
    with pytest.raises(RuntimeError, match="nuqta.env"):
        update.main("stage")
    assert not host.builds and not host.switches


def test_update_from_previous_versioned_model_and_rollback(host: Host) -> None:
    previous_config = host.root / update.PREVIOUS_CONFIG
    previous_config.write_text('{"version": 1}')
    host.before = host.before.replace(update.LEGACY_CONFIG.encode(), update.PREVIOUS_CONFIG.encode())
    host.override.write_bytes(host.before)
    update.main("update")
    assert update.MODEL_CONFIG.encode() in host.override.read_bytes()
    update.main("rollback")
    assert host.override.read_bytes() == host.before
    assert previous_config.read_text() == '{"version": 1}'


def test_vllm_egress_uses_separate_config_and_rolls_back(host: Host) -> None:
    env = host.root / update.VLLM_ENV
    env.write_text("OPENAI_API_KEY=fixture-key\n")
    env.chmod(0o600)
    update.main("stage")
    assert host.override.read_bytes() == host.before
    config = json.loads((host.root / update.VLLM_CONFIG).read_text())
    assert config["vllm"] == {"enabled": True, "provider": "openai", "model": "gpt-6.1-terra",
                             "pageContext": True, "timeout": 120}
    update.main("activate")
    contents = host.override.read_text()
    assert "s3dyeh-pdf-egress" in contents and "./vllm.env" in contents
    assert update.VLLM_CONFIG in contents
    update.main("rollback")
    assert host.override.read_bytes() == host.before


@pytest.mark.parametrize("existing", [
    "    env_file: [./vllm.env]\n",
    "    env_file: ./vllm.env\n",
    "    env_file:\n      - ./vllm.env\n",
    "    env_file: [./other.env]\n",
    "    env_file: ./other.env\n",
    "    env_file:\n      - path: ./other.env\n        required: false\n",
])
def test_staging_vllm_preserves_existing_env_files(host: Host, existing: str) -> None:
    env = host.root / update.VLLM_ENV
    env.write_text("OPENAI_API_KEY=fixture-key\n")
    env.chmod(0o600)
    host.before = host.before.replace(b"    networks: [pdf_only]\n", existing.encode() + b"    networks: [pdf_only]\n")
    host.override.write_bytes(host.before)
    update.main("stage")
    folder = update.read_release(host.root / "updates" / "candidate")
    after = (folder / "after.yml").read_bytes()
    assert after.count(b"    env_file:") == 1
    assert after.count(b"./vllm.env") == 1
    assert update.enable_egress(after) == after
    service = yaml.safe_load(after)["services"]["pdf"]
    files = service["env_file"]
    if not isinstance(files, list):
        files = [files]
    paths = [entry["path"] if isinstance(entry, dict) else entry for entry in files]
    assert "./vllm.env" in paths
    if "./other.env" in existing:
        assert paths == ["./other.env", "./vllm.env"]
    assert host.override.read_bytes() == host.before and not host.switches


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
