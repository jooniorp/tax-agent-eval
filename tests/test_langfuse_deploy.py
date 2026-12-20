import importlib.util
import re
from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parent.parent / "deploy" / "langfuse"
COMPOSE = DEPLOY / "docker-compose.yml"
pytestmark = pytest.mark.skipif(not COMPOSE.exists(), reason="deploy/ is not part of the Docker image")


def _make_env():
    spec = importlib.util.spec_from_file_location("make_env", DEPLOY / "make_env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(text: str) -> dict:
    return dict(line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#"))


def test_make_env_writes_random_hex_secrets_and_never_overwrites(tmp_path):
    mod = _make_env()
    target = tmp_path / ".env"
    assert mod.write_env(target) is True
    values = _parse(target.read_text(encoding="utf-8"))
    assert set(values) == set(mod.SECRETS)
    assert all(re.fullmatch(r"[0-9a-f]+", v) for v in values.values())          # hex: safe inside URLs and shell
    assert len(values["ENCRYPTION_KEY"]) == 64                                  # Langfuse wants 32 bytes as hex
    assert len(set(values.values())) == len(values)                             # no secret reused
    first = target.read_text(encoding="utf-8")
    assert mod.write_env(target) is False and target.read_text(encoding="utf-8") == first   # left unchanged
    assert _parse(mod.make_env_text()) != values                                # a new run draws new values


def test_compose_has_six_services_and_publishes_only_web_and_minio_on_localhost():
    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert set(compose["services"]) == {"langfuse-web", "langfuse-worker", "clickhouse", "minio", "redis", "postgres"}
    published = {name: [str(p) for p in service.get("ports", [])] for name, service in compose["services"].items()}
    for name, ports in published.items():
        for port in ports:
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port} to every interface"
    # the databases and the worker talk over the compose network; nothing else needs a host port
    assert {name for name, ports in published.items() if ports} == {"langfuse-web", "minio"}


def test_compose_pins_images_and_keeps_secrets_out_of_the_file():
    text = COMPOSE.read_text(encoding="utf-8")
    compose = yaml.safe_load(text)
    for name, service in compose["services"].items():
        image = service["image"]
        assert "@sha256:" in image or re.search(r":[0-9][^:]*$", image), f"{name} image is not pinned: {image}"
        assert not image.endswith(":latest"), name
    assert ":-" not in text, "a ${VAR:-default} would let a secret fall back to a guessable default"
    mod = _make_env()
    used = set(re.findall(r"\$\{([A-Z_]+):\?", text))
    assert used and used <= set(mod.SECRETS), used - set(mod.SECRETS)            # make_env.py creates every variable compose requires
    web = compose["services"]["langfuse-web"]["environment"]
    assert web["TELEMETRY_ENABLED"] == "false"                                  # nothing leaves this machine
