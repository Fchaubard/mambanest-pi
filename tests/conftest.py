import importlib.util
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("MAMBANEST_SOURCE", "MAMBANEST_CACHE", "MAMBANEST_OFFLINE", "MAMBANEST_MIN_FREE_GB", "MAMBANEST_CACHE_GB", "MAMBANEST_PI", "MAMBANEST_TOOLS", "MAMBANEST_CWD"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def web(tmp_path):
    """serve(**hooks) -> (base url, handler class) for the folder tmp_path / "www", under GitHub's release path."""
    rs = load_script("range_server")
    root = tmp_path / "www"
    root.mkdir()
    servers = []
    prefix = "/Fchaubard/mambanest-pi/releases/download/weights-v1"

    def serve(**hooks):
        srv = rs.make_server(root, prefix, 0, **hooks)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}{prefix}", srv.RequestHandlerClass
    serve.root = root
    yield serve
    for s in servers:
        s.shutdown()
        s.server_close()
