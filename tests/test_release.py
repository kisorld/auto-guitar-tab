from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path, PurePosixPath

from scripts.build_release import GENERATED, ROOT, SOURCES, source_bytes


def test_release_manifest_is_complete_and_excludes_runtime_data():
    assert len(set(SOURCES)) == len(SOURCES)
    for name in SOURCES:
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts
        assert not {"jobs", "cache", "data", "soundfonts", ".models", ".git"} & set(path.parts)
        assert path.suffix not in (".wav", ".log", ".sqlite3", ".th", ".sf2", ".env")
        assert (ROOT / path).is_file()
    assert len(GENERATED) == 2
    assert all(name.endswith(".sf2") for name in GENERATED)
    for folder in ("web", "arrangers", "exporters", "stages", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            assert path.relative_to(ROOT).as_posix() in SOURCES
    assert b"\r\n" in source_bytes("start.cmd")


def test_occupied_port_is_never_taken_over(tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        other.settimeout(3)
        address = other.getsockname()
        result = subprocess.run(
            [sys.executable, "-X", "utf8", ROOT / "scripts/serve.py", "--port", str(address[1])],
            capture_output=True,
            cwd=tmp_path,
            timeout=30,
        )
        assert result.returncode == 1
        assert b"start.cmd --port" in result.stderr
        with socket.create_connection(address, timeout=3) as client:
            with other.accept()[0] as server:
                client.sendall(b"still here")
                assert server.recv(32) == b"still here"
    assert not (Path(tmp_path) / "data").exists()
