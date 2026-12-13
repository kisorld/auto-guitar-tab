"""Prepare the pinned CPU separation model before giving it to Demucs."""

from __future__ import annotations

import hashlib
import tempfile
import time
import urllib.request
from pathlib import Path

NAME = "htdemucs_6s"
FILENAME = "5c90dfd2-34c22ccb.th"
URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + FILENAME
SHA256 = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
REPO = Path(__file__).resolve().parents[2] / ".models" / "demucs"
MANIFEST = "models: ['5c90dfd2']\n"


def _validate(path: Path) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"模型校验失败，请将损坏的文件移出后重新安装。文件位置 {path}")


def _download(directory: Path) -> None:
    # Never expose a partial model to another running CLI or web process.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urllib.request.urlopen(URL, timeout=90) as source, path.open("wb") as out:
            while block := source.read(1024 * 1024):
                out.write(block)
                if out.tell() > 56_000_000:
                    raise ValueError("模型下载大小异常")
        _validate(path)
        path.replace(directory / FILENAME)
    finally:
        path.unlink(missing_ok=True)


def prepare_model(directory: Path = REPO, *, download: bool = True) -> Path:
    model = directory / FILENAME
    if not model.is_file():
        if not download:
            raise FileNotFoundError("缺少 Demucs 模型，请先运行安装脚本。")
        directory.mkdir(exist_ok=True, parents=True)
        print(f"正在下载 {NAME} 模型（约 53 MB）…", flush=True)
        for attempt in range(3):
            try:
                _download(directory)
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"模型下载失败。请检查网络或手动下载 {URL} 到 {model}。") from exc
                time.sleep(2**attempt)
    _validate(model)
    manifest = directory / f"{NAME}.yaml"
    if not manifest.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(MANIFEST.encode())
        Path(tmp.name).replace(manifest)
    if manifest.read_text("utf-8").strip() != MANIFEST.strip():
        raise ValueError(f"模型配置与默认模型不匹配，请检查 {manifest}")
    return directory
