"""Validate multipart uploads before they enter the persistent job queue."""

from __future__ import annotations

import re
import shutil
import unicodedata
import uuid
from pathlib import Path

from fastapi import HTTPException
from starlette.datastructures import FormData, UploadFile

from .storage import Library

AUDIO_FORMATS = (".mp3", ".wav", ".flac", ".m4a")


def _matches(header: bytes, suffix: str) -> bool:
    if suffix == ".mp3":
        return header[:3] == b"ID3" or (len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224)
    if suffix == ".wav":
        return header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE"
    if suffix == ".flac":
        return header.startswith(b"fLaC")
    return suffix == ".m4a" and header[4:8] == b"ftyp"


def _flag(form: FormData, key: str) -> bool:
    flag = str(form.get(key, "false")).lower()
    if flag in ("true", "1", "on"):
        return True
    if flag in ("false", "0", "off"):
        return False
    raise HTTPException(422, "出谱选项无效。")


def title_from_name(filename: str) -> str:
    name = filename.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
    name = "".join(
        c for c in unicodedata.normalize("NFC", name) if not unicodedata.category(c).startswith("C")
    )
    return re.sub(r'[<>:"|?*]', "", " ".join(name.split())).strip(" .")[:100] or "未命名录音"


def save_upload(library: Library, owner: str, form: FormData) -> str:
    settings = library.settings
    file = form.get("file")
    if not isinstance(file, UploadFile) or not file.filename or not file.size:
        raise HTTPException(422, "请选择非空音频文件。")
    if file.size > settings.max_upload_bytes:
        raise HTTPException(413, f"音频不能超过 {settings.max_upload_mb} MB。")
    mode = form.get("prefer_mode", "auto")
    if mode not in ("auto", "guitar", "lead"):
        raise HTTPException(422, "请选择智能识别、弹唱或独奏模式。")
    preview, skip = _flag(form, "preview"), _flag(form, "skip_separation")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in AUDIO_FORMATS or not _matches(file.file.read(16), suffix):
        raise HTTPException(415, "文件格式不匹配，请上传有效的 MP3、WAV、FLAC 或 M4A 音频。")
    file.file.seek(0)
    job_id = uuid.uuid4().hex
    directory = settings.job_dir(owner, job_id)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        with (directory / ("upload" + suffix)).open("xb") as out:
            shutil.copyfileobj(file.file, out, length=1024 * 1024)
        library.enqueue(owner, job_id, title_from_name(file.filename), suffix, preview, mode, skip)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return job_id
