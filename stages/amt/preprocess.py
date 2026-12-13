"""S0 预处理模块：音频转码标准化、快速预览截断与指纹计算（严格区分分离模式防止缓存污染）。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import compute_file_sha1, convert_to_standard_wav, read_wav_safe, save_json


def preprocess_audio(
    src_audio: Path,
    job_dir: Path,
    preview_seconds: float | None = None,
    skip_separation: bool = False,
) -> dict:
    """将输入音频转为标准 44.1kHz 双声道 WAV 并生成隔离指纹。"""
    if not src_audio.exists():
        raise FileNotFoundError(f"找不到输入音频文件: {src_audio}")

    job_dir.mkdir(parents=True, exist_ok=True)
    input_wav = job_dir / "input.wav"
    convert_to_standard_wav(
        src_path=src_audio,
        dst_path=input_wav,
        sr=44100,
        channels=2,
        max_seconds=preview_seconds,
    )

    y, sr = read_wav_safe(input_wav, target_sr=None, mono=True)
    duration_s = round(float(len(y)) / sr, 3)
    sep_tag = "bypass" if skip_separation else "demucs6s_v2"
    salt = f"preview={preview_seconds or 'full'}|sep={sep_tag}"
    fingerprint = compute_file_sha1(input_wav, extra_salt=salt)

    info = {
        "original_filename": src_audio.name,
        "input_wav": str(input_wav),
        "duration_s": duration_s,
        "sample_rate": sr,
        "preview_seconds": preview_seconds,
        "skip_separation": skip_separation,
        "fingerprint": fingerprint,
    }
    save_json(job_dir / "preprocess.json", info)
    return info
