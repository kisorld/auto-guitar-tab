"""S0 预处理模块：音频转码标准化、快速预览截断与指纹计算（严格区分分离模式防止缓存污染）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import soundfile as sf

from utils_io import AudioInputError, audio_fingerprint, convert_to_standard_wav, load_config, save_json


def preprocess_audio(
    src_audio: Path,
    job_dir: Path,
    preview_seconds: float | None = None,
    skip_separation: bool = False,
    duration_limit: int | None = None,
) -> dict:
    """将输入音频转为标准 44.1kHz 双声道 WAV 并生成隔离指纹。"""
    if not src_audio.exists():
        raise FileNotFoundError(f"找不到输入音频文件: {src_audio}")

    job_dir.mkdir(parents=True, exist_ok=True)
    input_wav = job_dir / "input.wav"
    # Decode at most one second past the Web limit so an oversized track is
    # reported instead of silently truncated. CLI full tracks stay unlimited.
    cutoff = preview_seconds
    if duration_limit is not None:
        cutoff = min(preview_seconds or duration_limit + 1, duration_limit + 1)
    convert_to_standard_wav(
        src_path=src_audio,
        dst_path=input_wav,
        sr=44100,
        channels=2,
        max_seconds=cutoff,
        web_input=duration_limit is not None,
    )

    with sf.SoundFile(input_wav) as decoded:
        sr = decoded.samplerate
        duration_s = decoded.frames / sr
        if duration_limit is not None and duration_s > duration_limit:
            raise AudioInputError(f"音频超过 {duration_limit} 秒，请剪短或使用快速预览。")
        if duration_s < 1:
            raise AudioInputError("音频过短，请选择至少 1 秒的有效录音。")
        if not any(abs(block).max() > 1e-4 for block in decoded.blocks(blocksize=65536)):
            raise AudioInputError("没有检测到声音，请检查录音音量。")
    duration_s = round(duration_s, 3)
    salt = json.dumps([5, preview_seconds, skip_separation, load_config()["cpu"]], sort_keys=True)
    fingerprint = audio_fingerprint(input_wav, extra_salt=salt)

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
