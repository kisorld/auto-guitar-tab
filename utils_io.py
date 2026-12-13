"""通用文件读写、FFmpeg 路径定位与中文路径安全工具。"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def ensure_ffmpeg_in_path() -> str:
    """确保 ffmpeg 在 PATH 中（优先使用项目 bin 目录，其次系统/WinGet/imageio-ffmpeg）。"""
    local_bin = PROJECT_ROOT / "bin"
    if local_bin.exists():
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if str(local_bin) not in path_entries:
            os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    winget_links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links"
    if winget_links.exists():
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if str(winget_links) not in path_entries:
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(winget_links)

    found = shutil.which("ffmpeg")
    if found:
        return found

    # 尝试从 imageio_ffmpeg 获取自带二进制并拷贝/链接到 bin/ffmpeg.exe
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if exe.exists():
            local_bin.mkdir(parents=True, exist_ok=True)
            target = local_bin / "ffmpeg.exe"
            if not target.exists():
                shutil.copy2(exe, target)
            os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
            return str(target)
    except Exception:
        pass

    raise RuntimeError("未找到 ffmpeg，请先运行 setup.ps1 完成环境安装。")


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置文件（若未安装 PyYAML 则使用简易解析回退）。"""
    path = config_path or (PROJECT_ROOT / "config.yaml")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        return _parse_simple_yaml(text)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """无第三方依赖的轻量级嵌套 YAML 解析回退。"""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val = line.strip().partition(":")
        key = key.strip()
        val = val.strip()
        while len(stack) > 1 and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not val:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _coerce_scalar(val)
    return root


def _coerce_scalar(val: str) -> Any:
    if val.startswith("[") and val.endswith("]"):
        items = [x.strip() for x in val[1:-1].split(",") if x.strip()]
        return [_coerce_scalar(x) for x in items]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def compute_file_sha1(path: Path, extra_salt: str = "") -> str:
    """计算音频文件指纹（加上预览时长等参数作为缓存键）。"""
    h = hashlib.sha1()
    if extra_salt:
        h.update(extra_salt.encode("utf-8"))
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:16]


def read_wav_safe(path: Path, target_sr: int | None = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """通过 Python 文件句柄安全读取中文路径下的 WAV 音频。"""
    import soundfile as sf

    with open(path, "rb") as f:
        audio, sr = sf.read(f, dtype="float32", always_2d=True)

    if mono:
        y = np.mean(audio, axis=1)
    else:
        y = audio.T  # (channels, samples)

    if target_sr is not None and sr != target_sr:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return y, sr


def write_wav_safe(path: Path, y: np.ndarray, sr: int) -> None:
    """通过 Python 文件句柄安全写入中文路径下的 WAV 音频。"""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    data = y
    if data.ndim == 2 and data.shape[0] <= 2 and data.shape[1] > 2:
        data = data.T
    with open(path, "wb") as f:
        sf.write(f, data, sr, subtype="PCM_16", format="WAV")


def convert_to_standard_wav(
    src_path: Path,
    dst_path: Path,
    sr: int = 44100,
    channels: int = 2,
    max_seconds: float | None = None,
) -> None:
    """使用 ffmpeg 将任意输入音频转为标准 WAV（支持预览截断与中文路径）。"""
    ffmpeg_exe = ensure_ffmpeg_in_path()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_path)]
    if max_seconds is not None and max_seconds > 0:
        cmd += ["-t", f"{max_seconds:.2f}"]
    cmd += ["-ar", str(sr), "-ac", str(channels), "-c:a", "pcm_s16le", str(dst_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg 转码失败: {res.stderr.strip()}")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
