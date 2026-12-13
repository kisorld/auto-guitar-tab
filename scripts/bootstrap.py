"""Install or check the two isolated Python 3.11 CPU environments."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AMT = ROOT / ".venv-amt"
SEP = ROOT / ".venv-sep"
READY = AMT / ".agt-ready"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def command(*args):
    subprocess.run(args, check=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})


def python(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def installer(env: Path, use_pip: bool, check_only: bool):
    exe = python(env)
    if not exe.exists():
        if check_only:
            raise FileNotFoundError(f"缺少环境 {env.name}，请先运行安装脚本。")
        print(f"创建 {env.name} …", flush=True)
        venv.create(env, with_pip=True)
    command(
        exe, "-c", "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 'Python 3.11 required')"
    )
    if not use_pip and (uv := shutil.which("uv")):
        return [uv, "pip", "install", "--python", exe]
    return [exe, "-m", "pip", "install", "--disable-pip-version-check"]


def check_environments(check_model: bool):
    print("检查 Web 服务、FFmpeg 和 Basic Pitch ONNX 推理…", flush=True)
    command(
        python(AMT),
        "-c",
        """
from subprocess import run, DEVNULL
import numpy as np
import web.server, uvicorn
from utils_io import ensure_ffmpeg_in_path
from stages.amt.transcribe import basic_pitch_model
model = basic_pitch_model()
from basic_pitch.constants import AUDIO_N_SAMPLES
run([ensure_ffmpeg_in_path(), '-version'], stdout=DEVNULL, check=True)
outputs = model.predict(np.zeros((1, AUDIO_N_SAMPLES, 1), dtype=np.float32))
assert outputs['note'].shape[-1] == 88
""",
    )
    print("检查 Demucs 与 PyTorch CPU…", flush=True)
    command(
        python(SEP),
        "-c",
        """
import torch, torchaudio, librosa
from demucs.pretrained import get_model
from stages.sep.model import prepare_model, NAME
assert torch.zeros(1).device.type == 'cpu'
"""
        + (
            "assert 'guitar' in get_model(NAME, repo=prepare_model(download=False)).sources"
            if check_model
            else ""
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="also install testing tools")
    parser.add_argument(
        "--skip-model", action="store_true", help="defer the model download until first separation"
    )
    parser.add_argument("--pip", action="store_true", help="use pip even if uv is available")
    parser.add_argument(
        "--check", action="store_true", help="verify an existing installation without downloading"
    )
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        parser.error("Please run with 64-bit Python 3.11 (Windows: py -3.11 scripts/bootstrap.py)")
    if not args.check:
        READY.unlink(missing_ok=True)
    amt = installer(AMT, args.pip, args.check)
    sep = installer(SEP, args.pip, args.check)
    if not args.check:
        print("安装音符识别与 Web 服务依赖…", flush=True)
        command(*amt, "-r", "requirements-amt.txt", *(["-r", "requirements-dev.txt"] if args.dev else []))
        # Basic Pitch's Python 3.11 metadata pulls in TensorFlow even for the ONNX backend.
        command(*amt, "--no-deps", "-r", "requirements-onnx.txt")
        print("安装 CPU 音轨分离依赖…", flush=True)
        if sys.platform in ("win32", "linux") and platform.machine().lower() in ("amd64", "x86_64"):
            command(*sep, "torch==2.5.1+cpu", "torchaudio==2.5.1+cpu", "--index-url", CPU_INDEX)
        command(*sep, "-r", "requirements-sep.txt")
    if not args.skip_model:
        from stages.sep.model import prepare_model

        prepare_model(download=not args.check)
    check_environments(not args.skip_model)
    if not args.check:
        READY.write_text("OK\n", encoding="ascii")
    print("环境检查通过。Windows 下双击 start.cmd 启动弦谱。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"初始化失败，请检查上方提示后重试。\n{exc}")
