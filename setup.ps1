# 一键环境安装脚本 (Windows PowerShell)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== 吉他自动扒谱工具 · 环境初始化 ===" -ForegroundColor Cyan

if (-not (Test-Path "$Root\.venv-sep\Scripts\python.exe")) {
    Write-Host "[1/4] 创建音源分离虚拟环境 (.venv-sep)..."
    py -3.11 -m venv "$Root\.venv-sep"
}

Write-Host "[2/4] 安装 CPU 版 PyTorch、Demucs 与 Beat This!..."
& "$Root\.venv-sep\Scripts\python.exe" -m pip install --upgrade pip
& "$Root\.venv-sep\Scripts\pip.exe" install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cpu
& "$Root\.venv-sep\Scripts\pip.exe" install demucs soundfile pyyaml imageio-ffmpeg librosa
try {
    & "$Root\.venv-sep\Scripts\pip.exe" install https://github.com/CPJKU/beat_this/archive/main.zip
} catch {
    Write-Warning "Beat This! 安装失败，运行时将自动回退使用 librosa 节拍检测。"
}

Write-Host "[3/4] 配置本地 FFmpeg 二进制..."
& "$Root\.venv-sep\Scripts\python.exe" -c "import shutil, pathlib, imageio_ffmpeg; exe = pathlib.Path(imageio_ffmpeg.get_ffmpeg_exe()); dst = pathlib.Path(r'$Root\bin\ffmpeg.exe'); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(exe, dst); print('FFmpeg 已就绪:', dst)"

if (-not (Test-Path "$Root\.venv-amt\Scripts\python.exe")) {
    Write-Host "[4/4] 创建转录与编排虚拟环境 (.venv-amt)..."
    py -3.11 -m venv "$Root\.venv-amt"
}
& "$Root\.venv-amt\Scripts\python.exe" -m pip install --upgrade pip
& "$Root\.venv-amt\Scripts\pip.exe" install onnxruntime basic-pitch librosa soundfile numpy scipy pyyaml fastapi uvicorn python-multipart imageio-ffmpeg pytest

Write-Host "`n环境安装全部完成！" -ForegroundColor Green
Write-Host "命令行出谱: .\run.ps1 你的歌曲.mp3 -Preview"
Write-Host "启动网页版: .\start_web.ps1"
