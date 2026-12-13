"""S1 音源分离模块（纯 CPU 优化版 Demucs htdemucs_6s）。"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
import torch

from stages.sep.model import NAME, prepare_model
from utils_io import load_config, read_wav_safe, save_json, write_wav_safe


def run_separation(
    input_wav: Path,
    out_dir: Path,
    threads: int | None = None,
    progress_file: Path | None = None,
) -> dict:
    cfg = load_config()["cpu"]
    num_threads = threads or int(cfg.get("torch_threads", 8))
    torch.set_num_threads(max(1, num_threads))
    os.environ["OMP_NUM_THREADS"] = str(max(1, num_threads))
    os.environ["MKL_NUM_THREADS"] = str(max(1, num_threads))

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model_name = str(cfg.get("demucs_model", "htdemucs_6s"))
    local_repo = PROJECT_ROOT / ".models" / "demucs"
    overlap = float(cfg.get("demucs_overlap", 0.1))
    shifts = int(cfg.get("demucs_shifts", 1))
    segment = float(cfg.get("demucs_segment", 7))
    analysis_sr = int(cfg.get("analysis_sr", 22050))

    t0 = time.perf_counter()
    print(f"[S1] 加载 Demucs 模型: {model_name} (CPU 线程={num_threads})", flush=True)
    if model_name == NAME:
        model = get_model(model_name, repo=prepare_model())
    elif (local_repo / f"{model_name}.yaml").is_file():
        model = get_model(model_name, repo=local_repo)
    else:
        model = get_model(model_name)
    model.cpu()
    model.eval()

    target_sr = int(model.samplerate)
    audio, _ = read_wav_safe(input_wav, target_sr=target_sr, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    elif audio.shape[0] == 1:
        audio = np.concatenate([audio, audio], axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    wav = torch.from_numpy(audio.astype(np.float32))
    ref = wav.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    wav_norm = (wav - mean) / std

    # htdemucs 的最大训练 segment 一般约 7.8s，超出则不传或限制在模型上限内
    max_seg = getattr(model, "max_allowed_segment", getattr(model, "segment", None))
    use_seg = segment
    if max_seg is not None:
        use_seg = min(float(segment), float(max_seg))

    # Use completed model segments, not a timer, for long-track progress.
    stride = int((1 - overlap) * int(target_sr * use_seg))
    last_percent = -1

    def progress(event):
        nonlocal last_percent
        if progress_file is None or event["state"] != "end":
            return
        repeats = max(1, shifts)
        before = event["model_idx_in_bag"] * repeats + event["shift_idx"]
        current = min(1.0, (event["segment_offset"] + stride) / wav.shape[-1])
        percent = int(100 * (before + current) / (event["models"] * repeats))
        if percent > last_percent:
            try:
                save_json(progress_file, {"percent": percent})
                last_percent = percent
            except OSError:
                # Progress is optional. A busy status file must not abort inference.
                pass

    print(f"[S1] 开始分离音轨 (overlap={overlap}, shifts={shifts}, segment={use_seg:.1f}s)...", flush=True)
    # Demucs chooses an input offset at random. S1 owns this child process.
    random.seed(int(cfg.get("demucs_seed", 0)))
    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm[None],
            device="cpu",
            shifts=shifts,
            split=True,
            overlap=overlap,
            progress=progress_file is None,
            callback=progress if progress_file else None,
            num_workers=0,
            segment=use_seg,
        )[0]
        sources = sources * std + mean

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_paths: dict[str, str] = {}
    for stem_name, stem_tensor in zip(model.sources, sources):
        mono_44k = stem_tensor.cpu().numpy().mean(axis=0)
        if analysis_sr != target_sr:
            mono_out = librosa.resample(mono_44k, orig_sr=target_sr, target_sr=analysis_sr)
            out_sr = analysis_sr
        else:
            mono_out = mono_44k
            out_sr = target_sr
        stem_file = out_dir / f"{stem_name}.wav"
        write_wav_safe(stem_file, mono_out, out_sr)
        stem_paths[stem_name] = str(stem_file)

    elapsed = time.perf_counter() - t0
    meta = {
        "model": model_name,
        "sample_rate": analysis_sr,
        "stems": stem_paths,
        "elapsed_sec": round(elapsed, 2),
    }
    save_json(out_dir / "stems_meta.json", meta)
    print(f"[S1] 分离完成，耗时 {elapsed:.1f}s", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="S1 音源分离 (CPU 优化)")
    parser.add_argument("--input", required=True, type=Path, help="输入标准 WAV 文件")
    parser.add_argument("--out-dir", required=True, type=Path, help="输出音轨目录")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU 线程数")
    parser.add_argument("--progress-file", type=Path, help="向调度进程报告已完成的分离进度")
    args = parser.parse_args()
    run_separation(args.input, args.out_dir, threads=args.threads, progress_file=args.progress_file)


if __name__ == "__main__":
    main()
