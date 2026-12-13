"""S2 节拍与强拍分析模块：支持慢歌倍速(Double-time)自动纠错与基于和声/低音变化的小节强拍对齐。"""
from __future__ import annotations

import argparse
import sys
import time
from importlib.util import find_spec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
from scipy import signal as sp_signal

from utils_io import read_wav_safe, save_json


def _estimate_bar_phase_by_harmony_and_bass(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray,
    onset_env: np.ndarray,
    beats_per_bar: int = 4,
) -> int:
    """结合和声变化率(Chroma Flux)与低频底鼓/贝斯起音挑选真正的每小节第一拍（避免把2、4拍军鼓当强拍）。"""
    if len(beat_frames) < beats_per_bar:
        return 0

    hop = 512
    # 1. 每个节拍点处的和声变化幅度（和弦绝大多数在小节第1拍切换）
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    n_b = len(beat_frames)
    b_frames_clamped = np.clip(beat_frames, 0, chroma.shape[1] - 1)

    beat_chroma = np.zeros((12, n_b), dtype=float)
    for i in range(n_b):
        f0 = int(b_frames_clamped[i])
        f1 = int(b_frames_clamped[i + 1]) if i + 1 < n_b else chroma.shape[1]
        if f1 <= f0:
            f1 = min(chroma.shape[1], f0 + 1)
        vec = np.mean(chroma[:, f0:f1], axis=1)
        beat_chroma[:, i] = vec / (np.linalg.norm(vec) + 1e-8)

    chroma_flux = np.zeros(n_b, dtype=float)
    for i in range(1, n_b):
        chroma_flux[i] = 1.0 - float(np.dot(beat_chroma[:, i], beat_chroma[:, i - 1]))

    # 2. 低频 (<180Hz) 能量起音（底鼓与贝斯根音通常落在第1拍，军鼓在高频落在2/4拍）
    sos = sp_signal.butter(4, 180.0 / (sr * 0.5), btype="low", output="sos")
    y_low = sp_signal.sosfilt(sos, y).astype(np.float32)
    low_onset = librosa.onset.onset_strength(y=y_low, sr=sr, hop_length=hop)
    b_low = low_onset[np.clip(beat_frames, 0, len(low_onset) - 1)]
    b_low = b_low / (np.max(b_low) + 1e-8)

    b_full = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
    b_full = b_full / (np.max(b_full) + 1e-8)

    best_phase = 0
    best_score = -1e9
    for p in range(min(beats_per_bar, n_b)):
        # 小节第一拍 + 半小节第3拍的和声变化通常显著高于第2、4拍
        flux_p1 = float(np.mean(chroma_flux[p::beats_per_bar]))
        flux_odd = (
            float(np.mean(chroma_flux[(p + 1) % beats_per_bar :: 2])) if n_b > 2 else 0.0
        )
        low_p1 = float(np.mean(b_low[p::beats_per_bar]))
        full_p1 = float(np.mean(b_full[p::beats_per_bar]))
        score = 2.2 * (flux_p1 - 0.5 * flux_odd) + 1.2 * low_p1 + 0.3 * full_p1
        if score > best_score:
            best_score = score
            best_phase = p
    return best_phase


def _maybe_halve_double_tempo(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray,
    onset_env: np.ndarray,
) -> np.ndarray:
    """检测抒情慢歌是否被误判为双倍速（例如 68 BPM 误判为 136 BPM），若是则按强拍相位折半。"""
    if len(beat_frames) < 12:
        return beat_frames

    hop = 512
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    diffs = np.diff(beat_times)
    valid = diffs[(diffs > 0.18) & (diffs < 2.0)]
    if len(valid) == 0:
        return beat_frames
    bpm = 60.0 / float(np.median(valid))

    # 典型误判区间：真实 54~78 BPM 的华语抒情慢歌常被节拍器按八分音符分解律动翻倍判成 108~156 BPM（如《开始懂了》58.8 -> 117.5 BPM）
    if not (106.0 <= bpm <= 158.0):
        return beat_frames

    # 计算相邻拍之间的和声变化率：真快歌（如 118 BPM 轻快流行）和声与低音律动切换频繁；
    # 而被翻倍的抒情慢歌（58 BPM -> 117 BPM）相邻八分拍和声高度静止
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    n_b = len(beat_frames)
    bf = np.clip(beat_frames, 0, chroma.shape[1] - 1)
    b_ch = np.zeros((12, n_b), dtype=float)
    for i in range(n_b):
        f0 = int(bf[i])
        f1 = int(bf[i + 1]) if i + 1 < n_b else chroma.shape[1]
        f1 = max(f0 + 1, min(chroma.shape[1], f1))
        v = np.mean(chroma[:, f0:f1], axis=1)
        b_ch[:, i] = v / (np.linalg.norm(v) + 1e-8)

    chroma_flux = np.zeros(n_b, dtype=float)
    for i in range(1, n_b):
        chroma_flux[i] = 1.0 - float(np.dot(b_ch[:, i], b_ch[:, i - 1]))
    adj_sim = 1.0 - float(np.mean(chroma_flux[1:]))

    # 106~122 BPM 区间需更严格和声稳定度 (>=0.865) 以保护真 118 BPM 轻快曲（如《我们俩》0.820）；
    # 123~158 BPM 区间采用 >=0.845 即可稳妥折半
    sim_thresh = 0.865 if bpm < 123.0 else 0.845
    if adj_sim >= sim_thresh:
        # 结合低频 (<180Hz) 底鼓/贝斯起音与和声切换点挑选真正的正拍序列，杜绝折半后落到反拍导致“拍子不协调”
        sos = sp_signal.butter(4, 180.0 / (sr * 0.5), btype="low", output="sos")
        y_low = sp_signal.sosfilt(sos, y).astype(np.float32)
        low_env = librosa.onset.onset_strength(y=y_low, sr=sr, hop_length=hop)
        b_low = low_env[np.clip(beat_frames, 0, len(low_env) - 1)]
        b_low = b_low / (np.max(b_low) + 1e-8)
        b_full = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
        b_full = b_full / (np.max(b_full) + 1e-8)

        even_score = 1.8 * float(np.mean(chroma_flux[0::2])) + 1.2 * float(np.mean(b_low[0::2])) + 0.4 * float(np.mean(b_full[0::2]))
        odd_score = 1.8 * float(np.mean(chroma_flux[1::2])) + 1.2 * float(np.mean(b_low[1::2])) + 0.4 * float(np.mean(b_full[1::2]))
        keep_offset = 0 if even_score >= odd_score else 1
        print(
            f"[S2] 检测到抒情慢歌双倍速特征 (初测 {bpm:.1f} BPM, 相邻拍和声相似度={adj_sim:.3f}) -> 自动折半并对齐正拍为 {bpm/2:.1f} BPM",
            flush=True,
        )
        return beat_frames[keep_offset::2]

    return beat_frames


def _complete_beat_grid(
    beats: np.ndarray,
    downbeats: np.ndarray,
    duration_s: float,
    *,
    extend_start: bool = True,
) -> tuple[list[float], list[float], float, list[int]]:
    """补齐开头/结尾节拍点并推断 BPM 与拍号。"""
    beats = np.unique(np.round(np.asarray(beats, dtype=float), 4))
    downbeats = np.unique(np.round(np.asarray(downbeats, dtype=float), 4))

    if len(beats) < 2:
        bpm = 90.0
        period = 60.0 / bpm
        grid = np.arange(0.0, duration_s + period, period)
        dbs = grid[::4]
        return [round(float(x), 4) for x in grid], [round(float(x), 4) for x in dbs], bpm, [4, 4]

    diffs = np.diff(beats)
    valid_diffs = diffs[(diffs > 0.25) & (diffs < 2.0)]
    period = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else float(np.median(diffs))
    period = max(0.30, min(1.5, period))
    bpm = round(60.0 / period, 1)

    beats_per_bar = 4
    if len(downbeats) >= 2:
        counts = []
        for i in range(len(downbeats) - 1):
            c = int(np.sum((beats >= downbeats[i] - 0.08) & (beats < downbeats[i + 1] - 0.08)))
            if 2 <= c <= 6:
                counts.append(c)
        if counts:
            med = int(round(float(np.median(counts))))
            beats_per_bar = 3 if med == 3 else 4

    first_beat = float(beats[0])
    prepend = []
    cur = first_beat - period
    while extend_start and cur >= 0.0:
        prepend.append(cur)
        cur -= period
    prepend.reverse()

    last_beat = float(beats[-1])
    append = []
    cur = last_beat + period
    while cur <= duration_s + period:
        append.append(cur)
        cur += period

    full_beats = np.array(prepend + beats.tolist() + append, dtype=float)

    if len(downbeats) >= 1:
        anchor_idx = int(np.argmin(np.abs(full_beats - float(downbeats[0]))))
    else:
        anchor_idx = 0
    first_bar_idx = anchor_idx % beats_per_bar
    bar_indices = list(range(first_bar_idx, len(full_beats), beats_per_bar))
    full_downbeats = full_beats[bar_indices]

    return (
        [round(float(x), 4) for x in full_beats],
        [round(float(x), 4) for x in full_downbeats],
        bpm,
        [beats_per_bar, 4],
    )


def _beats_with_beat_this(y: np.ndarray, sr: int, allow_download: bool = False) -> tuple[np.ndarray, np.ndarray]:
    import torch

    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    final_ckpt = ckpt_dir / "beat_this-final0.ckpt"
    small_ckpt = ckpt_dir / "beat_this-small0.ckpt"

    if final_ckpt.exists() and final_ckpt.stat().st_size > 70_000_000:
        ckpt_choice = "final0"
    elif small_ckpt.exists() and small_ckpt.stat().st_size > 5_000_000:
        ckpt_choice = "small0"
    elif allow_download:
        ckpt_choice = "small0"
    else:
        raise FileNotFoundError("本地无缓存 Beat This! 权重，启用增强版 librosa 节拍+和声强拍对齐引擎")

    from beat_this.inference import Audio2Beats

    a2b = Audio2Beats(checkpoint_path=ckpt_choice, device="cpu", dbn=False)
    beats, downbeats = a2b(y, sr)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def _regular_beat_grid(y: np.ndarray, sr: int, *, solo: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a pulse to consistent attacks. Isolated guitar can have a silent lead-in.

    Spectral flux has two comparable peaks per pluck (attack and release).
    Rising RMS measures only attacks. Reject variable-tempo or ambiguous input
    and leave the general case to the existing onset and chroma tracker.
    """
    hop = max(1, round(sr / 100))
    count = len(y) // hop
    if count < 200:
        return None
    frames = y[: count * hop].reshape(count, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    attack = np.maximum(0, rms - np.pad(rms, (4, 0))[:-4])
    if attack.max() < 1e-4:
        return None
    peaks = sp_signal.find_peaks(np.pad(attack, (1, 1)), distance=15, prominence=attack.max() * 0.35)[0] - 1
    times = peaks * (hop / sr)
    if len(times) < 9:
        return None
    if times[0] > 0.075 or times[-1] < len(y) / sr - 1.6:
        if not solo or len(times) < 12:
            return None
        # Do not trim a quieter intro or ending that the peak picker skipped.
        floor = rms.max() * 0.06
        if np.any(rms[:max(0, peaks[0] - 8)] > floor) or np.any(rms[peaks[-1] + 160:] > floor):
            return None

    gaps = np.diff(times)
    # Allow skipped pulses but require enough adjacent hits to identify the unit.
    short = np.percentile(gaps, 20)
    units = np.rint(gaps / short).astype(int)
    if not (0.16 <= short <= 1.2) or units.min() < 1 or units.max() > 3 or np.mean(units == 1) < 0.33:
        return None
    ticks = np.r_[0, np.cumsum(units)]
    period, offset = np.polyfit(ticks, times, 1)
    # Allow small differences in pluck timing only when both the local spacing
    # and the global pulse are stable. Keep rubato and swing on the general path.
    steady = solo and len(times) >= 12 and np.median(np.abs(gaps / (units * period) - 1)) < 0.10
    tolerance = min(0.090, 0.22 * period) if steady else 0.035
    if np.max(np.abs(times - (offset + ticks * period))) > tolerance:
        return None

    # Very fast pulses are eighth notes. At slower speeds, only halve with
    # evidence of recurring strong/weak accents, independent of the first hit.
    strength = attack[peaks]
    even = strength[ticks % 4 == 2]
    odd = strength[ticks % 2 == 1]
    accented = (len(even) >= 3 and len(odd) >= 3 and np.median(even) > np.median(odd) * 1.3)
    if period < 0.38 or (period < 0.58 and accented):
        period *= 2
    bpm = 60 / period
    if abs(bpm - round(bpm)) < 0.2:
        period = 60 / round(bpm)
    origin = max(0, offset - hop / sr) if solo and times[0] > 0.075 else 0.0
    beats = np.arange(origin, len(y) / sr, period)
    return beats, beats[::4]


def _beats_with_librosa(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    regular = _regular_beat_grid(y, sr)
    if regular is not None:
        return regular
    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=96.0)
    if len(beat_frames) < 4:
        t_val = float(np.atleast_1d(tempo)[0]) if tempo is not None else 96.0
        if t_val <= 0:
            t_val = 96.0
        period = 60.0 / t_val
        beats = np.arange(0.0, len(y) / sr + period, period)
        return beats, beats[::4]

    beat_frames = _maybe_halve_double_tempo(y, sr, beat_frames, onset_env)
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    best_phase = _estimate_bar_phase_by_harmony_and_bass(y, sr, beat_frames, onset_env, beats_per_bar=4)
    downbeats = beats[best_phase::4]
    return beats, downbeats


def run_beat_analysis(input_wav: Path, out_json: Path, threads: int = 2) -> dict:
    t0 = time.perf_counter()
    y, sr = read_wav_safe(input_wav, target_sr=22050, mono=True)
    duration_s = float(len(y)) / sr

    backend = "beat_this"
    try:
        if find_spec("beat_this") is None:
            raise ImportError("使用 librosa 分析节拍与强拍")
        import torch
        torch.set_num_threads(max(1, threads))
        raw_beats, raw_downbeats = _beats_with_beat_this(y, sr)
        if len(raw_beats) < 2:
            raise ValueError("检测节拍过少")
        hop = 512
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        bf_bt = librosa.time_to_frames(raw_beats, sr=sr, hop_length=hop)
        bf_fixed = _maybe_halve_double_tempo(y, sr, bf_bt, onset_env)
        if len(bf_fixed) != len(bf_bt):
            raw_beats = librosa.frames_to_time(bf_fixed, sr=sr, hop_length=hop)
            phase_bt = _estimate_bar_phase_by_harmony_and_bass(y, sr, bf_fixed, onset_env, beats_per_bar=4)
            raw_downbeats = raw_beats[phase_bt::4]
    except Exception as exc:
        backend = "librosa_enhanced"
        print(f"[S2] {exc}", flush=True)
        raw_beats, raw_downbeats = _beats_with_librosa(y, sr)

    return _save_grid(raw_beats, raw_downbeats, duration_s, backend, t0, out_json)


def try_regular_beats(y: np.ndarray, sr: int, out_json: Path) -> bool:
    """Reuse the already decoded solo track if strict pulse detection succeeds."""
    t0 = time.perf_counter()
    regular = _regular_beat_grid(y, sr, solo=True)
    if regular is None:
        return False
    _save_grid(*regular, len(y) / sr, "regular_pulses", t0, out_json)
    return True


def _save_grid(raw_beats, raw_downbeats, duration_s, backend, t0, out_json):
    beats, downbeats, bpm, time_sig = _complete_beat_grid(
        raw_beats, raw_downbeats, duration_s, extend_start=backend != "regular_pulses"
    )
    elapsed = time.perf_counter() - t0
    result = {
        "backend": backend,
        "duration_s": round(duration_s, 3),
        "bpm": bpm,
        "time_signature": time_sig,
        "beats": beats,
        "downbeats": downbeats,
        "elapsed_sec": round(elapsed, 2),
    }
    save_json(out_json, result)
    print(f"[S2] 节拍分析完成 ({backend}): BPM={bpm}, 拍号={time_sig[0]}/{time_sig[1]}, 耗时 {elapsed:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="S2 节拍与强拍分析")
    parser.add_argument("--input", required=True, type=Path, help="输入标准 WAV 文件")
    parser.add_argument("--out", required=True, type=Path, help="输出 beats.json 路径")
    parser.add_argument("--threads", type=int, default=2, help="CPU 线程数")
    args = parser.parse_args()
    run_beat_analysis(args.input, args.out, threads=args.threads)


if __name__ == "__main__":
    main()
