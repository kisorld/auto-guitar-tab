"""S2 节拍与强拍分析模块：支持慢歌倍速(Double-time)自动纠错与基于和声/低音变化的小节强拍对齐。"""
from __future__ import annotations

import argparse
import sys
import time
from functools import cache
from importlib.util import find_spec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from stages.sep import BEAT_GRID_VERSION
from utils_io import read_wav_safe, save_json


def _compute_beat_salience_features(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray,
    onset_env: np.ndarray,
    hop: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """提取每一拍的和声变化通量(Chroma Flux)、低频底鼓/贝斯冲击与全频起音特征。"""
    n_b = len(beat_frames)
    if n_b == 0:
        z = np.zeros(0, dtype=float)
        return z, z, z

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    b_frames_clamped = np.clip(beat_frames, 0, max(0, chroma.shape[1] - 1))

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

    sos = sp_signal.butter(4, min(0.95, 180.0 / (sr * 0.5)), btype="low", output="sos")
    y_low = sp_signal.sosfilt(sos, y).astype(np.float32)
    low_onset = librosa.onset.onset_strength(y=y_low, sr=sr, hop_length=hop)
    b_low = low_onset[np.clip(beat_frames, 0, max(0, len(low_onset) - 1))]
    b_low = b_low / (np.max(b_low) + 1e-8)

    b_full = onset_env[np.clip(beat_frames, 0, max(0, len(onset_env) - 1))]
    b_full = b_full / (np.max(b_full) + 1e-8)
    return chroma_flux, b_low, b_full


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

    chroma_flux, b_low, b_full = _compute_beat_salience_features(y, sr, beat_frames, onset_env)
    n_b = len(beat_frames)
    best_phase = 0
    best_score = -1e9
    for p in range(min(beats_per_bar, n_b)):
        flux_p1 = float(np.mean(chroma_flux[p::beats_per_bar]))
        if beats_per_bar == 4:
            flux_weak = float(np.mean(chroma_flux[(p + 1) % 4 :: 2])) if n_b > 2 else 0.0
        else:
            weak_mask = np.ones(n_b, dtype=bool)
            weak_mask[p::beats_per_bar] = False
            flux_weak = float(np.mean(chroma_flux[weak_mask])) if np.any(weak_mask) else 0.0
        low_p1 = float(np.mean(b_low[p::beats_per_bar]))
        full_p1 = float(np.mean(b_full[p::beats_per_bar]))
        score = 2.2 * (flux_p1 - 0.5 * flux_weak) + 1.2 * low_p1 + 0.3 * full_p1
        if score > best_score:
            best_score = score
            best_phase = p
    return best_phase


def _detect_meter_and_dynamic_downbeats(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray,
    onset_env: np.ndarray,
) -> tuple[int, list[int], bool]:
    """联合识别 3/4 与 4/4 拍号、三连音律动感，并用动态规划追踪允许稀疏 2/4 过渡小节的真实强拍序列。"""
    n_b = len(beat_frames)
    if n_b < 6:
        return 4, list(range(0, n_b, 4)), False

    hop = 512
    chroma_flux, b_low, b_full = _compute_beat_salience_features(y, sr, beat_frames, onset_env, hop=hop)

    # 1) 对比 4/4 与 3/4 周期强拍对比度（流行歌默认给 4/4 稳健先验，仅当 3 拍周期和声/低音显著占优时判 3/4）
    def best_periodic_contrast(m: int) -> tuple[float, int]:
        best_s = -1e9
        best_p = 0
        for p in range(min(m, n_b)):
            strong_idx = np.arange(p, n_b, m)
            weak_mask = np.ones(n_b, dtype=bool)
            weak_mask[strong_idx] = False
            if m == 4 and (p + 2) < n_b:
                # 4/4 拍第 3 拍是次强拍，不计入纯弱拍惩罚
                weak_mask[(p + 2) :: 4] = False
            s_val = 2.2 * float(np.mean(chroma_flux[strong_idx])) + 1.15 * float(np.mean(b_low[strong_idx])) + 0.25 * float(np.mean(b_full[strong_idx]))
            w_val = (2.2 * float(np.mean(chroma_flux[weak_mask])) + 0.8 * float(np.mean(b_low[weak_mask]))) if np.any(weak_mask) else 0.0
            contrast = s_val - 0.65 * w_val
            if contrast > best_s:
                best_s = contrast
                best_p = p
        return best_s, best_p

    score_4, phase_4 = best_periodic_contrast(4)
    score_3, phase_3 = best_periodic_contrast(3)
    if n_b >= 15 and score_3 > score_4 + 0.16:
        beats_per_bar = 3
        init_phase = phase_3
    else:
        beats_per_bar = 4
        init_phase = phase_4

    # 2) 检测亚拍三连音脉冲（如 6/8 慢摇或三连音分解伴奏）
    triplet_hits = []
    duple_hits = []
    max_env_idx = len(onset_env) - 1
    for i in range(n_b - 1):
        f0, f1 = float(beat_frames[i]), float(beat_frames[i + 1])
        span = f1 - f0
        if span >= 9.0:
            t1 = onset_env[min(max_env_idx, int(round(f0 + span / 3.0)))]
            t2 = onset_env[min(max_env_idx, int(round(f0 + 2.0 * span / 3.0)))]
            d1 = onset_env[min(max_env_idx, int(round(f0 + 0.5 * span)))]
            triplet_hits.append(0.5 * (t1 + t2))
            duple_hits.append(float(d1))
    triplet_feel = bool(
        len(triplet_hits) >= 8
        and float(np.mean(triplet_hits)) > float(np.mean(duple_hits)) * 1.24 + 1e-5
    )

    # 3) 动态规划小节线重锚定：在 4/4 拍歌曲中允许稀疏插入 2/4 呼吸扩展小节（解决《耿》《开始懂了》式的半小节错位）
    if beats_per_bar != 4 or n_b < 20:
        return beats_per_bar, list(range(init_phase, n_b, beats_per_bar)), triplet_feel

    sal = 2.3 * chroma_flux + 1.05 * b_low + 0.25 * b_full
    sal_med = float(np.median(sal))
    sal_iqr = max(0.08, float(np.percentile(sal, 85) - np.percentile(sal, 25)))
    norm_sal = (sal - sal_med) / sal_iqr

    # 状态 (beat_idx, last_was_2_4)：防止连续切出多个碎 2/4 小节，仅在后续长段落真正发生 2 拍相位切换时触发
    insert_2_4_penalty = 2.35
    dp = np.full((n_b, 2), -1e9, dtype=float)
    prev_idx = np.full((n_b, 2), -1, dtype=int)
    prev_flag = np.zeros((n_b, 2), dtype=int)

    for start_b in range(min(4, n_b)):
        # 轻微偏好与全局初测相位一致的起始拍
        start_bonus = 0.25 if start_b == init_phase else 0.0
        dp[start_b, 0] = norm_sal[start_b] + start_bonus

    for i in range(n_b):
        for flag in (0, 1):
            cur_v = dp[i, flag]
            if cur_v <= -1e8:
                continue
            j4 = i + 4
            if j4 < n_b:
                cand4 = cur_v + norm_sal[j4]
                if cand4 > dp[j4, 0]:
                    dp[j4, 0] = cand4
                    prev_idx[j4, 0] = i
                    prev_flag[j4, 0] = flag
            # 仅允许在上一个是正常 4/4 小节且不在前 3 小节/最后 2 小节时插入单个 2/4 呼吸过渡小节
            j2 = i + 2
            if flag == 0 and 8 <= i <= n_b - 10 and j2 < n_b:
                cand2 = cur_v + norm_sal[j2] - insert_2_4_penalty
                if cand2 > dp[j2, 1]:
                    dp[j2, 1] = cand2
                    prev_idx[j2, 1] = i
                    prev_flag[j2, 1] = 0

    best_end = -1
    best_end_flag = 0
    best_end_val = -1e9
    for end_b in range(max(0, n_b - 4), n_b):
        for flag in (0, 1):
            if dp[end_b, flag] > best_end_val:
                best_end_val = dp[end_b, flag]
                best_end = end_b
                best_end_flag = flag

    if best_end < 0:
        return beats_per_bar, list(range(init_phase, n_b, beats_per_bar)), triplet_feel

    bar_indices: list[int] = []
    cur_i, cur_f = best_end, best_end_flag
    while cur_i >= 0:
        bar_indices.append(cur_i)
        ni = int(prev_idx[cur_i, cur_f])
        nf = int(prev_flag[cur_i, cur_f])
        cur_i, cur_f = ni, nf
    bar_indices.reverse()
    return beats_per_bar, bar_indices, triplet_feel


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

    # 1) 半速误判翻倍纠错：鼓点稀疏的中快歌偶发被判为 42~56 BPM 半速，若半拍中点存在持续强劲起音与和声变化则翻倍
    if 42.0 <= bpm <= 56.0:
        mid_frames = np.round(0.5 * (beat_frames[:-1] + beat_frames[1:])).astype(int)
        b_on = onset_env[np.clip(beat_frames[:-1], 0, len(onset_env) - 1)]
        m_on = onset_env[np.clip(mid_frames, 0, len(onset_env) - 1)]
        if float(np.mean(m_on)) >= float(np.mean(b_on)) * 0.72:
            doubled = np.empty(len(beat_frames) * 2 - 1, dtype=int)
            doubled[0::2] = beat_frames
            doubled[1::2] = mid_frames
            print(f"[S2] 检测到半速特征 (初测 {bpm:.1f} BPM) -> 自动翻倍为 {bpm*2:.1f} BPM", flush=True)
            return doubled

    # 2) 双倍速折半纠错：放宽至 106~186 BPM，覆盖 80+ BPM 抒情歌按八分脉冲翻倍到 160~180 BPM 的情况
    if not (106.0 <= bpm <= 186.0):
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

    if len(downbeats) >= 2:
        # 保留上游动态追踪出的真实强拍位置（包括曲中 2/4 呼吸扩展小节产生的相位切换），仅向前/向后按 beats_per_bar 补齐首尾
        matched_indices: list[int] = []
        for db in downbeats:
            idx = int(np.argmin(np.abs(full_beats - float(db))))
            if not matched_indices or idx > matched_indices[-1]:
                matched_indices.append(idx)
        pre_bars: list[int] = []
        cur_idx = matched_indices[0] - beats_per_bar
        while cur_idx >= 0:
            pre_bars.append(cur_idx)
            cur_idx -= beats_per_bar
        pre_bars.reverse()
        post_bars: list[int] = []
        cur_idx = matched_indices[-1] + beats_per_bar
        while cur_idx < len(full_beats):
            post_bars.append(cur_idx)
            cur_idx += beats_per_bar
        bar_indices = pre_bars + matched_indices + post_bars
    elif len(downbeats) == 1:
        anchor_idx = int(np.argmin(np.abs(full_beats - float(downbeats[0]))))
        first_bar_idx = anchor_idx % beats_per_bar
        bar_indices = list(range(first_bar_idx, len(full_beats), beats_per_bar))
    else:
        bar_indices = list(range(0, len(full_beats), beats_per_bar))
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


def _rms_attacks(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    hop = max(1, round(sr / 100))
    frames = y[:len(y) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return rms, np.maximum(0, rms - np.pad(rms, (4, 0))[:-4]), hop


def _regular_beat_grid(y: np.ndarray, sr: int, *, solo: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a pulse to consistent attacks. Isolated guitar can have a silent lead-in.

    Spectral flux has two comparable peaks per pluck (attack and release).
    Rising RMS measures only attacks. Reject variable-tempo or ambiguous input
    and leave the general case to the existing onset and chroma tracker.
    """
    rms, attack, hop = _rms_attacks(y, sr)
    if len(attack) < 200 or attack.max() < 1e-4:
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


def _pulse_candidate(
    values: np.ndarray, fps: float, tempi: np.ndarray, scores: np.ndarray, power: np.ndarray, prior_bpm: float,
) -> int:
    """Resolve competing beat divisions using repeated accents, not just the loudest subdivision."""
    best = int(np.argmax(scores))
    peaks = sp_signal.find_peaks(scores, height=0.5 * scores[best])[0]
    # A single sequence of transients can be read as sixteenths, triplets
    # or eighths. Compare how consistently the accents recur across bars.
    smooth = gaussian_filter1d(values.astype(float), 0.018 * fps)
    smooth -= smooth.mean()

    @cache
    def repetition(i: int) -> float:
        similarity = []
        for count in (4, 8):
            lag = round(60 * fps * count / tempi[i])
            if lag >= len(smooth) - fps:
                continue
            a, b = smooth[:-lag], smooth[lag:]
            similarity.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        return float(np.mean(similarity)) if similarity else 0.0

    # Half and double time share the same accents. Resolve these separately.
    ratio = tempi[peaks] / tempi[best]
    candidates = peaks[
        (power[peaks, :4].max(axis=1) >= 0.30) & (abs(ratio - 2) > 0.04) & (abs(ratio - 0.5) > 0.01)
    ]
    if len(candidates):
        alt = max(candidates, key=repetition)
        if repetition(alt) > repetition(best) + 0.06:
            best = int(alt)

    for ratio in (0.5, 2.0):
        target = tempi[best] * ratio
        if abs(prior_bpm - target) > 0.04 * target:
            continue
        alt = int(np.argmin(abs(tempi - target)))
        if abs(tempi[alt] - target) < 1 and scores[alt] >= 0.8 * scores[best]:
            best = alt
            break

    # In dense sixteenth-note passages a fast eighth-note pulse can win
    # even if the accents only line up every other bar at that speed.
    if tempi[best] > 168 and power[best, 1] > 2 * max(power[best, 0], power[best, 2]):
        half = int(np.argmin(abs(tempi - 0.5 * tempi[best])))
        if repetition(half) > repetition(best) + 0.06:
            return half

    # Fast swing can be tracked at half speed. Only double it when the fast
    # beat, its eighths and its triplets are all distinct from sixteenths.
    double = int(np.argmin(abs(tempi - 2 * tempi[best])))
    if abs(tempi[double] - 2 * tempi[best]) < 1 and scores[double] >= 0.75 * scores[best]:
        fast = power[double]
        distinct_beats = min(fast[:2]) > max(0.2, 0.5 * max(fast[:2]))
        swing = fast[2] > max(0.2, 0.6 * max(fast[:2]), 2 * fast[3])
        if distinct_beats and swing and repetition(double) > repetition(best) - 0.10:
            best = double
    return best


def _stable_pulse(
    envelope: np.ndarray, sr: int, hop: int, prior_bpm: float, *, starts_active: bool,
) -> tuple[float, float, bool] | None:
    """Fit a constant tempo only when the same pulse persists across the recording.

    A frame-rounded median of 29 or 30 frames at 22050/512 Hz drifts by
    seconds over a song. Compare the Fourier tempogram at the beat and its
    subdivisions instead. Keep the local tracker for rubato and tempo changes.
    """
    fps = sr / hop
    if len(envelope) < 8 * fps or fps < 36:
        return None
    ceiling = max(np.percentile(envelope, 98), 0.1 * envelope.max())
    values = np.clip(envelope - np.median(envelope), 0, ceiling)
    total = float(values.sum())
    if total < 1e-5:
        return None
    n_fft = 1 << int(np.ceil(np.log2(16 * len(values))))
    spectrum = np.fft.rfft(values, n_fft) / total
    step = 60 * fps / n_fft
    # All six partials must fit below the Nyquist frequency.
    bins = np.arange(round(56 / step), round(min(201, fps * 4.95) / step))
    tempi = bins * step
    harmonics = np.array([1, 2, 3, 4, 6])
    power = np.abs(spectrum[bins[:, None] * harmonics])
    # Eighth, triplet and sixteenth subdivisions can each be stronger
    # than the beat itself, particularly with a syncopated guitar part.
    scores = power @ np.array([0.83, 1.0, 0.80, 0.62, 0.18])
    scores *= np.exp(-0.5 * (np.log2(tempi / 105) / 1.3) ** 2)
    scores *= 1 + 0.18 * np.exp(-0.5 * ((tempi / max(1, prior_bpm) - 1) / 0.06) ** 2)
    if scores.max() < 0.50:
        return None
    best = _pulse_candidate(values, fps, tempi, scores, power, prior_bpm)
    if scores[best] < 0.50 or power[best, :4].max() < 0.30:
        return None

    # Reject a loud section dominating an otherwise variable pulse. Project
    # each window onto the strongest subdivision at the same phase.
    pulse = bins[best] * harmonics[np.argmax(power[best, :4])]
    angle = 2 * np.pi * pulse * np.arange(len(values)) / n_fft + np.angle(spectrum[pulse])
    windows = np.array_split(np.arange(len(values)), max(3, round(len(values) / (8 * fps))))
    agreement = [
        np.average(np.cos(angle[w]), weights=values[w])
        for w in windows if values[w].sum() >= 0.1 * total / len(windows)
    ]
    if len(agreement) < 3 or np.mean(np.array(agreement) > 0.15) < 0.8:
        return None

    bpm = float(tempi[best])
    # Snap only if the difference stays below a small fraction of a beat
    # throughout the clip. Longer songs may genuinely use fractional BPM.
    if abs(bpm - round(bpm)) * len(values) / (60 * fps) < 0.12:
        bpm = round(bpm)
    period = 60 / bpm
    phases = np.arange(128) / 128
    components = spectrum[bins[best] * harmonics[:4]]
    response = (np.exp(2j * np.pi * phases[:, None] * harmonics[:4]) @ components).real
    # librosa's centered onset function peaks just after the physical attack.
    offsets = (phases * period - 1.5 / fps + period / 2) % period - period / 2
    if starts_active:
        # A strong first sound helps disambiguate loud upstrokes on the offbeat.
        response += 1.8 * np.exp(-0.5 * (offsets / 0.055) ** 2)
    offset = float(offsets[np.argmax(response)])
    if abs(offset) < 0.065:
        offset = 0.0
    triplet = power[best, 2] > max(0.22, 1.25 * power[best, 3])
    return period, offset % period, bool(triplet)


def _beats_with_librosa(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, bool]:
    regular = _regular_beat_grid(y, sr)
    if regular is not None and len(y) < 12 * sr:
        return regular[0], regular[1], False
    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=96.0)
    if len(beat_frames) < 4:
        if regular is not None:
            return regular[0], regular[1], False
        t_val = float(np.atleast_1d(tempo)[0]) if tempo is not None else 96.0
        if t_val <= 0:
            t_val = 96.0
        period = 60.0 / t_val
        beats = np.arange(0.0, len(y) / sr + period, period)
        return beats, beats[::4], False

    prior = float(np.atleast_1d(tempo)[0])
    # A single microphone click must not pin a whole strumming section to
    # time zero. Look for a loud 10 ms frame relative to the music itself.
    rms, _, rms_hop = _rms_attacks(y, sr)
    active = bool(rms[:8].max() > max(0.2 * np.percentile(rms, 95), 0.06 * rms.max()))
    pulse = _stable_pulse(onset_env, sr, hop, prior, starts_active=active)
    if pulse is None and len(y) >= 8 * sr:
        # Muted notes and abrupt releases can dominate the spectral
        # novelty curve. Cross-check a higher-rate rising energy envelope.
        smooth = np.sqrt(np.maximum(0, uniform_filter1d(rms.astype(float) ** 2, size=3)))
        attack = np.maximum(0, smooth - np.pad(smooth, (3, 0))[:-3])
        pulse = _stable_pulse(attack, sr, rms_hop, prior, starts_active=active)
    if pulse is not None:
        period, origin, triplet = pulse
        beats = np.arange(origin, len(y) / sr, period)
        beat_frames = np.round(beats * sr / hop + 1.5).astype(int)
        _, bar_indices, _ = _detect_meter_and_dynamic_downbeats(y, sr, beat_frames, onset_env)
    elif regular is not None:
        return regular[0], regular[1], False
    else:
        beat_frames = _maybe_halve_double_tempo(y, sr, beat_frames, onset_env)
        beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
        _, bar_indices, triplet = _detect_meter_and_dynamic_downbeats(y, sr, beat_frames, onset_env)
    return beats, beats[bar_indices], triplet


def run_beat_analysis(input_wav: Path, out_json: Path, threads: int = 2) -> dict:
    t0 = time.perf_counter()
    y, sr = read_wav_safe(input_wav, target_sr=22050, mono=True)
    duration_s = float(len(y)) / sr

    hop = 512
    onset_env: np.ndarray | None = None
    triplet_feel = False
    backend = "beat_this"
    try:
        if find_spec("beat_this") is None:
            raise ImportError("使用 librosa 分析节拍与强拍")
        import torch
        torch.set_num_threads(max(1, threads))
        raw_beats, raw_downbeats = _beats_with_beat_this(y, sr)
        if len(raw_beats) < 2:
            raise ValueError("检测节拍过少")
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        bf_bt = librosa.time_to_frames(raw_beats, sr=sr, hop_length=hop)
        bf_fixed = _maybe_halve_double_tempo(y, sr, bf_bt, onset_env)
        if len(bf_fixed) != len(bf_bt):
            raw_beats = librosa.frames_to_time(bf_fixed, sr=sr, hop_length=hop)
            _, bar_idx_bt, triplet_feel = _detect_meter_and_dynamic_downbeats(y, sr, bf_fixed, onset_env)
            raw_downbeats = raw_beats[bar_idx_bt]
    except Exception as exc:
        backend = "librosa_enhanced"
        print(f"[S2] {exc}", flush=True)
        raw_beats, raw_downbeats, triplet_feel = _beats_with_librosa(y, sr)

    return _save_grid(raw_beats, raw_downbeats, duration_s, backend, t0, out_json, triplet_feel=triplet_feel)


def try_regular_beats(y: np.ndarray, sr: int, out_json: Path) -> bool:
    """Reuse the already decoded solo track if strict pulse detection succeeds."""
    t0 = time.perf_counter()
    regular = _regular_beat_grid(y, sr, solo=True)
    if regular is None:
        return False
    _save_grid(*regular, len(y) / sr, "regular_pulses", t0, out_json)
    return True


def _save_grid(raw_beats, raw_downbeats, duration_s, backend, t0, out_json, *, triplet_feel: bool = False):
    beats, downbeats, bpm, time_sig = _complete_beat_grid(
        raw_beats, raw_downbeats, duration_s, extend_start=backend != "regular_pulses"
    )
    elapsed = time.perf_counter() - t0
    result = {
        "grid_version": BEAT_GRID_VERSION,
        "backend": backend,
        "duration_s": round(duration_s, 3),
        "bpm": bpm,
        "time_signature": time_sig,
        "triplet_feel": bool(triplet_feel),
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
