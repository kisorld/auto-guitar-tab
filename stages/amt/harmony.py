"""S5 调性与和弦识别模块：融合独立 Bass 轨根音特征 + 小节强弱拍感知 Viterbi 和弦解码。"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import load_config, read_wav_safe, save_json

PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=float)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=float)

MAJOR_SCALE_STEPS = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE_STEPS = {0, 2, 3, 5, 7, 8, 10}


def estimate_key_from_chroma(chroma_sum: np.ndarray) -> dict:
    """根据全局 12 维色度分布识别歌曲调性。"""
    if np.allclose(chroma_sum, 0):
        return {"root": 0, "mode": "major", "name": "C major"}

    c_norm = (chroma_sum - np.mean(chroma_sum)) / (np.std(chroma_sum) + 1e-8)
    best_score = -1e9
    best_root = 0
    best_mode = "major"

    for root in range(12):
        maj_prof = np.roll(KS_MAJOR, root)
        maj_norm = (maj_prof - np.mean(maj_prof)) / np.std(maj_prof)
        score_maj = float(np.dot(c_norm, maj_norm) / 12.0)
        if score_maj > best_score:
            best_score = score_maj
            best_root = root
            best_mode = "major"

        min_prof = np.roll(KS_MINOR, root)
        min_norm = (min_prof - np.mean(min_prof)) / np.std(min_prof)
        score_min = float(np.dot(c_norm, min_norm) / 12.0)
        if score_min > best_score:
            best_score = score_min
            best_root = root
            best_mode = "minor"

    return {
        "root": best_root,
        "mode": best_mode,
        "name": f"{PITCH_NAMES[best_root]} {best_mode}",
        "confidence": round(best_score, 3),
    }


def _build_chord_templates(key_root: int, key_mode: str) -> tuple[np.ndarray, list[dict]]:
    """构建 24 个大/小三和弦模板 + 1 个无和弦状态，并对调内顺阶和弦给予先验加分。"""
    scale_pcs = {
        (key_root + step) % 12
        for step in (MAJOR_SCALE_STEPS if key_mode == "major" else MINOR_SCALE_STEPS)
    }

    templates = []
    metas = []
    for quality, intervals, suffix in [("maj", (0, 4, 7), ""), ("min", (0, 3, 7), "m")]:
        for root in range(12):
            vec = np.zeros(12, dtype=float)
            chord_pcs = {(root + iv) % 12 for iv in intervals}
            vec[root] = 1.15
            vec[(root + intervals[1]) % 12] = 1.00
            vec[(root + intervals[2]) % 12] = 0.90
            vec /= np.linalg.norm(vec) + 1e-8
            is_diatonic = chord_pcs.issubset(scale_pcs)
            templates.append(vec)
            metas.append(
                {
                    "root": root,
                    "quality": quality,
                    "name": f"{PITCH_NAMES[root]}{suffix}",
                    "diatonic_bonus": 0.08 if is_diatonic else 0.0,
                }
            )

    templates.append(np.zeros(12, dtype=float))
    metas.append({"root": -1, "quality": "none", "name": "N", "diatonic_bonus": 0.0})
    return np.stack(templates, axis=0), metas


def decode_chords_viterbi(
    beat_chroma: np.ndarray,
    beat_energy: np.ndarray,
    key_info: dict,
    beat_bass_chroma: np.ndarray | None = None,
    first_bar_beat_idx: int = 0,
    beats_per_bar: int = 4,
    bass_root_boost: float = 0.40,
    change_penalty: float | None = None,
    bar_start_penalty: float = 1.05,
    half_bar_penalty: float = 1.85,
    weak_beat_penalty: float = 4.50,
    no_chord_threshold: float = 0.08,
) -> list[dict]:
    """小节位置感知 + 贝斯根音加权的 Viterbi 和弦解码（兼容旧单元测试参数）。"""
    n_beats = beat_chroma.shape[1]
    if n_beats == 0:
        return []

    if change_penalty is not None:
        # 兼容显式传入统一 change_penalty 的调用
        bar_start_penalty = change_penalty * 0.75
        half_bar_penalty = change_penalty
        weak_beat_penalty = change_penalty * 1.6

    templates, metas = _build_chord_templates(key_info["root"], key_info["mode"])
    n_states = len(metas)  # 25

    norms = np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8
    chroma_unit = beat_chroma / norms

    max_energy = float(np.max(beat_energy)) + 1e-8
    rel_energy = beat_energy / max_energy

    scores = np.zeros((n_states, n_beats), dtype=float)
    bonuses = np.array([m["diatonic_bonus"] for m in metas[:24]], dtype=float)[:, None]
    raw_chord_sim = templates[:24] @ chroma_unit
    # 逐拍对 24 个和弦相似度做局部对比度增强（减均值除标准差），使纯钢琴轻柔段落也能清晰分辨换和弦
    sim_mean = np.mean(raw_chord_sim, axis=0, keepdims=True)
    sim_std = np.std(raw_chord_sim, axis=0, keepdims=True) + 0.08
    scores[:24, :] = (raw_chord_sim - sim_mean) / (sim_std * 4.0) + raw_chord_sim + bonuses

    # 利用独立 Bass 轨的低音根音色度做根音消歧（区分 C 与 Em、Ab 与 Fm 等共享音和弦）
    if beat_bass_chroma is not None and beat_bass_chroma.shape == beat_chroma.shape:
        b_norms = np.linalg.norm(beat_bass_chroma, axis=0, keepdims=True) + 1e-8
        bass_unit = beat_bass_chroma / b_norms
        bass_max = float(np.max(np.linalg.norm(beat_bass_chroma, axis=0))) + 1e-8
        bass_active = (np.linalg.norm(beat_bass_chroma, axis=0) >= 0.08 * bass_max).astype(float)
        for state_i in range(24):
            r = metas[state_i]["root"]
            scores[state_i, :] += bass_root_boost * bass_unit[r, :] * bass_active

    # CQT normalizes each frame, including nearly silent codec noise. Its pitch
    # classes are unreliable below the configured silence threshold.
    if no_chord_threshold > 0:
        scores[:24] *= np.minimum(1.0, rel_energy / no_chord_threshold)
    scores[24, :] = np.where(rel_energy < no_chord_threshold, 1.20, -0.80)

    dp = np.zeros((n_states, n_beats), dtype=float)
    backptr = np.zeros((n_states, n_beats), dtype=int)
    dp[:, 0] = scores[:, 0] * 4.0

    scale_factor = 4.0
    for t in range(1, n_beats):
        beat_in_bar = (t - first_bar_beat_idx) % beats_per_bar
        if beat_in_bar == 0:
            pen = bar_start_penalty
        elif beats_per_bar == 4 and beat_in_bar == 2:
            pen = half_bar_penalty
        else:
            pen = weak_beat_penalty

        prev = dp[:, t - 1]
        best_prev_global = int(np.argmax(prev))
        best_prev_val = prev[best_prev_global]
        for s in range(n_states):
            stay_val = prev[s]
            switch_val = best_prev_val - pen
            if stay_val >= switch_val:
                dp[s, t] = stay_val + scores[s, t] * scale_factor
                backptr[s, t] = s
            else:
                dp[s, t] = switch_val + scores[s, t] * scale_factor
                backptr[s, t] = best_prev_global

    path = [0] * n_beats
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_beats - 1, 0, -1):
        path[t - 1] = int(backptr[path[t], t])

    chords: list[dict] = []
    cur_idx = path[0]
    start_beat = 0
    for beat_i in range(1, n_beats):
        if path[beat_i] != cur_idx:
            m = metas[cur_idx]
            if m["name"] != "N":
                chords.append(
                    {
                        "start_beat": start_beat,
                        "end_beat": beat_i,
                        "root": m["root"],
                        "quality": m["quality"],
                        "name": m["name"],
                    }
                )
            cur_idx = path[beat_i]
            start_beat = beat_i

    m_last = metas[cur_idx]
    if m_last["name"] != "N":
        chords.append(
            {
                "start_beat": start_beat,
                "end_beat": n_beats,
                "root": m_last["root"],
                "quality": m_last["quality"],
                "name": m_last["name"],
            }
        )
    return chords


def _active_beat_count(rms: np.ndarray, frames: np.ndarray, silence_ratio: float) -> int:
    """Exclude trailing silence and a short, fading release across a beat line."""
    active = np.flatnonzero(rms > rms.max() * silence_ratio)
    if not len(active):
        return 0
    end = int(active[-1]) + 1
    count = min(len(frames) - 1, int(np.searchsorted(frames, end, side="left")))
    if count < 2:
        return count
    start, stop = frames[count - 1 : count + 1]
    # Keep any new attack, including a soft pluck followed by a long silence.
    if 0 < end - start <= (stop - start) / 2:
        recent = rms[max(0, start - (stop - start) // 2) : start]
        tail = rms[max(0, start - 2) : end]
        future_peak = np.maximum.accumulate(tail[::-1])[::-1]
        if len(recent) and tail.max() < recent.max() and np.all(tail >= 0.82 * future_peak):
            count -= 1
    return count


def analyze_harmony(
    harmony_wav: Path,
    beats: list[float],
    job_dir: Path,
    downbeats: list[float] | None = None,
    beats_per_bar: int = 4,
    bass_wav: Path | None = None,
    reduce_high_melody: bool = False,
) -> dict:
    cfg = load_config()["harmony"]
    y, sr = read_wav_safe(harmony_wav, target_sr=22050, mono=True)
    if len(y) == 0 or np.max(np.abs(y)) < 1e-6:
        result = {"key": {"root": 0, "mode": "major", "name": "C major"}, "chords": []}
        save_json(job_dir / "harmony.json", result)
        return result

    hop_length = 512
    tuning = librosa.estimate_tuning(y=y, sr=sr)
    if reduce_high_melody:
        # A high lead line can turn a sustained triad into a spurious chord
        # change. Keep the low/middle accompaniment prominent, using one CQT.
        spectrum = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop_length, tuning=tuning,
                                      n_bins=7 * 36, bins_per_octave=36))
        spectrum[4 * 36:] *= 0.55
        chroma = librosa.feature.chroma_cqt(C=spectrum, sr=sr, bins_per_octave=36)
        del spectrum
    else:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length, tuning=tuning)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]

    bass_chroma_full: np.ndarray | None = None
    if bass_wav is not None and bass_wav.exists():
        y_bass, _ = read_wav_safe(bass_wav, target_sr=sr, mono=True)
        if len(y_bass) > 0 and float(np.max(np.abs(y_bass))) > 1e-4:
            bass_chroma_full = librosa.feature.chroma_cqt(
                y=y_bass,
                sr=sr,
                hop_length=hop_length,
                fmin=librosa.note_to_hz("C1"),
                n_octaves=3,
                tuning=tuning,
            )

    # 调性估计以能量较高的有效帧加权累加，减少静音前尾干扰
    key_info = estimate_key_from_chroma(chroma @ rms[: chroma.shape[1]])

    beat_arr = np.asarray(beats, dtype=float)
    valid_beats = beat_arr[beat_arr <= (len(y) / sr + 0.05)]
    if len(valid_beats) < 2:
        valid_beats = np.array([0.0, len(y) / sr])
    elif len(y) / sr - valid_beats[-1] > 0.05:
        valid_beats = np.append(valid_beats, len(y) / sr)

    first_bar_beat_idx = 0
    if downbeats and len(downbeats) > 0:
        first_bar_beat_idx = int(np.argmin(np.abs(valid_beats - float(downbeats[0])))) % beats_per_bar

    beat_frames = librosa.time_to_frames(valid_beats, sr=sr, hop_length=hop_length)
    beat_frames = np.clip(beat_frames, 0, chroma.shape[1])

    silence_ratio = float(cfg.get("no_chord_threshold", 0.08))
    n_intervals = _active_beat_count(rms, beat_frames, silence_ratio)
    beat_chroma = np.zeros((12, n_intervals), dtype=float)
    beat_energy = np.zeros(n_intervals, dtype=float)
    beat_bass_chroma = np.zeros((12, n_intervals), dtype=float) if bass_chroma_full is not None else None

    for i in range(n_intervals):
        f0, f1 = int(beat_frames[i]), int(beat_frames[i + 1])
        if f1 <= f0:
            f1 = min(chroma.shape[1], f0 + 1)
        if f0 < chroma.shape[1]:
            beat_chroma[:, i] = np.median(chroma[:, f0:f1], axis=1)
            beat_energy[i] = float(np.mean(rms[f0:f1]))
            if beat_bass_chroma is not None and bass_chroma_full is not None:
                bf1 = min(bass_chroma_full.shape[1], max(f0 + 1, f1))
                if f0 < bass_chroma_full.shape[1]:
                    beat_bass_chroma[:, i] = np.median(bass_chroma_full[:, f0:bf1], axis=1)

    chords = decode_chords_viterbi(
        beat_chroma=beat_chroma,
        beat_energy=beat_energy,
        key_info=key_info,
        beat_bass_chroma=beat_bass_chroma,
        first_bar_beat_idx=first_bar_beat_idx,
        beats_per_bar=beats_per_bar,
        bass_root_boost=float(cfg.get("bass_root_boost", 0.40)),
        bar_start_penalty=float(cfg.get("bar_start_change_penalty", 1.05)),
        half_bar_penalty=float(cfg.get("half_bar_change_penalty", 1.85)),
        weak_beat_penalty=float(cfg.get("weak_beat_change_penalty", 4.50)),
        no_chord_threshold=silence_ratio,
    )

    max_be = float(np.percentile(beat_energy, 95)) + 1e-8 if len(beat_energy) > 0 else 1.0
    beat_energy_norm = [round(float(min(1.2, e / max_be)), 4) for e in beat_energy]

    result = {"key": key_info, "chords": chords, "beat_energy": beat_energy_norm}
    save_json(job_dir / "harmony.json", result)
    print(f"[S5] 调性与和弦分析完成: 调性={key_info['name']}, 和弦段数={len(chords)}", flush=True)
    return result
