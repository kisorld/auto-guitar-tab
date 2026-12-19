"""S4 音符识别模块：人声采用 pYIN 单音基频+音节切分追踪，器乐采用 Basic Pitch ONNX + Skyline/复音限制。"""
from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import load_config, read_wav_safe


@lru_cache(maxsize=1)
def basic_pitch_model():
    """每个进程只初始化一次 CPU 推理会话，保留 ONNX 相关警告。"""
    def relevant(record):
        optional = ("Coremltools is not installed.", "tflite-runtime is not installed.", "Tensorflow is not installed.")
        return not (record.pathname.endswith(("basic_pitch/__init__.py", "basic_pitch\\__init__.py"))
                    and record.getMessage().startswith(optional))

    logger = logging.getLogger()
    logger.addFilter(relevant)
    try:
        import basic_pitch
        from basic_pitch.inference import Model
    finally:
        logger.removeFilter(relevant)

    model_path = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    return Model(model_path)


def predict_instrument(wav_path: Path, cfg: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Keep frame activations for accompaniment before melody extraction merges repeated notes."""
    model = basic_pitch_model()
    from basic_pitch.inference import predict
    from basic_pitch.note_creation import model_frames_to_time

    output, _, note_events = predict(
        wav_path,
        model_or_model_path=model,
        onset_threshold=float(cfg.get("onset_threshold", 0.52)),
        frame_threshold=float(cfg.get("frame_threshold", 0.32)),
        minimum_note_length=float(cfg.get("min_note_length_ms", 100)),
        minimum_frequency=float(cfg.get("min_frequency_hz", 75.0)),
        maximum_frequency=float(cfg.get("max_frequency_hz", 1350.0)),
    )

    raw_notes = []
    for ev in note_events:
        start_s, end_s, pitch, velocity = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        raw_notes.append(
            {
                "pitch": pitch,
                "onset_s": round(start_s, 4),
                "offset_s": round(end_s, 4),
                "velocity": round(velocity, 4),
            }
        )
    return raw_notes, {
        "time": model_frames_to_time(len(output["note"])),
        "note": output["note"],
        "onset": output["onset"],
    }


def _run_basic_pitch_raw(wav_path: Path, cfg: dict) -> list[dict]:
    return predict_instrument(wav_path, cfg)[0]


def transcribe_vocal_pyin(wav_path: Path, cfg: dict | None = None) -> list[dict]:
    """专用于分离后人声轨的单音主旋律提取：pYIN 基频追踪 + 颤音迟滞平滑 + 咬字起音切分。"""
    if cfg is None:
        cfg = load_config()["transcription"]

    y, sr = read_wav_safe(wav_path, target_sr=22050, mono=True)
    if len(y) == 0 or float(np.max(np.abs(y))) < 1e-4:
        return []

    hop = 512
    frame_len = 2048
    frame_dt = hop / float(sr)  # ~23.2 ms

    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    max_rms = float(np.max(rms))
    if max_rms < 1e-4:
        return []

    # 先找出有人声能量的活跃区间，跳过前奏/间奏纯静音段，提速 2~3 倍并消除底噪误判
    active_mask = rms >= (max_rms * 0.05)
    pad_frames = int(round(0.20 / frame_dt))
    min_gap_frames = int(round(0.45 / frame_dt))

    regions: list[tuple[int, int]] = []
    idx = 0
    n_frames = len(rms)
    while idx < n_frames:
        if active_mask[idx]:
            start_f = max(0, idx - pad_frames)
            end_f = idx + 1
            while end_f < n_frames:
                if active_mask[end_f]:
                    end_f += 1
                else:
                    lookahead = min(n_frames, end_f + min_gap_frames)
                    if np.any(active_mask[end_f:lookahead]):
                        end_f = lookahead
                    else:
                        break
            end_f = min(n_frames, end_f + pad_frames)
            if regions and start_f <= regions[-1][1]:
                regions[-1] = (regions[-1][0], max(regions[-1][1], end_f))
            else:
                regions.append((start_f, end_f))
            idx = end_f
        else:
            idx += 1

    fmin = float(cfg.get("vocal_fmin_hz", 80.0))
    fmax = float(cfg.get("vocal_fmax_hz", 980.0))
    prob_min = float(cfg.get("vocal_voiced_prob_min", 0.45))
    min_note_s = float(cfg.get("vocal_min_note_ms", 110)) / 1000.0

    # 检测人声咬字起音帧（启用 backtrack 回溯到真实声母/起音起点，消除同音切分滞后 30~60ms 问题）
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_frames = set(
        librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop,
            backtrack=True,
            delta=0.22,
            wait=int(round(0.14 / frame_dt)),
        ).tolist()
    )

    notes: list[dict] = []
    for f_start, f_end in regions:
        s0 = f_start * hop
        s1 = min(len(y), f_end * hop)
        y_seg = y[s0:s1]
        if len(y_seg) < frame_len:
            continue

        f0, voiced_flag, voiced_probs = librosa.pyin(
            y_seg,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=frame_len,
            hop_length=hop,
            fill_na=np.nan,
        )

        seg_len = len(f0)
        seg_rms = rms[f_start : f_start + seg_len]
        valid = (~np.isnan(f0)) & (voiced_probs >= prob_min) & (seg_rms >= max_rms * 0.045)
        if not np.any(valid):
            continue

        midi_cont = np.full(seg_len, np.nan, dtype=float)
        midi_cont[valid] = 69.0 + 12.0 * np.log2(f0[valid] / 440.0)

        # 对有效连续帧做 5 帧中值滤波，滤除声门爆破音和滑音毛刺
        # 仅在局部有效窗口做中值平滑
        smoothed = midi_cont.copy()
        for i in range(seg_len):
            if valid[i]:
                w0, w1 = max(0, i - 2), min(seg_len, i + 3)
                vals = midi_cont[w0:w1][valid[w0:w1]]
                if len(vals) > 0:
                    smoothed[i] = float(np.median(vals))

        # 迟滞状态机切分音符（吸收 ±0.70 半音以内的歌手颤音）
        cur_pitch: int | None = None
        cur_start: int = 0
        cur_vals: list[float] = []

        def flush_note(end_idx: int) -> None:
            nonlocal cur_pitch, cur_vals
            if cur_pitch is None or not cur_vals:
                cur_pitch = None
                cur_vals = []
                return
            t_on = (f_start + cur_start) * frame_dt
            t_off = (f_start + end_idx) * frame_dt
            if (t_off - t_on) >= min_note_s:
                final_pitch = int(round(float(np.median(cur_vals))))
                vel = float(np.clip(np.mean(seg_rms[cur_start:end_idx]) / (max_rms + 1e-8), 0.25, 0.98))
                notes.append(
                    {
                        "pitch": final_pitch,
                        "onset_s": round(t_on, 4),
                        "offset_s": round(t_off, 4),
                        "velocity": round(vel, 4),
                    }
                )
            cur_pitch = None
            cur_vals = []

        i = 0
        while i < seg_len:
            if not valid[i]:
                flush_note(i)
                i += 1
                continue

            m_val = smoothed[i]
            global_f = f_start + i
            if cur_pitch is None:
                cur_pitch = int(round(m_val))
                cur_start = i
                cur_vals = [m_val]
            else:
                # 情况 A：明显咬字重起音且当前音已持续超过 140ms
                is_reattack = (global_f in onset_frames) and ((i - cur_start) * frame_dt >= 0.14)
                # 情况 B：音高偏离当前音超过 0.72 半音，且后续 2 帧也保持在新音高（真实换音而非颤音）
                pitch_shifted = False
                if abs(m_val - cur_pitch) > 0.72:
                    nxt = [
                        smoothed[k]
                        for k in range(i, min(seg_len, i + 3))
                        if valid[k] and abs(smoothed[k] - cur_pitch) > 0.65
                    ]
                    if len(nxt) >= 2:
                        pitch_shifted = True

                if is_reattack or pitch_shifted:
                    flush_note(i)
                    cur_pitch = int(round(m_val))
                    cur_start = i
                    cur_vals = [m_val]
                else:
                    cur_vals.append(m_val)
            i += 1

        flush_note(seg_len)

    return _clean_vocal_scoops_and_glitches(notes)


def _clean_vocal_scoops_and_glitches(notes: list[dict]) -> list[dict]:
    """清理人声起音短暂上滑音（Scoop）碎音与孤立短时八度跳变毛刺，使旋律更贴合真实唱谱。"""
    if len(notes) < 2:
        return notes

    cleaned: list[dict] = []
    i = 0
    while i < len(notes):
        cur = dict(notes[i])
        dur = cur["offset_s"] - cur["onset_s"]
        if i + 1 < len(notes):
            nxt = notes[i + 1]
            nxt_dur = nxt["offset_s"] - nxt["onset_s"]
            gap = nxt["onset_s"] - cur["offset_s"]
            semi_diff = nxt["pitch"] - cur["pitch"]
            # 典型歌手起音上滑音：短于 165ms、紧贴下一个长音（gap <= 35ms）、音高低 1~3 半音且能量更弱
            if (
                dur < 0.165
                and nxt_dur >= 0.24
                and gap <= 0.035
                and 1 <= semi_diff <= 3
                and cur["velocity"] <= nxt["velocity"] * 0.92
            ):
                merged_nxt = dict(nxt)
                merged_nxt["onset_s"] = cur["onset_s"]
                notes[i + 1] = merged_nxt
                i += 1
                continue

        # 过滤夹在两个平稳音之间、短于 150ms 的孤立八度跳变毛刺（>= 11 半音突变又立即回落）
        if (
            cleaned
            and i + 1 < len(notes)
            and dur < 0.150
            and abs(cur["pitch"] - cleaned[-1]["pitch"]) >= 11
            and abs(notes[i + 1]["pitch"] - cleaned[-1]["pitch"]) <= 3
        ):
            i += 1
            continue

        cleaned.append(cur)
        i += 1
    return cleaned


def _suppress_guitar_harmonics(notes: list[dict]) -> list[dict]:
    """抑制木吉他低音弦强烈的二次谐波(+12半音)与三次谐波(+19半音)泛音误检，消除突兀的高把位(8~10品)假跳音。"""
    if len(notes) < 2:
        return notes

    ordered = sorted(notes, key=lambda n: (n["onset_s"], n["pitch"]))
    kept: list[dict] = []
    for cand in ordered:
        c_on, c_p, c_vel = cand["onset_s"], cand["pitch"], cand["velocity"]
        is_overtone = False
        for fund in kept:
            if fund["pitch"] > 62 or fund["pitch"] >= c_p:
                continue
            # 同一时刻拨响（±38ms）或处于强低音包络起音瞬间
            if abs(c_on - fund["onset_s"]) <= 0.038 or (fund["onset_s"] <= c_on <= fund["onset_s"] + 0.055):
                diff = c_p - fund["pitch"]
                if diff in (19, 24) and c_vel < fund["velocity"] * 0.82:
                    is_overtone = True
                    break
                if diff == 12 and c_p >= 71 and c_vel < fund["velocity"] * 0.65:
                    is_overtone = True
                    break
        if not is_overtone:
            kept.append(cand)
    return kept


def _cluster_simultaneous_plucks(notes: list[dict], window_s: float = 0.038) -> list[dict]:
    """将真人手指抓弦/扫弦 15~38ms 内的微错位复音聚拢到统一拍点，消除跨 16 分网格切碎的假休止符。"""
    if len(notes) < 2:
        return notes

    ordered = sorted(notes, key=lambda n: (n["onset_s"], n["pitch"]))
    out: list[dict] = []
    idx = 0
    while idx < len(ordered):
        cluster = [dict(ordered[idx])]
        j = idx + 1
        while j < len(ordered) and (ordered[j]["onset_s"] - cluster[0]["onset_s"]) <= window_s:
            if all(ordered[j]["pitch"] != c["pitch"] for c in cluster):
                cluster.append(dict(ordered[j]))
                j += 1
            else:
                break
        if len(cluster) >= 2:
            weights = np.array([c["velocity"] for c in cluster], dtype=float) + 1e-4
            anchor_on = round(float(np.average([c["onset_s"] for c in cluster], weights=weights)), 4)
            for c in cluster:
                c["onset_s"] = anchor_on
                if c["offset_s"] <= anchor_on + 0.05:
                    c["offset_s"] = round(anchor_on + 0.08, 4)
        out.extend(cluster)
        idx = j
    return out


def postprocess_notes(raw_notes: list[dict], mode: str, cfg: dict) -> list[dict]:
    """后处理 Basic Pitch 音符：过滤微弱碎音、合并短间隙、提取 Skyline 单旋律或限制复音数。"""
    min_len_s = float(cfg.get("min_note_length_ms", 100)) / 1000.0
    min_vel = float(cfg.get("min_velocity", 0.20))
    merge_gap_s = float(cfg.get("merge_gap_ms", 70.0)) / 1000.0
    max_poly = int(cfg.get("max_polyphony_original", 4))

    filtered = [
        dict(n)
        for n in raw_notes
        if (n["offset_s"] - n["onset_s"]) >= min_len_s and n["velocity"] >= min_vel
    ]
    if not filtered:
        return []

    filtered.sort(key=lambda n: (n["pitch"], n["onset_s"]))
    merged: list[dict] = []
    for note in filtered:
        if (
            merged
            and merged[-1]["pitch"] == note["pitch"]
            and (note["onset_s"] - merged[-1]["offset_s"]) <= merge_gap_s
        ):
            merged[-1]["offset_s"] = max(merged[-1]["offset_s"], note["offset_s"])
            merged[-1]["velocity"] = max(merged[-1]["velocity"], note["velocity"])
        else:
            merged.append(note)

    merged.sort(key=lambda n: (n["onset_s"], -n["pitch"]))

    if mode in ("ARRANGE", "LEAD"):
        return _extract_skyline_melody(_suppress_guitar_harmonics(merged), min_len_s)
    cleaned_poly = _cluster_simultaneous_plucks(_suppress_guitar_harmonics(merged))
    return _limit_polyphony(cleaned_poly, max_poly=max_poly)


def _extract_skyline_melody(notes: list[dict], min_len_s: float) -> list[dict]:
    """Skyline 单旋律提取：用于前奏/间奏器乐轨提取主旋律线。"""
    if not notes:
        return []

    boundaries = sorted({n["onset_s"] for n in notes} | {n["offset_s"] for n in notes})
    if len(boundaries) < 2:
        return notes

    segments: list[dict] = []
    for i in range(len(boundaries) - 1):
        t0, t1 = boundaries[i], boundaries[i + 1]
        if t1 - t0 < 0.015:
            continue
        active = [n for n in notes if n["onset_s"] <= t0 + 1e-4 and n["offset_s"] >= t1 - 1e-4]
        if not active:
            continue
        top = max(active, key=lambda n: (n["pitch"], n["velocity"]))
        is_new_attack = any(abs(n["onset_s"] - t0) < 1e-3 and n["pitch"] == top["pitch"] for n in active)
        if not is_new_attack:
            if segments and segments[-1]["pitch"] == top["pitch"] and abs(segments[-1]["offset_s"] - t0) < 1e-3:
                segments[-1]["offset_s"] = round(t1, 4)
            # Releasing a higher note may uncover a ringing bass string.
            # That is not a new pluck (and can create a spurious final bar).
            continue
        segments.append(
            {
                "pitch": top["pitch"],
                "onset_s": round(t0, 4),
                "offset_s": round(t1, 4),
                "velocity": top["velocity"],
            }
        )

    return [s for s in segments if (s["offset_s"] - s["onset_s"]) >= min_len_s * 0.8]


def _limit_polyphony(notes: list[dict], max_poly: int = 4) -> list[dict]:
    kept: list[dict] = []
    for note in sorted(notes, key=lambda n: (n["onset_s"], -n["velocity"])):
        concurrent = [
            k for k in kept if k["onset_s"] <= note["onset_s"] + 0.035 and k["offset_s"] > note["onset_s"] + 0.035
        ]
        if any(k["pitch"] == note["pitch"] for k in concurrent):
            continue
        if len(concurrent) < max_poly:
            kept.append(note)
    kept.sort(key=lambda n: (n["onset_s"], n["pitch"]))
    return kept


def transcribe_track(wav_path: Path, mode: str = "ORIGINAL") -> list[dict]:
    cfg = load_config()["transcription"]
    raw_notes = _run_basic_pitch_raw(wav_path, cfg)
    return postprocess_notes(raw_notes, mode=mode, cfg=cfg)
