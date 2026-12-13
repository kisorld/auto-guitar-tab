"""S4 音符识别模块：人声采用 pYIN 单音基频+音节切分追踪，器乐采用 Basic Pitch ONNX + Skyline/复音限制。"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import median_filter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import load_config, read_wav_safe


def _is_ascii(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _prepare_ascii_onnx_model() -> Path:
    """确保优先使用 ONNX 模型且路径为纯 ASCII。"""
    import basic_pitch
    from basic_pitch import ICASSP_2022_MODEL_PATH

    saved_dir = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022"
    onnx_direct = saved_dir / "nmp.onnx"
    src = onnx_direct if onnx_direct.exists() else Path(str(ICASSP_2022_MODEL_PATH))

    if src.exists() and _is_ascii(str(src)):
        return src

    if src.exists():
        tmp_dir = Path(tempfile.gettempdir()) / "autotab_models"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dst = tmp_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        return dst

    return Path(str(ICASSP_2022_MODEL_PATH))


def _run_basic_pitch_raw(wav_path: Path, cfg: dict) -> list[dict]:
    from basic_pitch.inference import Model, predict

    model_path = _prepare_ascii_onnx_model()
    model = Model(model_path)

    cleanup_tmp: Path | None = None
    infer_path = wav_path
    if not _is_ascii(str(wav_path)):
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="autotab_bp_")
        os.close(tmp_fd)
        cleanup_tmp = Path(tmp_name)
        shutil.copy2(wav_path, cleanup_tmp)
        infer_path = cleanup_tmp

    try:
        _, _, note_events = predict(
            infer_path,
            model_or_model_path=model,
            onset_threshold=float(cfg.get("onset_threshold", 0.52)),
            frame_threshold=float(cfg.get("frame_threshold", 0.32)),
            minimum_note_length=float(cfg.get("min_note_length_ms", 100)),
            minimum_frequency=float(cfg.get("min_frequency_hz", 75.0)),
            maximum_frequency=float(cfg.get("max_frequency_hz", 1350.0)),
        )
    finally:
        if cleanup_tmp is not None and cleanup_tmp.exists():
            cleanup_tmp.unlink(missing_ok=True)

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
    return raw_notes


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

    # 检测人声咬字起音帧（用于切分同音高的连续歌词字）
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_frames = set(
        librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop,
            backtrack=False,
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
        filled = np.where(valid, midi_cont, 0.0)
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

    return notes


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
        return _extract_skyline_melody(merged, min_len_s)
    return _limit_polyphony(merged, max_poly=max_poly)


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
        if segments and segments[-1]["pitch"] == top["pitch"] and abs(segments[-1]["offset_s"] - t0) < 1e-3:
            is_new_attack = any(abs(n["onset_s"] - t0) < 1e-3 and n["pitch"] == top["pitch"] for n in active)
            if not is_new_attack:
                segments[-1]["offset_s"] = round(t1, 4)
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
