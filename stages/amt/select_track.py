"""S3 智能选轨与主旋律拼接模块：
- 流行歌曲默认采用【弹唱/主旋律谱 (LEAD)】：有词段用 pYIN 提取干净人声旋律，前奏/间奏空白段自动拼接器乐主旋律；
- 纯吉他独奏录音（或用户显式指定 guitar 模式）采用【原版吉他复音扒谱 (ORIGINAL)】。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stages.amt.transcribe import transcribe_track, transcribe_vocal_pyin
from utils_io import load_config, read_wav_safe, save_json, write_wav_safe

NON_DRUM_STEMS = ["guitar", "vocals", "piano", "bass", "other"]
ACCOMP_STEMS = ["bass", "piano", "guitar", "other"]
MELODIC_INST_STEMS = ["piano", "guitar", "other"]


def _rms_energy(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def _find_non_vocal_gaps(vocal_notes: list[dict], total_dur_s: float, min_gap_s: float = 2.5) -> list[tuple[float, float]]:
    """查找人声空白区（如前奏、间奏、尾奏），用于补入器乐主旋律。"""
    if not vocal_notes:
        return [(0.0, total_dur_s)]

    sorted_v = sorted(vocal_notes, key=lambda n: n["onset_s"])
    gaps: list[tuple[float, float]] = []
    if sorted_v[0]["onset_s"] >= min_gap_s:
        gaps.append((0.0, sorted_v[0]["onset_s"] - 0.15))

    max_off = sorted_v[0]["offset_s"]
    for n in sorted_v[1:]:
        if n["onset_s"] - max_off >= min_gap_s:
            gaps.append((max_off + 0.15, n["onset_s"] - 0.15))
        max_off = max(max_off, n["offset_s"])

    if total_dur_s - max_off >= min_gap_s:
        gaps.append((max_off + 0.15, total_dur_s))
    return gaps


def select_and_transcribe(
    stems_dir: Path,
    job_dir: Path,
    prefer_mode: str = "auto",
) -> dict:
    """根据分离音轨特征与用户偏好选择最佳扒谱策略并输出音符与伴奏轨。"""
    cfg = load_config()
    sel_cfg = cfg["selection"]
    analysis_sr = int(cfg["cpu"].get("analysis_sr", 22050))

    if prefer_mode not in ("auto", "lead", "guitar"):
        prefer_mode = str(sel_cfg.get("default_mode", "auto"))

    stem_waves: dict[str, np.ndarray] = {}
    energies: dict[str, float] = {}

    for name in NON_DRUM_STEMS:
        p = stems_dir / f"{name}.wav"
        if p.exists():
            y, _ = read_wav_safe(p, target_sr=analysis_sr, mono=True)
            stem_waves[name] = y
            energies[name] = _rms_energy(y)
        else:
            stem_waves[name] = np.zeros(0, dtype=np.float32)
            energies[name] = 0.0

    total_energy = sum(energies.values()) + 1e-9
    ratios = {k: round(v / total_energy, 4) for k, v in energies.items()}
    max_len = max((len(v) for v in stem_waves.values()), default=0)
    total_dur_s = max_len / float(analysis_sr) if max_len > 0 else 0.0

    solo_guitar_min = float(sel_cfg.get("solo_guitar_energy_ratio_min", 0.45))
    solo_vocal_max = float(sel_cfg.get("solo_guitar_max_vocal_ratio", 0.08))
    vocals_active_min = float(sel_cfg.get("vocals_active_ratio_min", 0.08))

    # 决定最终编排模式：ORIGINAL (原版复音吉他) vs LEAD (和弦+单音主旋律弹唱谱)
    if prefer_mode == "guitar":
        mode = "ORIGINAL"
    elif prefer_mode == "lead":
        mode = "LEAD"
    else:
        # auto: 只有当歌曲明显是纯吉他独奏/指弹（吉他占比高且几乎无人声）时才启用复音吉他扒谱
        if ratios.get("guitar", 0.0) >= solo_guitar_min and ratios.get("vocals", 0.0) <= solo_vocal_max:
            mode = "ORIGINAL"
        else:
            mode = "LEAD"

    notes: list[dict] = []
    tab_source = "guitar"

    if mode == "ORIGINAL":
        guitar_wav = stems_dir / "guitar.wav"
        target_wav = guitar_wav if (guitar_wav.exists() and ratios.get("guitar", 0.0) > 0.03) else (job_dir / "input.wav")
        tab_source = "guitar" if target_wav == guitar_wav else "mix"
        print(f"[S3] 采用【原版吉他声部模式】，音源: {tab_source} (吉他能量占比 {ratios.get('guitar', 0):.1%})", flush=True)
        notes = transcribe_track(target_wav, mode="ORIGINAL")
    else:
        # LEAD 弹唱/主旋律模式
        has_vocals = ratios.get("vocals", 0.0) >= vocals_active_min and (stems_dir / "vocals.wav").exists()
        vocal_notes: list[dict] = []
        if has_vocals:
            print(f"[S3] 采用【弹唱+主旋律模式】：使用 pYIN 提取人声主旋律 (人声占比 {ratios['vocals']:.1%})...", flush=True)
            vocal_notes = transcribe_vocal_pyin(stems_dir / "vocals.wav")
            for vn in vocal_notes:
                vn["note_role"] = "vocal"

        # 合成器乐旋律轨（piano + guitar + other），用于纯音乐或填补人声前奏/间奏
        inst_melody_mix = np.zeros(max_len, dtype=np.float32)
        best_inst = max(MELODIC_INST_STEMS, key=lambda s: ratios.get(s, 0.0))
        for s in MELODIC_INST_STEMS:
            w = stem_waves.get(s)
            if w is not None and len(w) > 0:
                inst_melody_mix[: len(w)] += w
        inst_peak = float(np.max(np.abs(inst_melody_mix))) if len(inst_melody_mix) > 0 else 0.0

        gaps = _find_non_vocal_gaps(vocal_notes, total_dur_s, min_gap_s=2.8)
        inst_notes_filled: list[dict] = []
        if gaps and inst_peak > 1e-4:
            inst_wav = job_dir / "inst_melody_mix.wav"
            write_wav_safe(inst_wav, inst_melody_mix / inst_peak * 0.9, analysis_sr)
            # 先过滤掉低音伴奏区的根音（< MIDI 55 即 G3 以下），再提取 Skyline 高音旋律线，避免前奏旋律掉进左手低音弦
            cfg_inst = dict(cfg["transcription"])
            cfg_inst["min_frequency_hz"] = 185.0
            from stages.amt.transcribe import _run_basic_pitch_raw, postprocess_notes

            raw_inst = _run_basic_pitch_raw(inst_wav, cfg_inst)
            all_inst_notes = postprocess_notes(raw_inst, mode="LEAD", cfg=cfg_inst)

            # 若有人声，将前奏/间奏高八度器乐音区对齐到人声中心音域附近，避免前奏高至10~12品而主歌在0~4品
            vocal_med = float(np.median([v["pitch"] for v in vocal_notes])) if vocal_notes else 64.0
            for g0, g1 in gaps:
                seg_notes = [dict(n) for n in all_inst_notes if n["onset_s"] >= g0 and n["offset_s"] <= g1 + 0.1]
                for sn in seg_notes:
                    sn["note_role"] = "inst"
                if seg_notes and vocal_notes:
                    seg_med = float(np.median([sn["pitch"] for sn in seg_notes]))
                    oct_shift = int(round((vocal_med - seg_med) / 12.0)) * 12
                    for sn in seg_notes:
                        sn["pitch"] = int(sn["pitch"]) + oct_shift
                inst_notes_filled.extend(seg_notes)

        if vocal_notes and inst_notes_filled:
            notes = sorted(vocal_notes + inst_notes_filled, key=lambda n: n["onset_s"])
            tab_source = f"vocals+{best_inst}_intro"
            print(
                f"[S3] 已融合人声旋律 ({len(vocal_notes)} 音) + 前奏/间奏器乐旋律 ({len(inst_notes_filled)} 音)",
                flush=True,
            )
        elif vocal_notes:
            notes = vocal_notes
            tab_source = "vocals"
        else:
            notes = inst_notes_filled
            tab_source = best_inst
            if not notes and (job_dir / "input.wav").exists():
                notes = transcribe_track(job_dir / "input.wav", mode="LEAD")
                tab_source = "mix"

    # 构建和声分析伴奏轨（bass + piano + guitar + other），同时保留独立 bass 轨供根音加权
    harmony_mix = np.zeros(max_len, dtype=np.float32)
    accomp_energy_sum = sum(energies.get(s, 0.0) for s in ACCOMP_STEMS)

    if accomp_energy_sum / total_energy >= 0.08:
        for s in ACCOMP_STEMS:
            w = stem_waves.get(s)
            if w is not None and len(w) > 0:
                harmony_mix[: len(w)] += w
        harmony_source = "accompaniment_mix"
    else:
        w = stem_waves.get("vocals", np.zeros(0, dtype=np.float32))
        harmony_mix[: len(w)] += w
        harmony_source = "vocals_solo"

    peak = float(np.max(np.abs(harmony_mix))) if len(harmony_mix) > 0 else 0.0
    if peak > 1e-6:
        harmony_mix = harmony_mix / peak * 0.9

    harmony_wav_path = job_dir / "harmony_mix.wav"
    write_wav_safe(harmony_wav_path, harmony_mix, analysis_sr)

    bass_wav = stems_dir / "bass.wav"
    selection_info = {
        "mode": mode,
        "prefer_mode": prefer_mode,
        "tab_source": tab_source,
        "harmony_source": harmony_source,
        "energy_ratios": ratios,
        "note_count": len(notes),
        "harmony_wav": str(harmony_wav_path),
        "bass_wav": str(bass_wav) if (bass_wav.exists() and ratios.get("bass", 0.0) >= 0.02) else None,
    }
    save_json(job_dir / "selection.json", selection_info)
    save_json(job_dir / "notes.json", notes)
    return selection_info
