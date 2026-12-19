"""S3 智能选轨、独立前奏 Riff 提取与原曲伴奏律动特征分析模块：
- 流行歌曲默认采用【弹唱/主旋律谱 (LEAD)】：
  1. 有词段用 pYIN 提取干净人声旋律；
  2. 前奏/间奏空白段按该区间主导乐器单独选轨（优先纯净 guitar.wav 或 piano.wav，拒绝三轨混音被高音弦乐掩盖吉他 Riff）；
  3. 同步从分离后的 guitar.wav / 伴奏轨提取真实律动织体特征（16分分解慢摇、右手切音扫弦、摇滚闷音推进、柱式留白及真实吉他伴奏音符），供 S7 音频驱动编排使用。
- 纯吉他独奏录音（或用户显式指定 guitar 模式）采用【原版吉他复音扒谱 (ORIGINAL)】。
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
from scipy import signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stages.amt.accompaniment import combine_pulses, extract_attacks, restore_plucked_notes
from stages.amt.transcribe import (
    _run_basic_pitch_raw,
    postprocess_notes,
    predict_instrument,
    transcribe_track,
    transcribe_vocal_pyin,
)
from utils_io import load_config, read_wav_safe, save_json, write_wav_safe

NON_DRUM_STEMS = ["guitar", "vocals", "piano", "bass", "other"]
ACCOMP_STEMS = ["bass", "piano", "guitar", "other"]
MELODIC_INST_STEMS = ["guitar", "piano", "other"]


def _rms_energy(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def _accompaniment_sources(waves: dict[str, np.ndarray], sr: int) -> list[str]:
    """Choose one backing instrument per second, avoiding vocal/drum/bass leakage."""
    size = max((len(y) for y in waves.values()), default=0)
    sources = []
    for start in range(0, size, sr):
        energy = {s: _rms_energy(y[start:start + sr]) for s, y in waves.items()}
        strongest = max(energy.get(s, 0) for s in MELODIC_INST_STEMS)
        threshold = max(1e-4, 0.08 * sum(energy.values()), 0.25 * strongest)
        sources.append(next((s for s in MELODIC_INST_STEMS if energy.get(s, 0) >= threshold), ""))
    # Avoid switching instruments for a single quiet beat or a separation glitch.
    for i in range(1, len(sources) - 1):
        if sources[i - 1] == sources[i + 1]:
            sources[i] = sources[i - 1]
    return sources


def _measure_accompaniment(
    waves: dict[str, np.ndarray], sr: int, stems_dir: Path, cfg: dict, cache: dict | None,
    beats: np.ndarray | None = None, strum_model: str = "",
) -> dict:
    """Measure the selected sources, sharing each model pass with the intro/solo analysis."""
    sources = _accompaniment_sources(waves, sr)
    attacks, pulses = [], []
    strumming: dict = {}
    for source in MELODIC_INST_STEMS:
        if source not in sources:
            continue
        raw, frames = predict_instrument(stems_dir / f"{source}.wav", cfg)
        hits = extract_attacks(waves[source], sr, frames, source, beats, pulses, strumming, strum_model)
        del frames
        for hit in hits:
            i = int(hit["onset_s"])
            if i < len(sources) and sources[i] == source:
                attacks.append({**hit, "source": source})
        if cache is not None:
            if source != "guitar":
                raw = [n for n in raw if n["pitch"] >= 52]
            cache[source] = postprocess_notes(raw, mode="LEAD", cfg=cfg)

    pulses = combine_pulses(pulses)
    if strumming:
        strumming["strums"] = [
            h for h in strumming["strums"]
            if int(h["onset_s"]) < len(sources) and sources[int(h["onset_s"])] == "guitar"
        ]
    if not attacks and not pulses and not strumming.get("strums"):
        return {}
    attacks.sort(key=lambda a: a["onset_s"])
    primary = max(MELODIC_INST_STEMS, key=sources.count)
    return {"primary_source": primary, "attacks": attacks, "pulses": pulses, **strumming}


def _find_non_vocal_gaps(vocal_notes: list[dict], total_dur_s: float, min_gap_s: float = 2.4) -> list[tuple[float, float]]:
    """查找人声空白区（如前奏、间奏、尾奏），用于补入真实器乐前奏/间奏 Riff。"""
    if not vocal_notes:
        return [(0.0, total_dur_s)]

    sorted_v = sorted(vocal_notes, key=lambda n: n["onset_s"])
    gaps: list[tuple[float, float]] = []
    if sorted_v[0]["onset_s"] >= min_gap_s:
        gaps.append((0.0, sorted_v[0]["onset_s"] - 0.10))

    max_off = sorted_v[0]["offset_s"]
    for n in sorted_v[1:]:
        if n["onset_s"] - max_off >= min_gap_s:
            gaps.append((max_off + 0.10, n["onset_s"] - 0.10))
        max_off = max(max_off, n["offset_s"])

    if total_dur_s - max_off >= min_gap_s:
        gaps.append((max_off + 0.10, total_dur_s))
    return gaps


def _analyze_accompaniment_groove(
    stem_waves: dict[str, np.ndarray],
    ratios: dict[str, float],
    sr: int,
) -> dict:
    """分析分离后原曲 guitar.wav / piano.wav 的真实伴奏律动织体特征（零额外深度学习开销，纯信号包络提取）。"""
    g_wave = stem_waves.get("guitar", np.zeros(0, dtype=np.float32))
    p_wave = stem_waves.get("piano", np.zeros(0, dtype=np.float32))
    guitar_ratio = float(ratios.get("guitar", 0.0))
    piano_ratio = float(ratios.get("piano", 0.0))

    guitar_prominent = guitar_ratio >= 0.12 and len(g_wave) > sr * 2
    primary_wave = g_wave if guitar_prominent else (p_wave if len(p_wave) > sr * 2 else g_wave)
    primary_source = "guitar" if guitar_prominent else ("piano" if piano_ratio >= 0.10 else "accompaniment")

    if len(primary_wave) < sr * 2 or _rms_energy(primary_wave) < 1e-4:
        return {
            "primary_source": primary_source,
            "guitar_prominent": False,
            "attack_rate_hz": 0.0,
            "percussive_slap_ratio": 0.0,
            "palm_mute_ratio": 0.0,
            "recommended_style": "default",
        }

    hop = 512
    onset_env = librosa.onset.onset_strength(y=primary_wave, sr=sr, hop_length=hop)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        delta=0.18,
        wait=max(1, int(round(0.09 * sr / hop))),
    )
    dur_active = max(1.0, len(primary_wave) / float(sr))
    attack_rate = float(len(onsets)) / dur_active

    # 1) 高频瞬态(>2400Hz)与中频能量比：检测木吉他右手拍弦切音(Slap / Dead-note Strum)
    nyq = 0.5 * sr
    hi_cut = min(0.92, 2400.0 / nyq)
    sos_hi = sp_signal.butter(3, hi_cut, btype="high", output="sos")
    y_hi = sp_signal.sosfilt(sos_hi, primary_wave).astype(np.float32)
    rms_full = librosa.feature.rms(y=primary_wave, hop_length=hop)[0] + 1e-8
    rms_hi = librosa.feature.rms(y=y_hi, hop_length=hop)[0]
    if len(onsets) >= 6:
        on_clamped = np.clip(onsets, 0, len(rms_full) - 1)
        hi_burst = float(np.percentile(rms_hi[on_clamped] / rms_full[on_clamped], 80))
    else:
        hi_burst = 0.0
    percussive_slap_ratio = round(float(np.clip(hi_burst, 0.0, 1.5)), 4)

    # 2) 短促低中频包络衰减比：检测流行摇滚右手闷音八分推进 (Palm Mute)
    decay_ratios = []
    for f_on in onsets[:120]:
        if f_on + 5 < len(rms_full):
            peak_v = float(rms_full[f_on])
            tail_v = float(rms_full[f_on + 4])
            if peak_v > 1e-4:
                decay_ratios.append(tail_v / peak_v)
    fast_decay_share = float(np.mean([1.0 if r < 0.42 else 0.0 for r in decay_ratios])) if decay_ratios else 0.0

    if guitar_prominent and percussive_slap_ratio >= 0.42 and 1.6 <= attack_rate <= 5.2:
        rec_style = "percussive_chill"     # 带右手切音(x)的民谣律动（如《小宇》《董小姐》类轻快切音弹唱）
    elif guitar_prominent and fast_decay_share >= 0.58 and attack_rate >= 3.2:
        rec_style = "palm_mute_drive"      # 闷音推进律动
    elif attack_rate >= 4.4:
        rec_style = "sixteenth_flow"       # 密集 16 分细腻分解织体
    elif attack_rate <= 1.25 and not guitar_prominent:
        rec_style = "sustained_ballad"     # 钢琴/弦乐长音留白柱式呼吸织体
    else:
        rec_style = "default"

    return {
        "primary_source": primary_source,
        "guitar_prominent": guitar_prominent,
        "attack_rate_hz": round(attack_rate, 3),
        "percussive_slap_ratio": percussive_slap_ratio,
        "palm_mute_ratio": round(fast_decay_share, 3),
        "recommended_style": rec_style,
    }


def select_and_transcribe(
    stems_dir: Path,
    job_dir: Path,
    prefer_mode: str = "auto",
    beats: list[float] | None = None,
    arrangement_mode: str | None = None,
) -> dict:
    """根据分离音轨特征与用户偏好选择最佳扒谱策略并输出音符、前奏 Riff 与伴奏律动特征。"""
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

    if prefer_mode == "guitar":
        mode = "ORIGINAL"
    elif prefer_mode == "lead":
        mode = "LEAD"
    else:
        if ratios.get("guitar", 0.0) >= solo_guitar_min and ratios.get("vocals", 0.0) <= solo_vocal_max:
            mode = "ORIGINAL"
        else:
            mode = "LEAD"

    accompaniment_groove = _analyze_accompaniment_groove(stem_waves, ratios, analysis_sr)
    follow = cfg["guitar"].get("follow_accompaniment", True)
    notes: list[dict] = []
    tab_source = "guitar"

    if mode == "ORIGINAL":
        guitar_wav = stems_dir / "guitar.wav"
        target_wav = guitar_wav if (guitar_wav.exists() and ratios.get("guitar", 0.0) > 0.03) else (job_dir / "input.wav")
        tab_source = "guitar" if target_wav == guitar_wav else "mix"
        print(f"[S3] 采用【原版吉他声部模式】，音源: {tab_source} (吉他能量占比 {ratios.get('guitar', 0):.1%})", flush=True)
        if follow and tab_source == "guitar":
            tc = cfg["transcription"]
            raw, frames = predict_instrument(target_wav, tc)
            attacks = extract_attacks(stem_waves["guitar"], analysis_sr, frames, "guitar")
            notes = restore_plucked_notes(
                postprocess_notes(raw, mode="ORIGINAL", cfg=tc), attacks, int(tc.get("max_polyphony_original", 4))
            )
            del frames
        else:
            notes = transcribe_track(target_wav, mode="ORIGINAL")
    else:
        has_vocals = ratios.get("vocals", 0.0) >= vocals_active_min and (stems_dir / "vocals.wav").exists()
        vocal_notes: list[dict] = []
        if has_vocals:
            print(f"[S3] 采用【弹唱+主旋律模式】：使用 pYIN 提取人声主旋律 (人声占比 {ratios['vocals']:.1%})...", flush=True)
            vocal_notes = transcribe_vocal_pyin(stems_dir / "vocals.wav")
            for vn in vocal_notes:
                vn["note_role"] = "vocal"

        best_inst = max(MELODIC_INST_STEMS, key=lambda s: ratios.get(s, 0.0))
        gaps = _find_non_vocal_gaps(vocal_notes, total_dur_s, min_gap_s=2.4)
        inst_notes_filled: list[dict] = []
        stem_note_cache: dict[str, list[dict]] = {}
        arrangement = arrangement_mode or cfg["guitar"].get("arrangement_mode")
        if arrangement == "singable" or (arrangement != "pattern" and follow):
            weak_guitar = ratios["guitar"] < 0.18
            accompaniment_groove.update(_measure_accompaniment(
                stem_waves, analysis_sr, stems_dir, cfg["transcription"], stem_note_cache if gaps else None,
                np.asarray(beats) if weak_guitar and beats is not None else None,
                cfg["guitar"].get("strum_onnx_model", ""),
            ))

        if gaps:
            # 按每个前奏/间奏区间独立挑选真正主导的单一乐器轨（优先纯净 guitar，其次 piano，最后 other），
            # 彻底避免三轨混音后高音弦乐 Pad 掩盖中音区真实的木吉他前奏 Riff！
            vocal_med = float(np.median([v["pitch"] for v in vocal_notes])) if vocal_notes else 64.0

            for g0, g1 in gaps:
                i0 = max(0, int(g0 * analysis_sr))
                i1 = min(max_len, int(g1 * analysis_sr))
                if i1 - i0 < int(0.5 * analysis_sr):
                    continue

                seg_energies = {
                    s: _rms_energy(stem_waves[s][i0 : min(len(stem_waves[s]), i1)])
                    for s in MELODIC_INST_STEMS
                    if len(stem_waves.get(s, ())) > i0
                }
                seg_sum = sum(seg_energies.values())
                if seg_sum <= 1e-4:
                    continue

                # 若前奏/间奏中木吉他占比 >= 28%，优先直接从 guitar.wav 提取原汁原味的吉他前奏指弹 Riff
                if seg_energies.get("guitar", 0.0) >= 0.28 * seg_sum:
                    chosen_stem = "guitar"
                elif seg_energies.get("piano", 0.0) >= 0.35 * seg_sum:
                    chosen_stem = "piano"
                else:
                    chosen_stem = max(seg_energies, key=seg_energies.get)

                if chosen_stem not in stem_note_cache:
                    stem_path = stems_dir / f"{chosen_stem}.wav"
                    cfg_inst = dict(cfg["transcription"])
                    cfg_inst["min_frequency_hz"] = 80.0 if chosen_stem == "guitar" else 165.0
                    raw_s = _run_basic_pitch_raw(stem_path, cfg_inst)
                    stem_note_cache[chosen_stem] = postprocess_notes(raw_s, mode="LEAD", cfg=cfg_inst)

                seg_notes = [
                    dict(n)
                    for n in stem_note_cache[chosen_stem]
                    if n["onset_s"] >= g0 - 0.05 and n["offset_s"] <= g1 + 0.12
                ]
                for sn in seg_notes:
                    sn["note_role"] = "inst"
                    sn["inst_source"] = chosen_stem
                # 仅当非吉他高八度合成器/钢琴引子明显偏离吉他自然音区（> G5=79 或 < E3=52）时才做整段八度归拢
                if seg_notes and chosen_stem != "guitar":
                    seg_med = float(np.median([sn["pitch"] for sn in seg_notes]))
                    if seg_med > 76.0 or seg_med < 50.0:
                        oct_shift = int(round((vocal_med - seg_med) / 12.0)) * 12
                        for sn in seg_notes:
                            sn["pitch"] = int(sn["pitch"]) + oct_shift
                inst_notes_filled.extend(seg_notes)

        if vocal_notes and inst_notes_filled:
            notes = sorted(vocal_notes + inst_notes_filled, key=lambda n: n["onset_s"])
            used_insts = {n.get("inst_source", best_inst) for n in inst_notes_filled}
            intro_tag = "guitar" if "guitar" in used_insts else best_inst
            tab_source = f"vocals+{intro_tag}_intro"
            print(
                f"[S3] 已融合人声旋律 ({len(vocal_notes)} 音) + 独立器乐前奏/间奏 Riff ({len(inst_notes_filled)} 音, 来源={intro_tag})",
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
        "accompaniment_groove": accompaniment_groove,
        "note_count": len(notes),
        "harmony_wav": str(harmony_wav_path),
        "bass_wav": str(bass_wav) if (bass_wav.exists() and ratios.get("bass", 0.0) >= 0.02) else None,
    }
    save_json(job_dir / "selection.json", selection_info)
    save_json(job_dir / "notes.json", notes)
    return selection_info
