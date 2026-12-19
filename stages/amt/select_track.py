"""S3 智能选轨、独立前奏 Riff 提取与原曲多轨伴奏律动特征分析模块：
- 流行歌曲支持：
  1. 【弹唱谱 (LEAD)】：有词段用 pYIN 提取干净人声旋律（供导唱与换气留白加花分析），前奏/间奏提取双声部器乐引子，全曲从 guitar/piano/bass/drums 提取逐拍 16 分多频段伴奏律动与呼吸特征；
  2. 【双声部指弹独奏 (FINGERSTYLE)】：有人声歌曲选择“独奏谱”时自动路由至此，融合人声主旋律与原曲伴奏律动编配单把吉他双声部指弹，拒绝裸扒带分离底噪的 guitar.wav。
- 纯吉他无词录音（或开启跳过分离）采用【原版吉他复音扒谱 (ORIGINAL)】。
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

from stages.amt.transcribe import _run_basic_pitch_raw, postprocess_notes, transcribe_track, transcribe_vocal_pyin
from utils_io import load_config, read_wav_safe, save_json, write_wav_safe

NON_DRUM_STEMS = ["guitar", "vocals", "piano", "bass", "other"]
ACCOMP_STEMS = ["bass", "piano", "guitar", "other"]
MELODIC_INST_STEMS = ["guitar", "piano", "other"]


def _rms_energy(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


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


def _band_envelopes(
    y: np.ndarray,
    sr: int,
    low_hz: float | None,
    high_hz: float | None,
    hop: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """计算指定频段的帧级 RMS 包络与半波整流起音冲击包络（纯向量运算，零额外推理耗时）。"""
    if len(y) < hop * 4:
        z = np.zeros(1, dtype=np.float32)
        return z, z
    nyq = 0.5 * float(sr)
    if low_hz is None and high_hz is not None:
        wn = min(0.94, float(high_hz) / nyq)
        sos = sp_signal.butter(3, wn, btype="low", output="sos")
    elif low_hz is not None and high_hz is None:
        wn = max(0.01, min(0.94, float(low_hz) / nyq))
        sos = sp_signal.butter(3, wn, btype="high", output="sos")
    elif low_hz is not None and high_hz is not None:
        w0 = max(0.01, min(0.90, float(low_hz) / nyq))
        w1 = max(w0 + 0.02, min(0.95, float(high_hz) / nyq))
        sos = sp_signal.butter(3, [w0, w1], btype="band", output="sos")
    else:
        sos = None

    yf = sp_signal.sosfilt(sos, y).astype(np.float32) if sos is not None else y.astype(np.float32)
    n_frames = max(1, len(yf) // hop)
    frames = yf[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
    attack = np.maximum(0.0, rms - np.pad(rms, (2, 0))[:-2])
    return rms, attack


def _norm_env(arr: np.ndarray, pct: float = 95.0) -> np.ndarray:
    if len(arr) == 0:
        return arr
    active = arr[arr > 1e-6]
    scale = float(np.percentile(active, pct)) if len(active) >= 4 else float(np.max(arr))
    if scale <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / scale, 0.0, 1.5).astype(np.float32)


def _extract_beat_groove_profiles(
    stem_waves: dict[str, np.ndarray],
    drum_wave: np.ndarray,
    sr: int,
    beats: list[float] | None,
) -> dict:
    """按节拍提取 16 分亚拍的低/中/高三频段起音轮廓、和声延音度（柱式 vs 分解）与鼓组重拍特征。"""
    if not beats or len(beats) < 4:
        return {}

    g_w = stem_waves.get("guitar", np.zeros(0, dtype=np.float32))
    p_w = stem_waves.get("piano", np.zeros(0, dtype=np.float32))
    b_w = stem_waves.get("bass", np.zeros(0, dtype=np.float32))
    o_w = stem_waves.get("other", np.zeros(0, dtype=np.float32))

    max_len = max((len(w) for w in (g_w, p_w, b_w, o_w, drum_wave)), default=0)
    if max_len < sr:
        return {}

    harm_mix = np.zeros(max_len, dtype=np.float32)
    if len(g_w):
        harm_mix[: len(g_w)] += 1.25 * g_w
    if len(p_w):
        harm_mix[: len(p_w)] += 1.10 * p_w
    if len(o_w):
        harm_mix[: len(o_w)] += 0.50 * o_w

    low_source = np.zeros(max_len, dtype=np.float32)
    if len(b_w):
        low_source[: len(b_w)] += 1.15 * b_w
    low_source += 0.55 * harm_mix

    hop = 256
    rms_harm, _ = _band_envelopes(harm_mix, sr, 90.0, 3800.0, hop=hop)
    rms_low, atk_low = _band_envelopes(low_source, sr, None, 250.0, hop=hop)
    _, atk_mid = _band_envelopes(harm_mix, sr, 250.0, 1150.0, hop=hop)
    _, atk_high = _band_envelopes(harm_mix, sr, 1150.0, 3800.0, hop=hop)

    rms_gtr, _ = _band_envelopes(g_w, sr, 100.0, 3800.0, hop=hop) if len(g_w) >= hop * 4 else (np.zeros_like(rms_harm), np.zeros_like(rms_harm))
    if len(drum_wave) >= hop * 4:
        rms_drum, _ = _band_envelopes(drum_wave, sr, 50.0, 4500.0, hop=hop)
        _, atk_snare = _band_envelopes(drum_wave, sr, 420.0, 4000.0, hop=hop)
    else:
        rms_drum = np.zeros_like(rms_harm)
        atk_snare = np.zeros_like(rms_harm)

    n_harm_rms = _norm_env(rms_harm + 0.45 * rms_low, 94.0)
    n_atk_low = _norm_env(atk_low, 95.0)
    n_atk_mid = _norm_env(atk_mid, 95.0)
    n_atk_high = _norm_env(atk_high, 95.0)
    n_drum = _norm_env(rms_drum, 94.0)
    n_snare = _norm_env(atk_snare, 96.0)

    n_f = len(n_harm_rms)
    beat_arr = np.asarray(beats, dtype=float)
    beat_rms_list: list[float] = []
    beat_sustain_list: list[float] = []
    beat_drum_list: list[float] = []
    beat_snare_list: list[float] = []
    beat_gtr_share_list: list[float] = []
    sub16_bass: list[list[float]] = []
    sub16_mid: list[list[float]] = []
    sub16_high: list[list[float]] = []

    for i in range(len(beat_arr) - 1):
        t0, t1 = float(beat_arr[i]), float(beat_arr[i + 1])
        if t1 <= t0 + 0.04:
            beat_rms_list.append(0.0)
            beat_sustain_list.append(0.5)
            beat_drum_list.append(0.0)
            beat_snare_list.append(0.0)
            beat_gtr_share_list.append(0.0)
            sub16_bass.append([0.0, 0.0, 0.0, 0.0])
            sub16_mid.append([0.0, 0.0, 0.0, 0.0])
            sub16_high.append([0.0, 0.0, 0.0, 0.0])
            continue

        f0 = max(0, min(n_f - 1, int(round(t0 * sr / hop))))
        f1 = max(f0 + 1, min(n_f, int(round(t1 * sr / hop))))

        b_rms = float(np.mean(n_harm_rms[f0:f1]))
        raw_seg = rms_harm[f0:f1]
        peak_h = float(np.max(raw_seg)) if len(raw_seg) else 0.0
        tail_slice = raw_seg[max(0, len(raw_seg) - max(1, len(raw_seg) // 3)) :]
        tail_h = float(np.mean(tail_slice)) if len(tail_slice) else 0.0
        sustain = float(np.clip(tail_h / (peak_h + 1e-7), 0.0, 1.0)) if peak_h > 1e-5 else 0.5

        d_val = float(np.mean(n_drum[f0 : min(len(n_drum), f1)])) if f0 < len(n_drum) else 0.0
        sn_end = min(len(n_snare), f0 + max(2, (f1 - f0) // 2))
        sn_val = float(np.max(n_snare[max(0, f0 - 1) : sn_end])) if f0 < len(n_snare) else 0.0

        g_seg = float(np.mean(rms_gtr[f0 : min(len(rms_gtr), f1)])) if f0 < len(rms_gtr) else 0.0
        h_seg = float(np.mean(rms_harm[f0:f1])) + 1e-7
        g_share = float(np.clip((1.25 * g_seg) / h_seg, 0.0, 1.0))

        sb_b, sb_m, sb_h = [], [], []
        dt_sub = (t1 - t0) / 4.0
        for s_idx in range(4):
            sf0 = max(0, min(n_f - 1, int(round((t0 + s_idx * dt_sub) * sr / hop))))
            sf1 = max(sf0 + 1, min(n_f, int(round((t0 + (s_idx + 1) * dt_sub) * sr / hop))))
            # 首亚拍允许向前看 1 帧捕获轻微抢拍拨弦
            sf0_pad = max(0, sf0 - 1) if s_idx == 0 else sf0
            sb_b.append(round(float(np.max(n_atk_low[sf0_pad:sf1])), 3))
            sb_m.append(round(float(np.max(n_atk_mid[sf0_pad:sf1])), 3))
            sb_h.append(round(float(np.max(n_atk_high[sf0_pad:sf1])), 3))

        beat_rms_list.append(round(b_rms, 3))
        beat_sustain_list.append(round(sustain, 3))
        beat_drum_list.append(round(d_val, 3))
        beat_snare_list.append(round(sn_val, 3))
        beat_gtr_share_list.append(round(g_share, 3))
        sub16_bass.append(sb_b)
        sub16_mid.append(sb_m)
        sub16_high.append(sb_h)

    return {
        "beat_rms": beat_rms_list,
        "beat_sustain": beat_sustain_list,
        "beat_drum": beat_drum_list,
        "beat_snare": beat_snare_list,
        "beat_guitar_share": beat_gtr_share_list,
        "sub16_bass": sub16_bass,
        "sub16_mid": sub16_mid,
        "sub16_high": sub16_high,
    }


def _analyze_accompaniment_groove(
    stem_waves: dict[str, np.ndarray],
    ratios: dict[str, float],
    sr: int,
    *,
    beats: list[float] | None = None,
    drum_wave: np.ndarray | None = None,
) -> dict:
    """分析分离后原曲 guitar / piano / bass / drums 的真实伴奏律动织体与逐拍呼吸特征。"""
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

    base_result = {
        "primary_source": primary_source,
        "guitar_prominent": guitar_prominent,
        "attack_rate_hz": round(attack_rate, 3),
        "percussive_slap_ratio": percussive_slap_ratio,
        "palm_mute_ratio": round(fast_decay_share, 3),
        "recommended_style": rec_style,
    }
    d_wave = drum_wave if drum_wave is not None else np.zeros(0, dtype=np.float32)
    beat_profiles = _extract_beat_groove_profiles(stem_waves, d_wave, sr, beats)
    if beat_profiles:
        base_result["beat_profiles"] = beat_profiles
    return base_result


def select_and_transcribe(
    stems_dir: Path,
    job_dir: Path,
    prefer_mode: str = "auto",
    *,
    beats: list[float] | None = None,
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

    drums_path = stems_dir / "drums.wav"
    drum_wave = read_wav_safe(drums_path, target_sr=analysis_sr, mono=True)[0] if drums_path.exists() else np.zeros(0, dtype=np.float32)

    total_energy = sum(energies.values()) + 1e-9
    ratios = {k: round(v / total_energy, 4) for k, v in energies.items()}
    max_len = max((len(v) for v in stem_waves.values()), default=0)
    total_dur_s = max_len / float(analysis_sr) if max_len > 0 else 0.0

    solo_guitar_min = float(sel_cfg.get("solo_guitar_energy_ratio_min", 0.45))
    solo_vocal_max = float(sel_cfg.get("solo_guitar_max_vocal_ratio", 0.08))
    vocals_active_min = float(sel_cfg.get("vocals_active_ratio_min", 0.08))
    has_vocals = ratios.get("vocals", 0.0) >= vocals_active_min and (stems_dir / "vocals.wav").exists()

    if prefer_mode == "guitar":
        # 有人声流行歌曲点“独奏谱”时路由至单把吉他双声部指弹编配；仅纯吉他/无词器乐录音才走原版逐音扒谱
        mode = "FINGERSTYLE" if has_vocals else "ORIGINAL"
    elif prefer_mode == "lead":
        mode = "LEAD"
    else:
        if ratios.get("guitar", 0.0) >= solo_guitar_min and ratios.get("vocals", 0.0) <= solo_vocal_max:
            mode = "ORIGINAL"
        else:
            mode = "LEAD"

    accompaniment_groove = _analyze_accompaniment_groove(
        stem_waves,
        ratios,
        analysis_sr,
        beats=beats,
        drum_wave=drum_wave,
    )
    notes: list[dict] = []
    intro_poly_notes: list[dict] = []
    tab_source = "guitar"

    if mode == "ORIGINAL":
        guitar_wav = stems_dir / "guitar.wav"
        target_wav = guitar_wav if (guitar_wav.exists() and ratios.get("guitar", 0.0) > 0.03) else (job_dir / "input.wav")
        tab_source = "guitar" if target_wav == guitar_wav else "mix"
        print(f"[S3] 采用【原版吉他声部模式】，音源: {tab_source} (吉他能量占比 {ratios.get('guitar', 0):.1%})", flush=True)
        notes = transcribe_track(target_wav, mode="ORIGINAL")
    else:
        vocal_notes: list[dict] = []
        if has_vocals:
            mode_label = "双声部指弹独奏模式" if mode == "FINGERSTYLE" else "弹唱+原曲律动伴奏模式"
            print(f"[S3] 采用【{mode_label}】：使用 pYIN 提取人声主旋律 (人声占比 {ratios['vocals']:.1%})...", flush=True)
            vocal_notes = transcribe_vocal_pyin(stems_dir / "vocals.wav")
            for vn in vocal_notes:
                vn["note_role"] = "vocal"

        best_inst = max(MELODIC_INST_STEMS, key=lambda s: ratios.get(s, 0.0))
        gaps = _find_non_vocal_gaps(vocal_notes, total_dur_s, min_gap_s=2.4)
        inst_notes_filled: list[dict] = []

        if gaps:
            # 按每个前奏/间奏区间独立挑选真正主导的单一乐器轨（优先纯净 guitar，其次 piano，最后 other），
            # 彻底避免三轨混音后高音弦乐 Pad 掩盖中音区真实的木吉他前奏 Riff！
            stem_note_cache: dict[str, list[dict]] = {}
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
                    if chosen_stem == "guitar":
                        # 保留吉他自然低音与分解内音（E2=82Hz 以上），提取双声部吉他引子 Riff
                        cfg_inst["min_frequency_hz"] = 80.0
                        raw_s = _run_basic_pitch_raw(stem_path, cfg_inst)
                        stem_note_cache[chosen_stem] = postprocess_notes(raw_s, mode="LEAD", cfg=cfg_inst)
                        stem_note_cache["guitar_poly2"] = postprocess_notes(
                            raw_s, mode="ORIGINAL", cfg={**cfg_inst, "max_polyphony_original": 2}
                        )
                    else:
                        cfg_inst["min_frequency_hz"] = 165.0
                        raw_s = _run_basic_pitch_raw(stem_path, cfg_inst)
                        stem_note_cache[chosen_stem] = postprocess_notes(raw_s, mode="LEAD", cfg=cfg_inst)

                seg_notes = [
                    dict(n)
                    for n in stem_note_cache[chosen_stem]
                    if n["onset_s"] >= g0 - 0.05 and n["offset_s"] <= g1 + 0.12
                ]
                if chosen_stem == "guitar" and "guitar_poly2" in stem_note_cache:
                    poly_seg = [
                        {**dict(n), "note_role": "inst_poly", "inst_source": "guitar"}
                        for n in stem_note_cache["guitar_poly2"]
                        if n["onset_s"] >= g0 - 0.05 and n["offset_s"] <= g1 + 0.12
                    ]
                    intro_poly_notes.extend(poly_seg)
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
        "intro_poly_notes": intro_poly_notes,
        "note_count": len(notes),
        "harmony_wav": str(harmony_wav_path),
        "bass_wav": str(bass_wav) if (bass_wav.exists() and ratios.get("bass", 0.0) >= 0.02) else None,
    }
    save_json(job_dir / "selection.json", selection_info)
    save_json(job_dir / "notes.json", notes)
    return selection_info
