"""S5 调性与和弦识别模块：
- 伴奏+独立 Bass 轨驱动的动态小节线重锚定（自动识别曲中 2/4 呼吸扩展小节，修复半小节错位）
- 五度圈相邻调二次消歧（根治 B->F#、Ab->C# 等属调/下属调五度误判）与曲末升调（转调）分段追踪
- 五度圈/顺阶语法转移矩阵 + 尺度对齐 Viterbi 解码
- 斜杠转位低音和弦（G/B、D/F#、C/E、Am/G、F/G 等）与七/挂留色彩和弦（7、sus4、m7b5）高精识别
"""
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


def format_chord_symbol(root: int, quality: str, bass: int | None = None) -> str:
    if root < 0 or quality == "none":
        return "N"
    suffix_map = {
        "maj": "",
        "min": "m",
        "7": "7",
        "maj7": "maj7",
        "m7": "m7",
        "m7b5": "m7b5",
        "sus4": "sus4",
        "sus2": "sus2",
        "add9": "add9",
    }
    suffix = suffix_map.get(quality, "m" if quality == "min" else "")
    base = f"{PITCH_NAMES[root % 12]}{suffix}"
    if bass is not None and (bass % 12) != (root % 12):
        return f"{base}/{PITCH_NAMES[bass % 12]}"
    return base


def _ks_all_scores(chroma_sum: np.ndarray) -> list[tuple[float, int, str]]:
    c_norm = (chroma_sum - np.mean(chroma_sum)) / (np.std(chroma_sum) + 1e-8)
    ranked: list[tuple[float, int, str]] = []
    for root in range(12):
        maj_prof = np.roll(KS_MAJOR, root)
        maj_norm = (maj_prof - np.mean(maj_prof)) / np.std(maj_prof)
        ranked.append((float(np.dot(c_norm, maj_norm) / 12.0), root, "major"))

        min_prof = np.roll(KS_MINOR, root)
        min_norm = (min_prof - np.mean(min_prof)) / np.std(min_prof)
        ranked.append((float(np.dot(c_norm, min_norm) / 12.0), root, "minor"))
    ranked.sort(key=lambda x: -x[0])
    return ranked


def estimate_key_from_chroma(chroma_sum: np.ndarray) -> dict:
    """根据全局 12 维色度分布识别歌曲调性。"""
    if np.allclose(chroma_sum, 0):
        return {"root": 0, "mode": "major", "name": "C major"}

    ranked = _ks_all_scores(chroma_sum)
    best_score, best_root, best_mode = ranked[0]
    return {
        "root": best_root,
        "mode": best_mode,
        "name": f"{PITCH_NAMES[best_root]} {best_mode}",
        "confidence": round(best_score, 3),
    }


def _diatonic_triad_indices(key_root: int, key_mode: str) -> set[int]:
    """返回某调的 6 个核心顺阶大小三和弦在 24 状态模板中的下标（0..11 为 maj，12..23 为 min）。"""
    if key_mode == "major":
        maj_steps = (0, 5, 7)       # I, IV, V
        min_steps = (2, 4, 9)       # ii, iii, vi
    else:
        maj_steps = (3, 8, 10)      # bIII, bVI, bVII
        min_steps = (0, 5, 7)       # i, iv, v
    idxs = {(key_root + s) % 12 for s in maj_steps}
    idxs |= {12 + ((key_root + s) % 12) for s in min_steps}
    return idxs


def _refine_key_against_fifth_confusion(
    chroma_weighted: np.ndarray,
    beat_chroma: np.ndarray,
    beat_energy: np.ndarray,
    beat_bass_chroma: np.ndarray | None,
) -> dict:
    """结合无偏三和弦能量覆盖率与首尾终止式 Bass 主根音，消除 K-S 五度圈（属调/下属调）误判。"""
    base_key = estimate_key_from_chroma(chroma_weighted)
    n_beats = beat_chroma.shape[1]
    if n_beats < 8 or np.allclose(chroma_weighted, 0):
        return base_key

    ranked = _ks_all_scores(chroma_weighted)
    top_score = ranked[0][0]
    cand_set: dict[tuple[int, str], float] = {}
    for sc, rt, md in ranked[:6]:
        cand_set[(rt, md)] = sc
    # 强制纳入初测调的五度相邻调（±5 / ±7 半音）及其关系大小调进行正面PK
    r0, m0 = base_key["root"], base_key["mode"]
    for delta in (0, 5, 7):
        mr = (r0 + delta) % 12 if m0 == "major" else (r0 + 3 + delta) % 12
        rel_min = (mr + 9) % 12
        for sc, rt, md in ranked:
            if (rt, md) in ((mr, "major"), (rel_min, "minor")):
                cand_set.setdefault((rt, md), sc)

    templates, _ = _build_chord_templates(0, "major")
    triad_tmpls = templates[:24]
    c_unit = beat_chroma / (np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8)
    sim = triad_tmpls @ c_unit  # (24, n_beats)
    if beat_bass_chroma is not None and beat_bass_chroma.shape == beat_chroma.shape:
        b_norms = np.linalg.norm(beat_bass_chroma, axis=0, keepdims=True)
        b_active = (b_norms >= 0.08 * (float(np.max(b_norms)) + 1e-8)).astype(float)
        b_unit = beat_bass_chroma / (b_norms + 1e-8)
        for s_i in range(24):
            rt = s_i % 12
            t3 = (rt + (4 if s_i < 12 else 3)) % 12
            sim[s_i, :] += (0.28 * b_unit[rt, :] + 0.12 * b_unit[t3, :]) * b_active[0]

    best_triad_per_beat = np.argmax(sim, axis=0)
    weights = beat_energy / (float(np.sum(beat_energy)) + 1e-8)

    # 提取开篇有效小节与结尾收束小节的主和弦倾向
    active_idx = np.flatnonzero(beat_energy > float(np.max(beat_energy)) * 0.10)
    head_idx = active_idx[: min(8, len(active_idx))] if len(active_idx) else np.array([], dtype=int)
    tail_idx = active_idx[max(0, len(active_idx) - 8) :] if len(active_idx) else np.array([], dtype=int)

    best_cand = (r0, m0)
    best_total = -1e9
    best_ks = top_score
    for (rt, md), ks_sc in cand_set.items():
        if ks_sc < top_score - 0.18:
            continue
        diatonic_set = _diatonic_triad_indices(rt, md)
        in_key_mask = np.isin(best_triad_per_beat, list(diatonic_set)).astype(float)
        diatonic_cov = float(np.sum(in_key_mask * weights))

        tonic_state = rt if md == "major" else (12 + rt)
        rel_tonic_state = (12 + ((rt + 9) % 12)) if md == "major" else ((rt + 3) % 12)
        cadence_bonus = 0.0
        if len(tail_idx):
            tail_hits = np.mean(np.isin(best_triad_per_beat[tail_idx], [tonic_state, rel_tonic_state]))
            cadence_bonus += 0.08 * float(tail_hits)
        if len(head_idx):
            head_hits = np.mean(best_triad_per_beat[head_idx] == tonic_state)
            cadence_bonus += 0.05 * float(head_hits)
        # 关系大调与关系小调顺阶和弦集相同，利用收束主和弦与 K-S 区分大/小调；五度相邻调则靠顺阶三和弦覆盖率拉开显著差距
        if md == "major":
            cadence_bonus += 0.015

        total_sc = 0.55 * ks_sc + 0.65 * diatonic_cov + cadence_bonus
        if total_sc > best_total:
            best_total = total_sc
            best_cand = (rt, md)
            best_ks = ks_sc

    final_rt, final_md = best_cand
    return {
        "root": final_rt,
        "mode": final_md,
        "name": f"{PITCH_NAMES[final_rt]} {final_md}",
        "confidence": round(best_ks, 3),
    }


def _reanchor_downbeats_with_accompaniment(
    valid_beats: np.ndarray,
    downbeats: list[float] | None,
    beat_chroma: np.ndarray,
    beat_bass_chroma: np.ndarray | None,
    beat_energy: np.ndarray,
    beats_per_bar: int,
) -> tuple[list[int], list[float]]:
    """使用分离后纯净的伴奏和声通量与独立 Bass 根音跳变校验小节强拍，自动捕获曲中 2/4 呼吸过渡小节。"""
    n_b = beat_chroma.shape[1]
    total_beat_pts = len(valid_beats)
    init_phase = 0
    if downbeats and len(downbeats) > 0:
        init_phase = int(np.argmin(np.abs(valid_beats - float(downbeats[0])))) % max(1, beats_per_bar)

    if beats_per_bar != 4 or n_b < 24:
        if downbeats and len(downbeats) >= 2:
            idxs = []
            for db in downbeats:
                k = int(np.argmin(np.abs(valid_beats - float(db))))
                if not idxs or k > idxs[-1]:
                    idxs.append(k)
            return idxs, [round(float(valid_beats[k]), 4) for k in idxs if k < total_beat_pts]
        idxs = list(range(init_phase, total_beat_pts, max(1, beats_per_bar)))
        return idxs, [round(float(valid_beats[k]), 4) for k in idxs]

    c_unit = beat_chroma / (np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8)
    c_flux = np.zeros(n_b, dtype=float)
    for i in range(1, n_b):
        c_flux[i] = 1.0 - float(np.dot(c_unit[:, i], c_unit[:, i - 1]))

    b_flux = np.zeros(n_b, dtype=float)
    if beat_bass_chroma is not None and beat_bass_chroma.shape == beat_chroma.shape:
        b_norms = np.linalg.norm(beat_bass_chroma, axis=0)
        b_max = float(np.max(b_norms)) + 1e-8
        b_unit = beat_bass_chroma / (b_norms[None, :] + 1e-8)
        for i in range(1, n_b):
            if b_norms[i] >= 0.08 * b_max:
                b_flux[i] = 1.0 - float(np.dot(b_unit[:, i], b_unit[:, i - 1]))

    e_norm = beat_energy / (float(np.percentile(beat_energy, 95)) + 1e-8)
    active_gate = np.clip(e_norm / 0.12, 0.0, 1.0)
    sal = (2.2 * c_flux + 1.35 * b_flux) * active_gate
    sal_med = float(np.median(sal))
    sal_iqr = max(0.08, float(np.percentile(sal, 85) - np.percentile(sal, 25)))
    norm_sal = (sal - sal_med) / sal_iqr

    # 对比当前上游 downbeats 得分与允许稀疏 2/4 过渡小节的 DP 最优小节网格得分
    insert_2_4_penalty = 2.15
    dp = np.full((n_b, 2), -1e9, dtype=float)
    prev_idx = np.full((n_b, 2), -1, dtype=int)
    prev_flag = np.zeros((n_b, 2), dtype=int)

    for s_b in range(min(4, n_b)):
        dp[s_b, 0] = norm_sal[s_b] + (0.20 if s_b == init_phase else 0.0)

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
            j2 = i + 2
            if flag == 0 and 8 <= i <= n_b - 10 and j2 < n_b:
                cand2 = cur_v + norm_sal[j2] - insert_2_4_penalty
                if cand2 > dp[j2, 1]:
                    dp[j2, 1] = cand2
                    prev_idx[j2, 1] = i
                    prev_flag[j2, 1] = 0

    best_end, best_flag, best_val = -1, 0, -1e9
    for e_b in range(max(0, n_b - 4), n_b):
        for flag in (0, 1):
            if dp[e_b, flag] > best_val:
                best_val = dp[e_b, flag]
                best_end, best_flag = e_b, flag

    # 计算原固定网格的基准得分，只有当重锚定显著提升强拍和声对齐度时才更新小节线
    orig_indices: list[int] = []
    if downbeats and len(downbeats) >= 2:
        for db in downbeats:
            k = int(np.argmin(np.abs(valid_beats - float(db))))
            if k < n_b and (not orig_indices or k > orig_indices[-1]):
                orig_indices.append(k)
    if not orig_indices:
        orig_indices = list(range(init_phase, n_b, 4))
    orig_score = float(np.sum(norm_sal[orig_indices]))

    if best_end >= 0 and best_val >= orig_score + 1.15:
        dp_bars: list[int] = []
        ci, cf = best_end, best_flag
        while ci >= 0:
            dp_bars.append(ci)
            ni = int(prev_idx[ci, cf])
            nf = int(prev_flag[ci, cf])
            ci, cf = ni, nf
        dp_bars.reverse()
        cur_tail = dp_bars[-1] + 4
        while cur_tail < total_beat_pts:
            dp_bars.append(cur_tail)
            cur_tail += 4
        n_24 = sum(1 for a, b in zip(dp_bars, dp_bars[1:]) if (b - a) == 2)
        print(
            f"[S5] 已按伴奏和声与低音强拍重锚定小节线 (起始拍={dp_bars[0]}, 识别 2/4 过渡小节={n_24} 个)",
            flush=True,
        )
        return dp_bars, [round(float(valid_beats[k]), 4) for k in dp_bars if k < total_beat_pts]

    full_orig = list(orig_indices)
    cur_tail = (full_orig[-1] + 4) if full_orig else init_phase
    while cur_tail < total_beat_pts:
        full_orig.append(cur_tail)
        cur_tail += 4
    return full_orig, [round(float(valid_beats[k]), 4) for k in full_orig if k < total_beat_pts]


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
                    "third": (root + intervals[1]) % 12,
                    "fifth": (root + intervals[2]) % 12,
                    "is_diatonic": is_diatonic,
                    "name": f"{PITCH_NAMES[root]}{suffix}",
                    "diatonic_bonus": 0.10 if is_diatonic else 0.0,
                }
            )

    templates.append(np.zeros(12, dtype=float))
    metas.append(
        {
            "root": -1,
            "quality": "none",
            "third": -1,
            "fifth": -1,
            "is_diatonic": False,
            "name": "N",
            "diatonic_bonus": 0.0,
        }
    )
    return np.stack(templates, axis=0), metas


def _build_harmonic_transition_penalties(metas: list[dict]) -> np.ndarray:
    """构建 25x25 五度圈与顺阶功能语法转移附加惩罚矩阵（防止单拍杂音跳到远关系错和弦）。"""
    n = len(metas)
    extra = np.zeros((n, n), dtype=float)
    for i in range(24):
        ri, qi, di = metas[i]["root"], metas[i]["quality"], metas[i]["is_diatonic"]
        for j in range(24):
            if i == j:
                continue
            rj, qj, dj = metas[j]["root"], metas[j]["quality"], metas[j]["is_diatonic"]
            interval = (rj - ri) % 12
            if di and dj:
                # 调内顺阶和弦之间自由切换
                pen = 0.0
            elif dj and not di:
                # 从离调副属和弦解决回顺阶和弦（如 E->Am, D->G）非常自然
                pen = 0.05 if (qi == "maj" and interval == 5) else 0.25
            elif di and not dj:
                # 进入常见副属大三和弦（如 V/vi: E->Am 前置，或 iv 小四级借用）给予温和惩罚，其余远关系非顺阶重罚
                if qj == "maj" and interval in (4, 2, 7, 5):
                    pen = 0.45
                elif qj == "min" and interval in (5, 0):
                    pen = 0.45
                else:
                    pen = 1.05
            else:
                pen = 1.25
            extra[i, j] = pen
    return extra


def _beat_positions_in_bars(n_beats: int, first_bar_beat_idx: int, beats_per_bar: int, bar_beat_starts: list[int] | None) -> list[tuple[int, int]]:
    """返回每一拍所在的 (beat_in_bar, current_bar_len_beats)，原生支持曲中 2/4 过渡小节。"""
    if not bar_beat_starts:
        return [((t - first_bar_beat_idx) % beats_per_bar, beats_per_bar) for t in range(n_beats)]

    starts = sorted(set(int(x) for x in bar_beat_starts if 0 <= int(x) < n_beats))
    if not starts:
        return [((t - first_bar_beat_idx) % beats_per_bar, beats_per_bar) for t in range(n_beats)]

    pos_info: list[tuple[int, int]] = []
    s_ptr = 0
    for t in range(n_beats):
        while s_ptr + 1 < len(starts) and starts[s_ptr + 1] <= t:
            s_ptr += 1
        if t < starts[0]:
            # 首强拍之前的弱起拍
            lead_len = max(1, starts[0])
            pos_info.append((t + (beats_per_bar - lead_len), beats_per_bar))
        else:
            b0 = starts[s_ptr]
            b1 = starts[s_ptr + 1] if (s_ptr + 1 < len(starts)) else (b0 + beats_per_bar)
            pos_info.append((t - b0, max(1, b1 - b0)))
    return pos_info


def _enrich_slash_and_color_chords(
    chords: list[dict],
    beat_chroma: np.ndarray,
    beat_bass_chroma: np.ndarray | None,
    key_info: dict,
) -> list[dict]:
    """在稳定的三和弦主干上精细识别斜杠转位低音（G/B, D/F#, C/E, Am/G, F/G）与高频色彩和弦（7, sus4, m7b5）。"""
    if not chords:
        return chords

    scale_pcs = {
        (int(key_info["root"]) + step) % 12
        for step in (MAJOR_SCALE_STEPS if key_info.get("mode") == "major" else MINOR_SCALE_STEPS)
    }
    n_beats = beat_chroma.shape[1]
    bass_max_norm = (
        float(np.max(np.linalg.norm(beat_bass_chroma, axis=0))) + 1e-8
        if (beat_bass_chroma is not None and beat_bass_chroma.shape == beat_chroma.shape)
        else 0.0
    )

    enriched: list[dict] = []
    for idx, ch in enumerate(chords):
        b0 = max(0, min(n_beats - 1, int(ch["start_beat"])))
        b1 = max(b0 + 1, min(n_beats, int(ch["end_beat"])))
        root = int(ch["root"])
        qual = str(ch["quality"])
        if root < 0 or qual == "none":
            enriched.append(ch)
            continue

        seg_c = np.median(beat_chroma[:, b0:b1], axis=1)
        seg_c = seg_c / (float(np.max(seg_c)) + 1e-8)

        bass_pc: int | None = None
        seg_b_unit: np.ndarray | None = None
        if beat_bass_chroma is not None and bass_max_norm > 1e-6:
            seg_b = np.median(beat_bass_chroma[:, b0:b1], axis=1)
            if float(np.linalg.norm(seg_b)) >= 0.10 * bass_max_norm:
                seg_b_unit = seg_b / (float(np.linalg.norm(seg_b)) + 1e-8)
                top_b = int(np.argmax(seg_b_unit))
                if seg_b_unit[top_b] >= 0.50 and seg_b_unit[top_b] >= seg_b_unit[root] * 1.32:
                    bass_pc = top_b

        prev_ch = enriched[-1] if enriched else None
        next_ch = chords[idx + 1] if (idx + 1 < len(chords)) else None

        # 1) 经典顺阶下行经过和弦纠偏：当上游因 B 低音把 G/B 误判成 Bm（或因 F# 低音把 D/F# 误判成 F#m）时自动修复
        # 例如 C -> [Bm] -> Am：若非顺阶/三音缺失且大调 V/3 的 5音(D)与根音(G)充足，还原为 G/B
        if qual == "min" and (b1 - b0) <= 4:
            cand_maj_root = (root - 4) % 12  # 若当前 root=B(11)，cand_maj_root=G(7)；若 root=F#(6)，cand_maj_root=D(2)
            cand_fifth = (cand_maj_root + 7) % 12
            min_fifth = (root + 7) % 12  # Bm 的五音 F#(6)
            is_passing_step = (
                prev_ch is not None
                and next_ch is not None
                and ((prev_ch["root"] - root) % 12 in (1, 2))
                and ((root - next_ch["root"]) % 12 in (1, 2))
            )
            if (
                cand_maj_root in scale_pcs
                and min_fifth not in scale_pcs
                and (is_passing_step or seg_c[cand_maj_root] >= seg_c[min_fifth] * 1.15)
                and seg_c[cand_fifth] >= 0.35
            ):
                root = cand_maj_root
                qual = "maj"
                bass_pc = (cand_maj_root + 4) % 12

        # 2) 色彩和弦升级（sus4 / 7 / m7b5）：采用严格阈值确保纯净三和弦不被误标
        p3_maj = (root + 4) % 12
        p4 = (root + 5) % 12
        p5 = (root + 7) % 12
        pb5 = (root + 6) % 12
        pb7 = (root + 10) % 12
        pmaj7 = (root + 11) % 12

        if qual == "maj":
            # sus4：四音显著强于大三音且根音/五音稳固（如 Gsus4 -> G, Dsus4 -> D, Esus4 -> E）
            if seg_c[p4] >= 0.62 and seg_c[p4] > seg_c[p3_maj] * 1.38 and seg_c[root] >= 0.60:
                qual = "sus4"
            else:
                # 属七和弦 V7 / 副属七和弦（如 E7 -> Am, G7 -> C, D7 -> G, C7 -> F）
                resolves_down_fifth = next_ch is not None and ((next_ch["root"] - root) % 12 == 5)
                b7_thresh = 0.48 if resolves_down_fifth else 0.62
                if (
                    seg_c[pb7] >= b7_thresh
                    and seg_c[pb7] > seg_c[pmaj7] * 1.55
                    and seg_c[p3_maj] >= 0.42
                    and bass_pc is None
                ):
                    qual = "7"
        elif qual == "min":
            # 半减七 m7b5（如 Bm7b5 -> E7 -> Am, F#m7b5 -> B7 -> Em）
            if seg_c[pb5] >= 0.55 and seg_c[pb5] > seg_c[p5] * 1.35 and seg_c[pb7] >= 0.42:
                qual = "m7b5"
                bass_pc = None

        # 3) 斜杠转位低音和弦确认（仅保留音乐上地道且吉他可按的核心转位，杜绝低音杂音制造怪异斜杠和弦）
        valid_slash_bass: int | None = None
        if bass_pc is not None and bass_pc != root and qual in ("maj", "min"):
            rel_b = (bass_pc - root) % 12
            if qual == "maj" and rel_b == 4:
                # 第一转位：G/B, D/F#, C/E, F/A, A/C#, Bb/D, Eb/G
                valid_slash_bass = bass_pc
            elif qual == "maj" and rel_b == 7 and seg_b_unit is not None and seg_b_unit[bass_pc] >= 0.62:
                # 第二转位延留低音：C/G, G/D
                valid_slash_bass = bass_pc
            elif qual == "maj" and rel_b == 2 and ((bass_pc - int(key_info["root"])) % 12 == 7):
                # 流行经典属低音挂九：F/G (C调), C/D (G调), G/A (D调)
                valid_slash_bass = bass_pc
            elif qual == "min" and rel_b == 10:
                # 小和弦顺阶低音下行：Am/G (-> F/F#m7b5), Em/D (-> C), Bm/A (-> G)
                valid_slash_bass = bass_pc

        new_item = {
            "start_beat": int(ch["start_beat"]),
            "end_beat": int(ch["end_beat"]),
            "root": root,
            "quality": qual,
            "name": format_chord_symbol(root, qual, valid_slash_bass),
        }
        if valid_slash_bass is not None:
            new_item["bass"] = valid_slash_bass

        if (
            enriched
            and enriched[-1]["name"] == new_item["name"]
            and enriched[-1]["end_beat"] == new_item["start_beat"]
        ):
            enriched[-1]["end_beat"] = new_item["end_beat"]
        else:
            enriched.append(new_item)

    return enriched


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
    *,
    bar_beat_starts: list[int] | None = None,
    enable_rich_chords: bool = False,
) -> list[dict]:
    """小节位置感知 + 顺阶语法转移矩阵 + 贝斯根音/第一转位协同加权的 Viterbi 和弦解码。"""
    n_beats = beat_chroma.shape[1]
    if n_beats == 0:
        return []

    if change_penalty is not None:
        bar_start_penalty = change_penalty * 0.75
        half_bar_penalty = change_penalty
        weak_beat_penalty = change_penalty * 1.6

    templates, metas = _build_chord_templates(key_info["root"], key_info["mode"])
    trans_extra = _build_harmonic_transition_penalties(metas)
    n_states = len(metas)  # 25

    norms = np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8
    chroma_unit = beat_chroma / norms

    max_energy = float(np.max(beat_energy)) + 1e-8
    rel_energy = beat_energy / max_energy

    scores = np.zeros((n_states, n_beats), dtype=float)
    bonuses = np.array([m["diatonic_bonus"] for m in metas[:24]], dtype=float)[:, None]
    raw_chord_sim = templates[:24] @ chroma_unit
    sim_mean = np.mean(raw_chord_sim, axis=0, keepdims=True)
    sim_std = np.std(raw_chord_sim, axis=0, keepdims=True) + 0.08
    scores[:24, :] = (raw_chord_sim - sim_mean) / (sim_std * 4.0) + raw_chord_sim + bonuses

    # 利用独立 Bass 轨做根音消歧，同时支持顺阶大三和弦第一转位低音（避免 G/B 被 B 低音强行顶成非顺阶 Bm）
    if beat_bass_chroma is not None and beat_bass_chroma.shape == beat_chroma.shape:
        b_norms = np.linalg.norm(beat_bass_chroma, axis=0, keepdims=True) + 1e-8
        bass_unit = beat_bass_chroma / b_norms
        bass_max = float(np.max(np.linalg.norm(beat_bass_chroma, axis=0))) + 1e-8
        bass_active = (np.linalg.norm(beat_bass_chroma, axis=0) >= 0.08 * bass_max).astype(float)
        for state_i in range(24):
            r = metas[state_i]["root"]
            scores[state_i, :] += bass_root_boost * bass_unit[r, :] * bass_active
            if metas[state_i]["quality"] == "maj" and metas[state_i]["is_diatonic"]:
                t3 = metas[state_i]["third"]
                scores[state_i, :] += (0.58 * bass_root_boost) * bass_unit[t3, :] * bass_active

    if no_chord_threshold > 0:
        scores[:24] *= np.minimum(1.0, rel_energy / no_chord_threshold)
    scores[24, :] = np.where(rel_energy < no_chord_threshold, 1.20, -0.80)

    scale_factor = 4.0
    # 将换和弦惩罚与发射得分尺度对齐（适度放大使单拍旋律经过音不再轻易击穿小节和弦稳定度）
    eff_bar_pen = bar_start_penalty * 2.15 if change_penalty is None else bar_start_penalty * 1.4
    eff_half_pen = half_bar_penalty * 2.25 if change_penalty is None else half_bar_penalty * 1.5
    eff_weak_pen = weak_beat_penalty * 2.10 if change_penalty is None else weak_beat_penalty * 1.6

    pos_in_bars = _beat_positions_in_bars(n_beats, first_bar_beat_idx, beats_per_bar, bar_beat_starts)

    dp = np.zeros((n_states, n_beats), dtype=float)
    backptr = np.zeros((n_states, n_beats), dtype=int)
    dp[:, 0] = scores[:, 0] * scale_factor

    for t in range(1, n_beats):
        beat_in_bar, cur_bar_len = pos_in_bars[t]
        if beat_in_bar == 0:
            pen = eff_bar_pen
        elif cur_bar_len == 4 and beat_in_bar == 2:
            pen = eff_half_pen
        else:
            pen = eff_weak_pen

        prev = dp[:, t - 1]
        for s in range(n_states):
            # 向量化计算从所有前驱状态转移到状态 s 的得分（包含顺阶功能转移附加惩罚）
            cand_vals = prev - pen - trans_extra[:, s] * 1.8
            cand_vals[s] = prev[s]
            best_p = int(np.argmax(cand_vals))
            dp[s, t] = cand_vals[best_p] + scores[s, t] * scale_factor
            backptr[s, t] = best_p

    path = [0] * n_beats
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_beats - 1, 0, -1):
        path[t - 1] = int(backptr[path[t], t])

    # The transition penalty can pull the first chord back onto a silent
    # strong beat. Never start a practice pattern in the recording's lead-in.
    for i, energy in enumerate(rel_energy):
        if energy >= 0.1 * no_chord_threshold:
            break
        path[i] = 24  # N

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

    if enable_rich_chords:
        chords = _enrich_slash_and_color_chords(chords, beat_chroma, beat_bass_chroma, key_info)
    return chords


def _detect_tail_modulation(
    beat_chroma: np.ndarray,
    beat_energy: np.ndarray,
    primary_key: dict,
    bar_beat_starts: list[int],
) -> dict | None:
    """检测流行歌曲后半段常见的升半音(+1)或升全音(+2)整体副歌转调。"""
    n_beats = beat_chroma.shape[1]
    if n_beats < 128 or len(bar_beat_starts) < 28:
        return None

    templates, _ = _build_chord_templates(0, "major")
    triad_tmpls = templates[:24]
    c_unit = beat_chroma / (np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8)
    best_triads = np.argmax(triad_tmpls @ c_unit, axis=0)

    p_root, p_mode = int(primary_key["root"]), str(primary_key["mode"])
    orig_set = _diatonic_triad_indices(p_root, p_mode)

    # 扫描歌曲 50%~88% 区间的小节起点作为潜在升调切入点
    min_bar_idx = len(bar_beat_starts) // 2
    max_bar_idx = len(bar_beat_starts) - 8
    best_mod: dict | None = None
    best_gain = 0.0

    for delta in (1, 2):
        mod_root = (p_root + delta) % 12
        mod_set = _diatonic_triad_indices(mod_root, p_mode)
        for b_i in range(min_bar_idx, max_bar_idx + 1):
            st_beat = bar_beat_starts[b_i]
            if st_beat >= n_beats - 24:
                break
            tail_e = beat_energy[st_beat:]
            e_sum = float(np.sum(tail_e))
            if e_sum <= 1e-6:
                continue
            w = tail_e / e_sum
            cov_orig = float(np.sum(np.isin(best_triads[st_beat:], list(orig_set)) * w))
            cov_mod = float(np.sum(np.isin(best_triads[st_beat:], list(mod_set)) * w))
            # 确保切入点之前确实属于原调，切入点之后显著倒向新调
            pre_start = max(0, st_beat - 32)
            pre_e = beat_energy[pre_start:st_beat]
            pre_w = pre_e / (float(np.sum(pre_e)) + 1e-8)
            pre_orig = float(np.sum(np.isin(best_triads[pre_start:st_beat], list(orig_set)) * pre_w))
            gain = cov_mod - cov_orig
            if pre_orig >= 0.62 and cov_mod >= 0.72 and gain >= 0.26 and gain > best_gain:
                best_gain = gain
                best_mod = {
                    "start_beat": int(st_beat),
                    "bar_index": int(b_i),
                    "semitones": delta,
                    "new_key_root": mod_root,
                    "new_key_mode": p_mode,
                    "new_key_name": f"{PITCH_NAMES[mod_root]} {p_mode}",
                }
    return best_mod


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
        spectrum = np.abs(
            librosa.cqt(y=y, sr=sr, hop_length=hop_length, tuning=tuning, n_bins=7 * 36, bins_per_octave=36)
        )
        spectrum[4 * 36 :] *= 0.55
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

    beat_arr = np.asarray(beats, dtype=float)
    valid_beats = beat_arr[beat_arr <= (len(y) / sr + 0.05)]
    if len(valid_beats) < 2:
        valid_beats = np.array([0.0, len(y) / sr])
    elif len(y) / sr - valid_beats[-1] > 0.05:
        valid_beats = np.append(valid_beats, len(y) / sr)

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

    bar_beat_starts, refined_downbeats = _reanchor_downbeats_with_accompaniment(
        valid_beats=valid_beats,
        downbeats=downbeats,
        beat_chroma=beat_chroma,
        beat_bass_chroma=beat_bass_chroma,
        beat_energy=beat_energy,
        beats_per_bar=beats_per_bar,
    )
    first_bar_beat_idx = bar_beat_starts[0] % max(1, beats_per_bar) if bar_beat_starts else 0

    # 先进行五度圈相邻调消歧（若存在曲末升调，则优先以前 65% 主体段落确定原调，防止曲末转调污染原调判断）
    chroma_weighted = chroma @ rms[: chroma.shape[1]]
    if n_intervals >= 64:
        pre_n = int(n_intervals * 0.68)
        pre_weighted = beat_chroma[:, :pre_n] @ beat_energy[:pre_n]
        key_info = _refine_key_against_fifth_confusion(
            pre_weighted,
            beat_chroma[:, :pre_n],
            beat_energy[:pre_n],
            beat_bass_chroma[:, :pre_n] if beat_bass_chroma is not None else None,
        )
    else:
        key_info = _refine_key_against_fifth_confusion(
            chroma_weighted, beat_chroma, beat_energy, beat_bass_chroma
        )

    modulation = _detect_tail_modulation(beat_chroma, beat_energy, key_info, bar_beat_starts)

    viterbi_kwargs = dict(
        beats_per_bar=beats_per_bar,
        bass_root_boost=float(cfg.get("bass_root_boost", 0.40)),
        bar_start_penalty=float(cfg.get("bar_start_change_penalty", 1.05)),
        half_bar_penalty=float(cfg.get("half_bar_change_penalty", 1.85)),
        weak_beat_penalty=float(cfg.get("weak_beat_change_penalty", 4.50)),
        no_chord_threshold=silence_ratio,
        enable_rich_chords=True,
    )

    if modulation is not None:
        split_b = int(modulation["start_beat"])
        pre_bars = [b for b in bar_beat_starts if b < split_b]
        post_bars = [b - split_b for b in bar_beat_starts if b >= split_b]
        chords_pre = decode_chords_viterbi(
            beat_chroma=beat_chroma[:, :split_b],
            beat_energy=beat_energy[:split_b],
            key_info=key_info,
            beat_bass_chroma=beat_bass_chroma[:, :split_b] if beat_bass_chroma is not None else None,
            first_bar_beat_idx=first_bar_beat_idx,
            bar_beat_starts=pre_bars,
            **viterbi_kwargs,
        )
        mod_key_info = {
            "root": modulation["new_key_root"],
            "mode": modulation["new_key_mode"],
            "name": modulation["new_key_name"],
        }
        chords_post = decode_chords_viterbi(
            beat_chroma=beat_chroma[:, split_b:],
            beat_energy=beat_energy[split_b:],
            key_info=mod_key_info,
            beat_bass_chroma=beat_bass_chroma[:, split_b:] if beat_bass_chroma is not None else None,
            first_bar_beat_idx=0,
            bar_beat_starts=post_bars,
            **viterbi_kwargs,
        )
        for c in chords_post:
            c["start_beat"] += split_b
            c["end_beat"] += split_b
            c["modulated"] = True
        chords = chords_pre + chords_post
        print(
            f"[S5] 检测到曲末升调: 第 {modulation['bar_index'] + 1} 小节起从 {key_info['name']} 升 {modulation['semitones']} 半音至 {modulation['new_key_name']}",
            flush=True,
        )
    else:
        chords = decode_chords_viterbi(
            beat_chroma=beat_chroma,
            beat_energy=beat_energy,
            key_info=key_info,
            beat_bass_chroma=beat_bass_chroma,
            first_bar_beat_idx=first_bar_beat_idx,
            bar_beat_starts=bar_beat_starts,
            **viterbi_kwargs,
        )

    # A syncopated bass often makes beat three louder than beat one.
    # If consecutive chord changes instead mark complete bars from the
    # first sound, do not print a spurious pickup and two half-bars.
    if (
        not modulation and len(chords) >= 4 and chords[0]["start_beat"] == 0
        and bar_beat_starts and bar_beat_starts[0] != 0
        and all(b - a == beats_per_bar for a, b in zip(bar_beat_starts, bar_beat_starts[1:]))
        and np.mean([c["start_beat"] % beats_per_bar == 0 for c in chords[1:]]) >= 0.8
    ):
        bar_beat_starts = list(range(0, len(valid_beats), beats_per_bar))
        refined_downbeats = [round(float(valid_beats[i]), 4) for i in bar_beat_starts]

    max_be = float(np.percentile(beat_energy, 95)) + 1e-8 if len(beat_energy) > 0 else 1.0
    beat_energy_norm = [round(float(min(1.2, e / max_be)), 4) for e in beat_energy]

    result = {
        "key": key_info,
        "chords": chords,
        "beat_energy": beat_energy_norm,
        "refined_downbeats": refined_downbeats,
        "bar_beat_starts": bar_beat_starts,
        "modulation": modulation,
    }
    save_json(job_dir / "harmony.json", result)
    print(f"[S5] 调性与和弦分析完成: 调性={key_info['name']}, 和弦段数={len(chords)}", flush=True)
    return result
