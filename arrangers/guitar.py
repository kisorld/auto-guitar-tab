"""S7 吉他弹唱 & 指弹编排引擎：
- 国内流行弹唱谱标准变调夹推导（C/G/Am/Em 开放指法，左手常驻 0~3 品）
- 自动段落结构感知：前奏 (Intro) / 主歌 (Verse) / 副歌 (Chorus) / 间奏 (Interlude) / 尾奏 (Outro)
- 真实日常练习【吉他弹唱谱】编排模型（默认首选音轨）：
  1. 前奏/间奏：舒适低把位（0~5 品）器乐引子 + 和弦根音支点，进唱前半小节留出换气提示和弦；
  2. 主歌（有人声演唱）：左手稳按开放和弦，右手交替经典抒情抓弦呼吸分解（根-3-抓12-3-2-3）与 53231323 分解，
     半小节换和弦自动重锚新根音，乐句末尾智能加入顺阶低音经过音（Bass Walk，如 C->2.5->Am、G->2.6->Em）；
  3. 副歌（情绪高潮）：自动推进至国民级民谣切分扫弦节奏型（↓ ↓↑ ‿↑↓↑ / 半小节 ↓ ↓↑），真实区分低音区重拍下扫 ↓ 与高音 1~3 弦轻巧回扫 ↑；
  4. 尾奏/收尾：慢速琶音全音符柱式收束和弦。
- 同时附带【纯分解弹唱谱（宿舍静音/全曲抒情）】与【指弹独奏参考谱（含人声主旋律+和弦）】供一键切换。
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arrangers.base import BaseArranger
from utils_io import load_config

PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

FRIENDLY_MAJOR_SHAPES = [(0, "C", 0.0), (7, "G", 0.12)]
FRIENDLY_MINOR_SHAPES = [(9, "Am", 0.0), (4, "Em", 0.12)]

# 标准调弦各弦空弦 MIDI (1弦=64 高音E .. 6弦=40 低音E)
STANDARD_STRING_MIDI: dict[int, int] = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}

# 24 个常用吉他和弦标准指法库: (首选低音根音弦号, {弦号: 品格})
CHORD_VOICINGS: dict[str, tuple[int, dict[int, int]]] = {
    "C": (5, {5: 3, 4: 2, 3: 0, 2: 1, 1: 0}),
    "Cm": (5, {5: 3, 4: 5, 3: 5, 2: 4, 1: 3}),
    "C#": (5, {5: 4, 4: 3, 3: 1, 2: 2, 1: 1}),
    "C#m": (5, {5: 4, 4: 6, 3: 6, 2: 5, 1: 4}),
    "D": (4, {4: 0, 3: 2, 2: 3, 1: 2}),
    "Dm": (4, {4: 0, 3: 2, 2: 3, 1: 1}),
    "Eb": (4, {4: 1, 3: 3, 2: 4, 1: 3}),
    "Ebm": (4, {4: 1, 3: 3, 2: 4, 1: 2}),
    "E": (6, {6: 0, 5: 2, 4: 2, 3: 1, 2: 0, 1: 0}),
    "Em": (6, {6: 0, 5: 2, 4: 2, 3: 0, 2: 0, 1: 0}),
    "F": (6, {6: 1, 5: 3, 4: 3, 3: 2, 2: 1, 1: 1}),
    "Fm": (6, {6: 1, 5: 3, 4: 3, 3: 1, 2: 1, 1: 1}),
    "F#": (6, {6: 2, 5: 4, 4: 4, 3: 3, 2: 2, 1: 2}),
    "F#m": (6, {6: 2, 5: 4, 4: 4, 3: 2, 2: 2, 1: 2}),
    "G": (6, {6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 3}),
    "Gm": (6, {6: 3, 5: 5, 4: 5, 3: 3, 2: 3, 1: 3}),
    "Ab": (6, {6: 4, 5: 6, 4: 6, 3: 5, 2: 4, 1: 4}),
    "Abm": (6, {6: 4, 5: 6, 4: 6, 3: 4, 2: 4, 1: 4}),
    "A": (5, {5: 0, 4: 2, 3: 2, 2: 2, 1: 0}),
    "Am": (5, {5: 0, 4: 2, 3: 2, 2: 1, 1: 0}),
    "Bb": (5, {5: 1, 4: 3, 3: 3, 2: 3, 1: 1}),
    "Bbm": (5, {5: 1, 4: 3, 3: 3, 2: 2, 1: 1}),
    "B": (5, {5: 2, 4: 4, 3: 4, 2: 4, 1: 2}),
    "Bm": (5, {5: 2, 4: 4, 3: 4, 2: 3, 1: 2}),
}

# 经典民谣弹唱顺阶低音经过音连接表: (当前和弦, 下一小节和弦) -> (弦号, 品格)
BASS_WALK_TRANSITIONS: dict[tuple[str, str], tuple[int, int]] = {
    ("C", "Am"): (5, 2),   # C -> G/B(5弦2品) -> Am
    ("Am", "C"): (5, 2),   # Am -> B(5弦2品) -> C
    ("Am", "Em"): (6, 3),  # Am -> G(6弦3品) -> Em
    ("Am", "F"): (6, 3),   # Am -> G(6弦3品) -> F
    ("G", "Em"): (6, 2),   # G -> D/F#(6弦2品) -> Em
    ("Em", "G"): (6, 2),   # Em -> F#(6弦2品) -> G
    ("Em", "C"): (5, 2),   # Em -> B(5弦2品) -> C
    ("G", "C"): (5, 2),    # G -> B(5弦2品) -> C
    ("C", "G"): (5, 2),    # C -> B(5弦2品) -> G
    ("D", "Bm"): (5, 4),   # D -> C#(5弦4品) -> Bm
    ("D", "Em"): (6, 2),   # D/F#(6弦2品) -> Em
}

SECTION_LABELS_CN: dict[str, tuple[str, str]] = {
    "ORIGINAL": ("独奏", "原版吉他声部"),
    "INTRO": ("前奏", "前奏引子"),
    "VERSE": ("主歌", "分解伴奏"),
    "CHORUS": ("副歌", "民谣扫弦"),
    "INTERLUDE": ("间奏", "间奏衔接"),
    "OUTRO": ("尾奏", "渐弱收尾"),
}


def choose_capo(key_root: int, key_mode: str, max_capo: int = 7) -> dict:
    """将原曲调性映射为最易按的 C/G/Am/Em 开放指法调，并计算变调夹品位。"""
    candidates = FRIENDLY_MAJOR_SHAPES if key_mode == "major" else FRIENDLY_MINOR_SHAPES
    best = None
    best_cost = 1e9
    for shape_root, shape_name, penalty in candidates:
        capo = (key_root - shape_root) % 12
        if capo <= max_capo:
            cost = capo * 0.35 + penalty
            if cost < best_cost:
                best_cost = cost
                best = {
                    "capo": capo,
                    "shape_root": shape_root,
                    "shape_key": shape_name,
                    "original_key": f"{PITCH_NAMES[key_root]} {key_mode}",
                }
    if best is None:
        return {
            "capo": 0,
            "shape_root": key_root,
            "shape_key": f"{PITCH_NAMES[key_root]}{'' if key_mode == 'major' else 'm'}",
            "original_key": f"{PITCH_NAMES[key_root]} {key_mode}",
        }
    return best


def transpose_chord_name(root: int, quality: str, capo: int) -> str:
    if root < 0 or quality == "none":
        return "N"
    rel_root = (root - capo) % 12
    suffix = "m" if quality == "min" else ""
    return f"{PITCH_NAMES[rel_root]}{suffix}"


def build_chord_diagrams_metadata(shaped_chords: list[dict]) -> list[dict]:
    """按出现顺序提取本曲用到的所有和弦指法图定义（1弦->6弦顺序，供 alphaTex \\chord 与网页卡片展示）。"""
    seen: set[str] = set()
    diagrams: list[dict] = []
    for ch in shaped_chords:
        name = ch["name"]
        if name in seen or name not in CHORD_VOICINGS:
            continue
        seen.add(name)
        bass_s, shape = CHORD_VOICINGS[name]
        # alphaTex \chord 顺序为 1弦(高音E) -> 6弦(低音E)，不弹的弦用 "x"
        frets_1_to_6 = [shape[s] if s in shape else "x" for s in range(1, 7)]
        # 文本习惯顺序为 6弦 -> 1弦，如 C: x32010
        grip_6_to_1 = "".join(str(shape[s]) if s in shape else "x" for s in range(6, 0, -1))
        diagrams.append(
            {
                "name": name,
                "bass_string": bass_s,
                "frets_1_to_6": frets_1_to_6,
                "grip_text": grip_6_to_1,
            }
        )
    return diagrams


def fold_pitch_to_guitar(
    notes: list[dict],
    capo: int,
    mode: str,
    min_midi: int = 40,
    max_midi: int = 76,
) -> list[dict]:
    """减去变调夹偏移后，将旋律折算进吉他舒适音区。"""
    if not notes:
        return []

    rel_pitches = [int(n["pitch"]) - capo for n in notes]
    global_shift = 0
    if mode in ("ARRANGE", "LEAD") and rel_pitches:
        best_score = -1e9
        for shift in (0, 12, -12, 24, -24):
            in_upper_melody = sum(1 for p in rel_pitches if 57 <= (p + shift) <= 74)
            in_playable = sum(1 for p in rel_pitches if 52 <= (p + shift) <= max_midi)
            too_high = sum(1 for p in rel_pitches if (p + shift) > max_midi)
            score = in_upper_melody * 2.5 + in_playable * 1.0 - too_high * 1.5 - abs(shift) * 0.01
            if score > best_score:
                best_score = score
                global_shift = shift

    melody_floor = 52 if mode in ("ARRANGE", "LEAD") else min_midi
    adapted = []
    for n in notes:
        p = int(n["pitch"]) - capo + global_shift
        while p < melody_floor:
            p += 12
        while p > max_midi:
            p -= 12
        item = dict(n)
        item["rel_pitch"] = p
        adapted.append(item)
    return adapted


def _candidate_positions_for_pitch(
    rel_pitch: int,
    string_open_midis: dict[int, int],
    max_fret: int,
) -> list[tuple[int, int]]:
    positions = []
    for s_num, open_midi in string_open_midis.items():
        fret = rel_pitch - open_midi
        if 0 <= fret <= max_fret:
            positions.append((s_num, fret))
    return positions


def _enumerate_group_fingerings(
    pitches: list[int],
    string_open_midis: dict[int, int],
    max_fret: int,
    max_span: int,
    weights: dict,
    max_candidates: int,
    prefer_high_strings: bool = False,
) -> list[tuple[float, float, list[tuple[int, int]]]]:
    per_pitch_opts = [_candidate_positions_for_pitch(p, string_open_midis, max_fret) for p in pitches]
    if any(len(opts) == 0 for opts in per_pitch_opts):
        return []

    w_span = float(weights.get("span", 1.0))
    w_fret = float(weights.get("fret_height", 0.35))
    w_open = float(weights.get("open_string_bonus", 0.55))

    valid: list[tuple[float, float, list[tuple[int, int]]]] = []
    for combo in itertools.product(*per_pitch_opts):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        fretted = [f for _, f in combo if f > 0]
        span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0
        if span > max_span:
            continue
        open_cnt = len(combo) - len(fretted)
        mean_fret = float(np.mean(fretted)) if fretted else 0.0
        string_pen = sum(max(0, s - 3) * 0.45 for s, _ in combo) if prefer_high_strings else 0.0
        cost = w_span * span + w_fret * mean_fret - w_open * open_cnt + string_pen
        combo_sorted = sorted(combo, key=lambda x: x[0])
        valid.append((cost, mean_fret, combo_sorted))

    valid.sort(key=lambda x: x[0])
    return valid[:max_candidates]


def assign_fingerings_dp(
    chord_groups: list[dict],
    guitar_cfg: dict,
    prefer_high_strings: bool = False,
    max_fret_override: int | None = None,
) -> list[dict]:
    """使用 Viterbi 动态规划分配最顺手的弦与品格。"""
    if not chord_groups:
        return []

    tuning_6_to_1 = list(guitar_cfg.get("tuning_midi", [40, 45, 50, 55, 59, 64]))
    string_open_midis = {6 - idx: int(m) for idx, m in enumerate(tuning_6_to_1)}

    max_fret = int(max_fret_override if max_fret_override is not None else guitar_cfg.get("max_fret", 12))
    max_span = int(guitar_cfg.get("max_hand_span", 4))
    max_cands = int(guitar_cfg.get("max_candidates_per_group", 50))
    weights = dict(guitar_cfg.get("weights", {}))
    if max_fret_override is not None and max_fret_override <= 7:
        # 前奏/间奏弹唱引子强烈偏好 0~5 品第一把位，方便立刻接主歌开放和弦
        weights["fret_height"] = float(weights.get("fret_height", 0.35)) * 1.9
        weights["open_string_bonus"] = float(weights.get("open_string_bonus", 0.55)) * 1.35
    w_shift = float(weights.get("position_shift", 1.6))

    all_candidates: list[list[tuple[float, float, list[tuple[int, int]]]]] = []
    for grp in chord_groups:
        notes_by_vel = sorted(grp["notes"], key=lambda n: -n.get("velocity", 0.5))
        active_subset = list(notes_by_vel)
        cands = []
        while active_subset and not cands:
            pitches = sorted({int(n["rel_pitch"]) for n in active_subset})
            cands = _enumerate_group_fingerings(
                pitches,
                string_open_midis,
                max_fret,
                max_span,
                weights,
                max_cands,
                prefer_high_strings=prefer_high_strings,
            )
            if not cands:
                active_subset.pop()

        if not cands:
            cands = [(0.0, 0.0, [(1, 0)])]
        all_candidates.append(cands)

    n_steps = len(all_candidates)
    dp_costs: list[np.ndarray] = []
    dp_ptrs: list[np.ndarray] = []
    dp_hand_pos: list[np.ndarray] = []

    first_cands = all_candidates[0]
    dp_costs.append(np.array([c[0] for c in first_cands], dtype=float))
    dp_ptrs.append(np.zeros(len(first_cands), dtype=int))
    dp_hand_pos.append(np.array([c[1] if c[1] > 0 else 2.0 for c in first_cands], dtype=float))

    for t in range(1, n_steps):
        curr_cands = all_candidates[t]
        prev_costs = dp_costs[t - 1]
        prev_pos = dp_hand_pos[t - 1]

        cur_cost_arr = np.zeros(len(curr_cands), dtype=float)
        cur_ptr_arr = np.zeros(len(curr_cands), dtype=int)
        cur_pos_arr = np.zeros(len(curr_cands), dtype=float)

        for j, (local_cost, hand_pos, _) in enumerate(curr_cands):
            if hand_pos == 0.0:
                trans_costs = prev_costs + local_cost
                best_i = int(np.argmin(trans_costs))
                cur_cost_arr[j] = trans_costs[best_i]
                cur_ptr_arr[j] = best_i
                cur_pos_arr[j] = prev_pos[best_i]
            else:
                trans_costs = prev_costs + local_cost + w_shift * np.abs(hand_pos - prev_pos)
                best_i = int(np.argmin(trans_costs))
                cur_cost_arr[j] = trans_costs[best_i]
                cur_ptr_arr[j] = best_i
                cur_pos_arr[j] = hand_pos

        dp_costs.append(cur_cost_arr)
        dp_ptrs.append(cur_ptr_arr)
        dp_hand_pos.append(cur_pos_arr)

    chosen_indices = [0] * n_steps
    chosen_indices[-1] = int(np.argmin(dp_costs[-1]))
    for t in range(n_steps - 1, 0, -1):
        chosen_indices[t - 1] = int(dp_ptrs[t][chosen_indices[t]])

    arranged_events = []
    for grp, idx in zip(chord_groups, chosen_indices):
        _, _, positions = all_candidates[len(arranged_events)][idx]
        arranged_events.append(
            {
                "start_tick": grp["start_tick"],
                "dur_ticks": grp["dur_ticks"],
                "positions": [{"string": s, "fret": f} for s, f in positions],
            }
        )
    return arranged_events


def _chord_at_tick(shaped_chords: list[dict], tick: int) -> str | None:
    for ch in shaped_chords:
        if ch["start_tick"] <= tick < ch["end_tick"]:
            return ch["name"]
    if shaped_chords and tick >= shaped_chords[-1]["end_tick"]:
        return shaped_chords[-1]["name"]
    return None


def _within_span(frets: list[int], max_span: int = 4) -> bool:
    nz = [f for f in frets if f > 0]
    if len(nz) <= 1:
        return True
    return (max(nz) - min(nz)) <= max_span


def detect_song_sections(
    folded_notes: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    base_ticks_per_beat: int,
    pickup_shift_beats: float,
    beat_energy: list[float] | None = None,
    tab_source: str = "vocals",
) -> list[str]:
    """根据人声/器乐分布、伴奏能量与旋律音高包络，自动划分每小节段落类型：
    INTRO (前奏) / VERSE (主歌) / CHORUS (副歌) / INTERLUDE (间奏) / OUTRO (尾奏)。
    """
    if num_bars <= 0:
        return []

    beats_per_bar = max(1, ticks_per_bar // base_ticks_per_beat)
    vocal_cnt = np.zeros(num_bars, dtype=int)
    inst_cnt = np.zeros(num_bars, dtype=int)
    vocal_pitches_per_bar: list[list[int]] = [[] for _ in range(num_bars)]

    has_explicit_inst = any(n.get("note_role") == "inst" for n in folded_notes)
    has_vocals_in_source = "vocals" in str(tab_source)

    for n in folded_notes:
        sb = float(n["onset_beat"]) + pickup_shift_beats
        st = max(0, int(round(sb * base_ticks_per_beat)))
        b = min(num_bars - 1, st // ticks_per_bar)
        role = n.get("note_role")
        if role == "inst" or (not has_vocals_in_source and role != "vocal"):
            inst_cnt[b] += 1
        else:
            vocal_cnt[b] += 1
            vocal_pitches_per_bar[b].append(int(n["pitch"]))

    # 若旧缓存任务未区分 note_role（全部默认为 vocal），但开头有明显器乐引子或长空拍
    if not has_explicit_inst and has_vocals_in_source and num_bars >= 16:
        # 仅将真正没有音符的前导/尾随空白小节标为前奏/尾奏
        pass

    vocal_bars = [b for b in range(num_bars) if vocal_cnt[b] > 0]
    if not vocal_bars:
        # 纯器乐曲但选择了弹唱伴奏模式：前 4 小节前奏，中间主歌/副歌按能量划分，最后 2 小节尾奏
        sections = ["VERSE"] * num_bars
        if num_bars >= 12:
            for b in range(min(4, num_bars)):
                sections[b] = "INTRO"
            for b in range(max(0, num_bars - 2), num_bars):
                sections[b] = "OUTRO"
        return sections

    first_v = vocal_bars[0]
    last_v = vocal_bars[-1]
    sections = ["VERSE"] * num_bars

    for b in range(0, first_v):
        sections[b] = "INTRO"

    if num_bars - 1 - last_v >= 2:
        for b in range(last_v + 1, num_bars):
            sections[b] = "OUTRO"

    # 识别中间连续 >= 2 小节无人声演唱的段落为间奏 (INTERLUDE)
    b = first_v
    while b <= last_v:
        if vocal_cnt[b] == 0:
            g_end = b
            while g_end <= last_v and vocal_cnt[g_end] == 0:
                g_end += 1
            if g_end - b >= 2:
                for k in range(b, g_end):
                    sections[k] = "INTERLUDE"
            b = g_end
        else:
            b += 1

    # 在有人声的段落中区分【主歌 VERSE】与【副歌 CHORUS】（仅对 >= 12 小节的真实歌曲启用副歌扫弦升级）
    if num_bars >= 12:
        bar_energy = np.zeros(num_bars, dtype=float)
        if beat_energy and len(beat_energy) > 0:
            be_arr = np.asarray(beat_energy, dtype=float)
            for b_i in range(num_bars):
                bt0 = max(0, int(round(b_i * beats_per_bar - pickup_shift_beats)))
                bt1 = max(bt0 + 1, int(round((b_i + 1) * beats_per_bar - pickup_shift_beats)))
                if bt0 < len(be_arr):
                    bar_energy[b_i] = float(np.mean(be_arr[bt0 : min(len(be_arr), bt1)]))
        else:
            # 兼容无 beat_energy 的旧缓存：用每小节旋律密度近似
            max_vc = max(1, int(np.max(vocal_cnt)))
            bar_energy = vocal_cnt.astype(float) / max_vc

        all_vp = [p for sub in vocal_pitches_per_bar for p in sub]
        p_lo = float(np.percentile(all_vp, 20)) if all_vp else 55.0
        p_hi = float(np.percentile(all_vp, 85)) if all_vp else 72.0
        p_span = max(4.0, p_hi - p_lo)

        bar_pitch_score = np.zeros(num_bars, dtype=float)
        last_p_val = 0.35
        for b_i in range(num_bars):
            if vocal_pitches_per_bar[b_i]:
                med_p = float(np.percentile(vocal_pitches_per_bar[b_i], 70))
                last_p_val = float(np.clip((med_p - p_lo) / p_span, 0.0, 1.0))
            bar_pitch_score[b_i] = last_p_val

        e_vals = [bar_energy[i] for i in range(num_bars) if sections[i] == "VERSE"]
        if len(e_vals) >= 8:
            e_lo, e_hi = float(np.percentile(e_vals, 20)), float(np.percentile(e_vals, 85))
            e_norm = np.clip((bar_energy - e_lo) / max(0.08, e_hi - e_lo), 0.0, 1.0)
            intensity = 0.58 * e_norm + 0.42 * bar_pitch_score

            # 按 4 小节乐句块平滑判定副歌（保证第一段开头至少 4 小节为主歌叙事分解，情绪递进自然）
            verse_indices = [i for i in range(num_bars) if sections[i] == "VERSE"]
            thresh = max(0.54, float(np.percentile(intensity[verse_indices], 55)))
            min_chorus_bar = first_v + min(8, max(4, len(verse_indices) // 4))

            b_cursor = first_v
            while b_cursor <= last_v:
                if sections[b_cursor] != "VERSE":
                    b_cursor += 1
                    continue
                # 取最多 4 小节的同段窗口
                win = []
                while len(win) < 4 and (b_cursor + len(win)) <= last_v and sections[b_cursor + len(win)] == "VERSE":
                    win.append(b_cursor + len(win))
                if win and win[0] >= min_chorus_bar and float(np.mean(intensity[win])) >= thresh:
                    for w_b in win:
                        sections[w_b] = "CHORUS"
                b_cursor += max(1, len(win))

    return sections


def _strum_positions(shape: dict[int, int], bass_s: int, region: str) -> list[dict]:
    """构建符合真人手腕扫弦物理规律的弦组：
    - 'bass': 重拍低音区下扫（根音弦 + 相邻 2 根中低音弦，稳固底盘不吵闹）
    - 'full': 饱满全和弦下扫（从根音弦扫到 1/2 弦）
    - 'treble': 轻巧手腕上挑回扫（仅扫高音 1~3 弦，彻底告别机器感全弦齐响！）
    """
    valid_strings = sorted(s for s in shape.keys() if s <= bass_s)
    if region == "bass":
        picked = [s for s in sorted(valid_strings, reverse=True) if s >= 3][:3]
        if not picked:
            picked = valid_strings[-3:]
    elif region == "treble":
        picked = [s for s in valid_strings if s <= 3]
        if len(picked) < 2:
            picked = valid_strings[:2]
    else:
        picked = valid_strings

    return sorted(
        [{"string": s, "fret": shape[s], "let_ring": True} for s in picked],
        key=lambda x: x["string"],
    )


def _bar_chord_segments(shaped_chords: list[dict], b_start: int, b_end: int) -> list[tuple[int, int, str]]:
    """提取单小节内的和弦切分段落（规整到 2-tick 八分网格，过滤碎抖动）。"""
    segs: list[tuple[int, int, str]] = []
    for ch in shaped_chords:
        ov_s = max(b_start, int(ch["start_tick"]))
        ov_e = min(b_end, int(ch["end_tick"]))
        if ov_e - ov_s >= 2 and ch["name"] in CHORD_VOICINGS:
            if segs and segs[-1][2] == ch["name"] and ov_s <= segs[-1][1]:
                segs[-1] = (segs[-1][0], ov_e, ch["name"])
            else:
                segs.append((ov_s, ov_e, ch["name"]))
    if not segs:
        fallback = _chord_at_tick(shaped_chords, b_start)
        if fallback and fallback in CHORD_VOICINGS:
            segs = [(b_start, b_end, fallback)]
    return segs


def _tempo_tier(bpm: float) -> str:
    """按曲速划分右手弹唱律动档位，防止中快歌塞满密集八分音符导致赶拍、手忙脚乱：
    - 'ballad' (< 86 BPM): 慢板抒情，适合细腻八分分解 (53231323) 与慢歌切分扫弦
    - 'mid'    (86 ~ 106 BPM): 中速叙事，第 1 拍四分音符扎稳根音留白，从容不赶拍
    - 'upbeat' (>= 106 BPM): 轻快中快板，采用经典四分“根音-抓弦 (咚-嚓-咚-嚓)”与稳健四分推进扫弦
    """
    if bpm >= 106.0:
        return "upbeat"
    if bpm >= 86.0:
        return "mid"
    return "ballad"


def _emit_fingerpick_segment(
    st: int,
    dur: int,
    ch_name: str,
    next_bar_chord: str | None,
    style: str = "standard",
    is_bar_end: bool = False,
    tempo_tier: str = "ballad",
    melody_hint_pos: dict | None = None,
) -> list[dict]:
    """根据曲速档位 (ballad / mid / upbeat) 为单个和弦区间生成协调、不赶拍的地道民谣分解伴奏。"""
    bass_s, shape = CHORD_VOICINGS[ch_name]

    def note_on(s: int) -> dict:
        actual_s = s if s in shape else bass_s
        return {"string": actual_s, "fret": shape[actual_s], "let_ring": True}

    pinch_12 = sorted([note_on(1), note_on(2)], key=lambda x: x["string"])
    if len({p["string"] for p in pinch_12}) < 2:
        pinch_12 = [note_on(1)]

    pinch_123 = sorted({p["string"]: p for p in [note_on(1), note_on(2), note_on(3)]}.values(), key=lambda x: x["string"])

    # 若前奏/间奏第 1 拍有舒适把位旋律音 (0~5品)，自然叠在根音上方形成带旋律色彩的前奏首拍，同时绝不打乱节奏网格
    lead_pinch: list[dict] | None = None
    if melody_hint_pos is not None:
        ms, mf = int(melody_hint_pos["string"]), int(melody_hint_pos["fret"])
        bf = shape[bass_s]
        if ms < bass_s and mf <= 5 and _within_span([bf, mf], 4):
            lead_pinch = sorted(
                [
                    {"string": ms, "fret": mf, "let_ring": True},
                    {"string": bass_s, "fret": bf, "let_ring": True},
                ],
                key=lambda x: x["string"],
            )

    events: list[dict] = []

    # 1) 4/4 拍整小节单和弦 (16 ticks)
    if dur == 16:
        walk = BASS_WALK_TRANSITIONS.get((ch_name, next_bar_chord or "")) if is_bar_end else None
        first_bass = lead_pinch if lead_pinch is not None else [note_on(bass_s)]
        first_br = 16 if len(first_bass) >= 2 else 0

        if style == "cue_breath":
            # 前奏最后一小节进唱提示：前半小节稳拍引出，后半小节二分音符温暖柱式延音留出开口换气空间
            if tempo_tier == "upbeat":
                seq = [
                    (0, 4, [note_on(bass_s)], "mf", 0),
                    (4, 4, pinch_12, "mp", 16),
                    (8, 8, _strum_positions(shape, bass_s, "full"), "mf", 38),
                ]
            else:
                seq = [
                    (0, 4, [note_on(bass_s)], "mf", 0),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 8, _strum_positions(shape, bass_s, "full"), "mf", 38),
                ]
        elif style == "build_up":
            # 主歌进副歌过渡推进小节：前半小节稳拍分解，后半小节渐强下扫铺垫
            if tempo_tier in ("upbeat", "mid"):
                seq = [
                    (0, 4, [note_on(bass_s)], "mp", 0),
                    (4, 4, pinch_12, "mp", 16),
                    (8, 4, _strum_positions(shape, bass_s, "bass"), "mf", 22),
                    (12, 4, _strum_positions(shape, bass_s, "full"), "f", 26),
                ]
            else:
                seq = [
                    (0, 2, [note_on(bass_s)], "mp", 0),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 2, [note_on(2)], "mp", 0),
                    (6, 2, [note_on(3)], "mp", 0),
                    (8, 4, _strum_positions(shape, bass_s, "bass"), "mf", 22),
                    (12, 2, _strum_positions(shape, bass_s, "full"), "f", 26),
                    (14, 2, _strum_positions(shape, bass_s, "treble"), "mf", -18),
                ]
        elif tempo_tier == "upbeat":
            # 轻快中快板 (>= 106 BPM)：经典民谣“根音 - 抓弦”四分/附点律动，清爽不赶拍
            alt_bass_s = 4 if (bass_s in (5, 6) and 4 in shape) else bass_s
            last_beat_pos = (
                [{"string": walk[0], "fret": walk[1], "let_ring": True}]
                if walk is not None
                else pinch_123
            )
            if style == "breathe":
                seq = [
                    (0, 6, first_bass, "mf", first_br),
                    (6, 2, [note_on(3)], "p", 0),
                    (8, 4, pinch_12, "mp", 16 if len(pinch_12) >= 2 else 0),
                    (12, 4, last_beat_pos, "mp" if walk else "p", 0 if walk else 16),
                ]
            else:
                seq = [
                    (0, 4, first_bass, "mf", first_br),
                    (4, 4, pinch_123, "mp", 18),
                    (8, 4, [note_on(alt_bass_s)], "mp", 0),
                    (12, 4, last_beat_pos, "mp", 0 if walk else 18),
                ]
        elif tempo_tier == "mid":
            # 中速叙事 (86 ~ 106 BPM)：第 1 拍用四分音符扎稳根音留出呼吸感，拒绝机械连弹 8 个八分音符
            end_pos = [{"string": walk[0], "fret": walk[1], "let_ring": True}] if walk else [note_on(2)]
            if style == "breathe":
                seq = [
                    (0, 4, first_bass, "mf", first_br),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 4, pinch_12, "mp", 15 if len(pinch_12) >= 2 else 0),
                    (12, 2, [note_on(3)], "p", 0),
                    (14, 2, end_pos, "mp" if walk else "p", 0),
                ]
            else:
                head_pos = (
                    lead_pinch
                    if lead_pinch is not None
                    else (sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"]) if (style == "phrase_head" and bass_s > 2) else [note_on(bass_s)])
                )
                seq = [
                    (0, 4, head_pos, "mf", 16 if len(head_pos) >= 2 else 0),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 2, [note_on(1)], "mp", 0),
                    (10, 2, [note_on(3)], "p", 0),
                    (12, 2, [note_on(2)], "mp", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": True}] if walk else [note_on(3)], "mp" if walk else "p", 0),
                ]
        else:
            # 慢板抒情 (< 86 BPM，如 59~75 BPM 抒情慢歌)：从容细腻的抓弦呼吸型与经典 53231323 分解
            if style == "breathe":
                seq = [
                    (0, 2, first_bass, "mf", first_br),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 4, pinch_12, "mp", 14 if len(pinch_12) >= 2 else 0),
                    (8, 2, [note_on(3)], "p", 0),
                    (10, 2, [note_on(2)], "mp", 0),
                    (12, 2, [note_on(3)], "p", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": True}] if walk else [note_on(2)], "mp" if walk else "p", 0),
                ]
            else:
                first_pos = (
                    lead_pinch
                    if lead_pinch is not None
                    else (
                        sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"])
                        if style == "phrase_head" and bass_s > 2
                        else [note_on(bass_s)]
                    )
                )
                seq = [
                    (0, 2, first_pos, "mf", 16 if len(first_pos) >= 2 else 0),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 2, [note_on(2)], "mp", 0),
                    (6, 2, [note_on(3)], "p", 0),
                    (8, 2, [note_on(1)], "mp", 0),
                    (10, 2, [note_on(3)], "p", 0),
                    (12, 2, [note_on(2)], "mp", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": True}] if walk else [note_on(3)], "mp" if walk else "p", 0),
                ]

        for rel_t, d_t, pos, dyn, br in seq:
            events.append(
                {
                    "start_tick": st + rel_t,
                    "dur_ticks": d_t,
                    "positions": pos,
                    "dynamics": dyn,
                    "brush_ticks": abs(br),
                    "brush_type": "bu" if br < 0 else ("bd" if br > 0 else None),
                }
            )
        return events

    # 2) 3/4 拍整小节单和弦 (12 ticks)
    if dur == 12:
        if tempo_tier == "upbeat":
            seq_34 = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 4, pinch_123, "mp", 18),
                (8, 4, pinch_123, "p", 18),
            ]
        else:
            seq_34 = [
                (0, 2, [note_on(bass_s)], "mf", 0),
                (2, 2, [note_on(3)], "p", 0),
                (4, 2, [note_on(2)], "mp", 0),
                (6, 2, [note_on(1)], "mp", 0),
                (8, 2, [note_on(2)], "mp", 0),
                (10, 2, [note_on(3)], "p", 0),
            ]
        for rel_t, d_t, pos, dyn, br in seq_34:
            events.append({"start_tick": st + rel_t, "dur_ticks": d_t, "positions": pos, "dynamics": dyn, "brush_ticks": br, "brush_type": "bd" if br > 0 else None})
        return events

    # 3) 半小节和弦 (8 ticks，一节两和弦：根据曲速留出充裕左手换和弦空间)
    if dur == 8:
        if tempo_tier == "upbeat":
            half_seq = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 4, pinch_123, "mp", 18),
            ]
        elif tempo_tier == "mid":
            half_seq = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 2, [note_on(3)], "p", 0),
                (6, 2, pinch_12, "mp", 14 if len(pinch_12) >= 2 else 0),
            ]
        else:
            half_seq = [
                (0, 2, [note_on(bass_s)], "mf", 0),
                (2, 2, [note_on(3)], "p", 0),
                (4, 2, pinch_12 if style == "breathe" else [note_on(1)], "mp", 14 if (style == "breathe" and len(pinch_12) >= 2) else 0),
                (6, 2, [note_on(3)] if style == "breathe" else [note_on(2)], "p", 0),
            ]
        for rel_t, d_t, pos, dyn, br in half_seq:
            events.append({"start_tick": st + rel_t, "dur_ticks": d_t, "positions": pos, "dynamics": dyn, "brush_ticks": br, "brush_type": "bd" if br > 0 else None})
        return events

    # 4) 其它短区间（如 4 ticks 一拍过门和弦）：中快歌直接弹一个干净四分双音，绝不硬塞碎八分
    if dur == 4 and tempo_tier in ("mid", "upbeat"):
        pos = sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"]) if bass_s > 2 else [note_on(bass_s)]
        return [{"start_tick": st, "dur_ticks": 4, "positions": pos, "dynamics": "mf", "brush_ticks": 15 if len(pos) >= 2 else 0, "brush_type": "bd" if len(pos) >= 2 else None}]

    t_cur = 0
    step_strings = [bass_s, 3, 2, 1, 3, 2]
    idx = 0
    while t_cur + 2 <= dur:
        if idx == 0 and dur >= 4 and bass_s > 2:
            pos = sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"])
            dyn, br = "mf", 15
        else:
            pos = [note_on(step_strings[idx % len(step_strings)])]
            dyn, br = ("mf" if idx == 0 else "p"), 0
        events.append({"start_tick": st + t_cur, "dur_ticks": 2, "positions": pos, "dynamics": dyn, "brush_ticks": br, "brush_type": "bd" if br > 0 else None})
        t_cur += 2
        idx += 1
    if t_cur < dur:
        events.append({"start_tick": st + t_cur, "dur_ticks": dur - t_cur, "positions": [note_on(bass_s)], "dynamics": "mp", "brush_ticks": 0})
    return events


def _emit_strum_segment(st: int, dur: int, ch_name: str, tempo_tier: str = "ballad") -> list[dict]:
    """根据曲速档位生成协调自然的副歌民谣扫弦节奏型。"""
    bass_s, shape = CHORD_VOICINGS[ch_name]
    bass_pos = _strum_positions(shape, bass_s, "bass")
    full_pos = _strum_positions(shape, bass_s, "full")
    treb_pos = _strum_positions(shape, bass_s, "treble")

    if dur == 16:
        if tempo_tier == "upbeat":
            # 轻快中快板 (>= 106 BPM)：清爽稳健四分推进扫弦 ↓  ↓  ↓  ↓↑ (4 + 4 + 4 + 2 + 2)
            pattern = [
                (0, 4, bass_pos, "f", "bd", 20),
                (4, 4, full_pos, "mf", "bd", 24),
                (8, 4, bass_pos, "mf", "bd", 20),
                (12, 2, full_pos, "mf", "bd", 24),
                (14, 2, treb_pos, "p", "bu", 16),
            ]
        elif tempo_tier == "mid":
            # 中速叙事 (86 ~ 106 BPM)：舒展民谣扫弦 ↓  ↓↑  ↓  ↓↑ (4 + 2 + 2 + 4 + 2 + 2)，正拍清晰不慌乱
            pattern = [
                (0, 4, bass_pos, "f", "bd", 20),
                (4, 2, full_pos, "mf", "bd", 24),
                (6, 2, treb_pos, "mp", "bu", 16),
                (8, 4, bass_pos, "mf", "bd", 20),
                (12, 2, full_pos, "mf", "bd", 24),
                (14, 2, treb_pos, "p", "bu", 16),
            ]
        else:
            # 慢板抒情 (< 86 BPM)：经典慢歌切分扫弦 ↓  ↓↑ (空)↑↓↑ (4 + 2 + 4 + 2 + 2 + 2)
            pattern = [
                (0, 4, bass_pos, "f", "bd", 20),
                (4, 2, full_pos, "mf", "bd", 26),
                (6, 4, treb_pos, "mp", "bu", 18),
                (10, 2, treb_pos, "mf", "bu", 18),
                (12, 2, full_pos, "mf", "bd", 24),
                (14, 2, treb_pos, "p", "bu", 16),
            ]
        return [
            {
                "start_tick": st + rel,
                "dur_ticks": dt,
                "positions": pos,
                "dynamics": dyn,
                "brush_type": btype,
                "brush_ticks": bticks,
            }
            for rel, dt, pos, dyn, btype, bticks in pattern
        ]

    if dur == 8:
        if tempo_tier == "upbeat":
            pattern_half = [
                (0, 4, bass_pos, "f", "bd", 20),
                (4, 4, full_pos, "mf", "bd", 24),
            ]
        else:
            pattern_half = [
                (0, 4, bass_pos, "f", "bd", 20),
                (4, 2, full_pos, "mf", "bd", 24),
                (6, 2, treb_pos, "mp", "bu", 16),
            ]
        return [
            {
                "start_tick": st + rel,
                "dur_ticks": dt,
                "positions": pos,
                "dynamics": dyn,
                "brush_type": btype,
                "brush_ticks": bticks,
            }
            for rel, dt, pos, dyn, btype, bticks in pattern_half
        ]

    if dur == 12:
        pattern_34 = [
            (0, 4, bass_pos, "f", "bd", 20),
            (4, 4 if tempo_tier == "upbeat" else 2, full_pos, "mf", "bd", 24),
        ]
        if tempo_tier == "upbeat":
            pattern_34.append((8, 4, full_pos, "mp", "bd", 22))
        else:
            pattern_34.extend([
                (6, 2, treb_pos, "mp", "bu", 16),
                (8, 2, full_pos, "mf", "bd", 22),
                (10, 2, treb_pos, "p", "bu", 16),
            ])
        return [
            {
                "start_tick": st + rel,
                "dur_ticks": dt,
                "positions": pos,
                "dynamics": dyn,
                "brush_type": btype,
                "brush_ticks": bticks,
            }
            for rel, dt, pos, dyn, btype, bticks in pattern_34
        ]

    return [
        {
            "start_tick": st,
            "dur_ticks": dur,
            "positions": full_pos,
            "dynamics": "mf",
            "brush_type": "bd",
            "brush_ticks": 22,
        }
    ]


def build_singing_practice_track(
    shaped_chords: list[dict],
    sections: list[str],
    intro_hook_events: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    bpm: float = 76.0,
    allow_strum: bool = True,
    max_span: int = 4,
) -> tuple[list[dict], dict[int, tuple[str, str]]]:
    """构建曲速协调、律动统一的日常【吉他弹唱谱】。"""
    tier = _tempo_tier(bpm)
    events: list[dict] = []
    section_markers: dict[int, tuple[str, str]] = {}

    # 提取前奏/间奏每小节强拍处的代表性低把位旋律音，只在不破坏稳定伴奏律动的前提下作为首拍点缀，
    # 彻底消除 Basic Pitch 碎切分休止符造成的“前奏忽快忽慢不协调”问题
    bar_lead_hint: dict[int, dict] = {}
    for ev in intro_hook_events:
        st_ev = int(ev["start_tick"])
        b_idx = st_ev // ticks_per_bar
        if 0 <= b_idx < num_bars and b_idx not in bar_lead_hint and (st_ev % ticks_per_bar) <= 2:
            if ev.get("positions"):
                bar_lead_hint[b_idx] = ev["positions"][0]

    prev_sec = None
    sec_local_idx = 0
    first_verse_seen = False
    is_current_first_verse = False

    for b in range(num_bars):
        b_start = b * ticks_per_bar
        b_end = (b + 1) * ticks_per_bar
        sec = sections[b] if b < len(sections) else "VERSE"

        if sec != prev_sec:
            sec_local_idx = 0
            if sec == "VERSE":
                is_current_first_verse = not first_verse_seen
                first_verse_seen = True
            if num_bars >= 4:
                if sec == "CHORUS" and not allow_strum:
                    section_markers[b] = ("副歌", "饱满分解推进")
                elif sec == "VERSE":
                    if tier == "upbeat":
                        sub_txt = "轻快根音抓弦"
                    elif tier == "mid":
                        sub_txt = "稳拍留白分解"
                    else:
                        sub_txt = "抒情抓弦分解" if is_current_first_verse else "流畅分解 53231323"
                    section_markers[b] = ("主歌", sub_txt)
                else:
                    section_markers[b] = SECTION_LABELS_CN.get(sec, ("段落", "弹唱伴奏"))
            prev_sec = sec
        else:
            sec_local_idx += 1

        segs = _bar_chord_segments(shaped_chords, b_start, b_end)
        if not segs:
            continue

        next_sec = sections[b + 1] if (b + 1) < len(sections) else None
        next_bar_ch = _chord_at_tick(shaped_chords, b_end) if (b + 1) < num_bars else None

        # 全曲最后一小节：温暖全音符慢琶音收束和弦
        if b == num_bars - 1 and num_bars >= 6:
            last_ch = segs[0][2]
            bass_s, shape = CHORD_VOICINGS[last_ch]
            events.append(
                {
                    "start_tick": b_start,
                    "dur_ticks": ticks_per_bar,
                    "positions": _strum_positions(shape, bass_s, "full"),
                    "dynamics": "mf",
                    "brush_type": "bd",
                    "brush_ticks": 48,
                }
            )
            continue

        # 1) 前奏 / 间奏：保持与全曲完全协调统一的稳定分解脉冲，进唱前最后一小节给二分音符换气提示和弦
        if sec in ("INTRO", "INTERLUDE"):
            if next_sec in ("VERSE", "CHORUS") and len(segs) == 1 and (segs[0][1] - segs[0][0]) == 16:
                events.extend(
                    _emit_fingerpick_segment(
                        b_start, 16, segs[0][2], next_bar_ch, style="cue_breath", tempo_tier=tier
                    )
                )
                continue

            for idx_seg, (s0, s1, cn) in enumerate(segs):
                is_last = idx_seg == len(segs) - 1
                events.extend(
                    _emit_fingerpick_segment(
                        st=s0,
                        dur=s1 - s0,
                        ch_name=cn,
                        next_bar_chord=next_bar_ch if (is_last and sec_local_idx % 2 == 1) else None,
                        style="breathe" if (sec_local_idx % 2 == 0) else "phrase_head",
                        is_bar_end=is_last,
                        tempo_tier=tier,
                        melody_hint_pos=bar_lead_hint.get(b) if idx_seg == 0 else None,
                    )
                )
            continue

        # 2) 副歌：曲速自适应民谣扫弦
        if sec == "CHORUS" and allow_strum:
            for s0, s1, cn in segs:
                events.extend(_emit_strum_segment(s0, s1 - s0, cn, tempo_tier=tier))
            continue

        # 3) 主歌 / 尾奏 / 纯分解副歌
        is_pre_chorus_build = allow_strum and sec == "VERSE" and next_sec == "CHORUS"
        for idx_seg, (s0, s1, cn) in enumerate(segs):
            seg_dur = s1 - s0
            is_last_seg = idx_seg == len(segs) - 1
            is_phrase_end = is_last_seg and ((sec_local_idx % 2 == 1) or next_sec != sec)

            if is_pre_chorus_build and len(segs) == 1 and seg_dur == 16:
                style = "build_up"
            elif sec == "OUTRO" or (sec == "VERSE" and is_current_first_verse and sec_local_idx < 8 and (sec_local_idx % 2 == 0)):
                style = "breathe"
            elif sec == "CHORUS" or (sec_local_idx % 4 == 0):
                style = "phrase_head"
            else:
                style = "standard"

            events.extend(
                _emit_fingerpick_segment(
                    st=s0,
                    dur=seg_dur,
                    ch_name=cn,
                    next_bar_chord=next_bar_ch if is_phrase_end else None,
                    style=style,
                    is_bar_end=is_phrase_end,
                    tempo_tier=tier,
                )
            )

    events.sort(key=lambda e: e["start_tick"])
    return events, section_markers


def enrich_melody_with_chord_tones(
    melody_events: list[dict],
    shaped_chords: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    max_span: int = 4,
    bar_offset_ticks: int = 0,
) -> list[dict]:
    """将单音旋律升级为【指弹合奏（旋律 + 强拍和弦根音/内音 + 空白拍分解伴奏填充）】。"""
    win_start = bar_offset_ticks
    win_end = bar_offset_ticks + num_bars * ticks_per_bar
    half_bar = max(2, ticks_per_bar // 2)
    chord_start_ticks = {int(c["start_tick"]) for c in shaped_chords}

    enriched_melody: list[dict] = []
    for ev in melody_events:
        st = int(ev["start_tick"])
        if st < win_start or st >= win_end:
            continue
        dur = min(int(ev["dur_ticks"]), win_end - st)
        pos_list = [dict(p) for p in ev["positions"]]
        ch_name = _chord_at_tick(shaped_chords, st)

        is_accent = ((st - win_start) % ticks_per_bar == 0) or ((st - win_start) % half_bar == 0) or (st in chord_start_ticks)
        if is_accent and ch_name and ch_name in CHORD_VOICINGS and len(pos_list) == 1:
            mel_s = int(pos_list[0]["string"])
            mel_f = int(pos_list[0]["fret"])
            mel_pitch = STANDARD_STRING_MIDI[mel_s] + mel_f
            bass_s, shape = CHORD_VOICINGS[ch_name]

            is_strong_downbeat = ((st - win_start) % ticks_per_bar == 0) or (st in chord_start_ticks)
            chosen: list[dict] = [{"string": mel_s, "fret": mel_f, "let_ring": is_strong_downbeat}]
            used_frets = [mel_f]

            bass_candidates = [bass_s] + [s for s in (6, 5, 4) if s != bass_s and s in shape]
            for bs in bass_candidates:
                if bs > mel_s and bs in shape:
                    bf = shape[bs]
                    b_pitch = STANDARD_STRING_MIDI[bs] + bf
                    if b_pitch < mel_pitch and _within_span(used_frets + [bf], max_span):
                        chosen.append({"string": bs, "fret": bf, "let_ring": True})
                        used_frets.append(bf)
                        break

            max_extra_inner = 2 if is_strong_downbeat else 1
            added_inner = 0
            for ins in (3, 4, 2, 5):
                if added_inner >= max_extra_inner:
                    break
                if ins <= mel_s or any(c["string"] == ins for c in chosen):
                    continue
                if ins in shape:
                    inf = shape[ins]
                    in_pitch = STANDARD_STRING_MIDI[ins] + inf
                    if in_pitch < mel_pitch and _within_span(used_frets + [inf], max_span):
                        chosen.append({"string": ins, "fret": inf, "let_ring": True})
                        used_frets.append(inf)
                        added_inner += 1

            chosen.sort(key=lambda x: x["string"])
            pos_list = chosen

        is_bar_downbeat = ((st - win_start) % ticks_per_bar == 0)
        if is_bar_downbeat and len(pos_list) >= 3:
            dyn_mark = "f"
        elif is_accent or dur >= 4:
            dyn_mark = "mf"
        else:
            dyn_mark = "mp"

        if len(pos_list) >= 4:
            brush = 34
        elif len(pos_list) == 3:
            brush = 26
        elif len(pos_list) == 2 and is_accent:
            brush = 16
        else:
            brush = 0

        enriched_melody.append(
            {
                "start_tick": st,
                "dur_ticks": dur,
                "positions": pos_list,
                "dynamics": dyn_mark,
                "brush_type": "bd" if brush > 0 else None,
                "brush_ticks": brush,
            }
        )

    filled_events: list[dict] = []
    cursor = win_start
    for ev in sorted(enriched_melody, key=lambda e: e["start_tick"]):
        st = ev["start_tick"]
        if st - cursor >= 4:
            filled_events.extend(_generate_arpeggio_fill(cursor, st, shaped_chords, step_ticks=2))
        filled_events.append(ev)
        cursor = st + ev["dur_ticks"]

    if win_end - cursor >= 4:
        filled_events.extend(_generate_arpeggio_fill(cursor, win_end, shaped_chords, step_ticks=2))

    filled_events.sort(key=lambda e: e["start_tick"])
    return filled_events


def _generate_arpeggio_fill(
    start_tick: int,
    end_tick: int,
    shaped_chords: list[dict],
    step_ticks: int = 2,
) -> list[dict]:
    """在旋律空白拍区间按当前和弦生成分解和弦过渡填充。"""
    events: list[dict] = []
    t = start_tick
    step_idx = 0
    while t + step_ticks <= end_tick:
        ch_name = _chord_at_tick(shaped_chords, t)
        if ch_name and ch_name in CHORD_VOICINGS:
            bass_s, shape = CHORD_VOICINGS[ch_name]
            pattern_strings = [bass_s, 3, 2, 3, 1, 3, 2, 3]
            bar_pos = (t % 16) // 2
            if step_idx == 0 or (t % 16 == 0):
                s_hi = 2 if 2 in shape else 1
                pos = sorted(
                    [
                        {"string": bass_s, "fret": shape[bass_s], "let_ring": True},
                        {"string": s_hi, "fret": shape[s_hi], "let_ring": True},
                    ],
                    key=lambda x: x["string"],
                )
                arp_dyn = "mf"
                arp_brush = 16
            else:
                target_s = pattern_strings[step_idx % len(pattern_strings)]
                if target_s not in shape:
                    target_s = bass_s
                pos = [{"string": target_s, "fret": shape[target_s], "let_ring": True}]
                arp_dyn = "mp" if bar_pos in (2, 4, 6) else "p"
                arp_brush = 0
            events.append(
                {
                    "start_tick": t,
                    "dur_ticks": step_ticks,
                    "positions": pos,
                    "dynamics": arp_dyn,
                    "brush_type": "bd" if arp_brush > 0 else None,
                    "brush_ticks": arp_brush,
                }
            )
        t += step_ticks
        step_idx += 1
    return events


def build_bar_chord_chart(
    chords: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    sections: list[str] | None = None,
) -> list[dict]:
    bars_summary = []
    prev_sec = None
    for b in range(num_bars):
        b_start = b * ticks_per_bar
        b_end = (b + 1) * ticks_per_bar
        bar_chords: list[str] = []
        for ch in chords:
            overlap = min(b_end, ch["end_tick"]) - max(b_start, ch["start_tick"])
            if overlap >= 2:
                if not bar_chords or bar_chords[-1] != ch["name"]:
                    bar_chords.append(ch["name"])
        sec_code = sections[b] if (sections and b < len(sections)) else "VERSE"
        sec_cn, pattern_cn = SECTION_LABELS_CN.get(sec_code, ("段落", "弹唱伴奏"))
        is_sec_start = sec_code != prev_sec
        prev_sec = sec_code
        bars_summary.append(
            {
                "bar": b + 1,
                "chords": bar_chords if bar_chords else ["-"],
                "display": " ".join(bar_chords) if bar_chords else "-",
                "section": sec_code,
                "section_cn": sec_cn,
                "pattern_cn": pattern_cn,
                "section_start": is_sec_start,
            }
        )
    return bars_summary


class GuitarArranger(BaseArranger):
    """吉他谱编排器：
    - 弹唱模式 (LEAD/ARRANGE) 默认优先产出适合日常练习的【吉他弹唱谱（前奏旋律+主歌分解+副歌扫弦）】，
      同时提供【纯分解弹唱谱（全曲舒缓指弹分解）】与【指弹独奏参考（主旋律+和弦合奏）】。
    - 原版吉他模式 (ORIGINAL) 产出原曲吉他声部复音扒谱。
    """

    def arrange(self, score: dict) -> dict:
        guitar_cfg = load_config()["guitar"]
        meta = score["meta"]
        mode = str(meta.get("mode", "LEAD"))

        base_ticks_per_beat = 4
        beats_per_bar = int(meta["time_signature"][0])
        ticks_per_bar = beats_per_bar * base_ticks_per_beat

        if mode in ("LEAD", "ARRANGE"):
            user_subdiv = int(guitar_cfg.get("lead_subdivision", 2))
        else:
            user_subdiv = int(guitar_cfg.get("original_subdivision", 4))
        grid_step = max(1, base_ticks_per_beat // max(1, user_subdiv))
        legato_gap_ticks = int(round(float(guitar_cfg.get("legato_max_gap_beats", 1.0)) * base_ticks_per_beat))

        capo_info = choose_capo(
            key_root=int(meta.get("key_root", 0)),
            key_mode=str(meta.get("key_mode", "major")),
            max_capo=int(guitar_cfg.get("max_capo", 7)),
        )
        capo = capo_info["capo"]

        beats = np.asarray(meta.get("beats", [0.0, 0.5]), dtype=float)
        downbeats = np.asarray(meta.get("downbeats", [0.0]), dtype=float)
        first_bar_beat = 0
        if len(downbeats) > 0 and len(beats) > 0:
            first_bar_beat = int(np.argmin(np.abs(beats - downbeats[0]))) % beats_per_bar
        pickup_shift_beats = (beats_per_bar - first_bar_beat) % beats_per_bar

        raw_notes = score["tracks"][0]["notes"] if score.get("tracks") else []
        max_midi = int(guitar_cfg.get("comfortable_max_midi", 74))
        if mode == "ORIGINAL":
            max_midi = max(max_midi, 64 + int(guitar_cfg.get("max_fret", 12)))

        folded_notes = fold_pitch_to_guitar(
            raw_notes,
            capo=capo,
            mode=mode,
            min_midi=int(min(guitar_cfg.get("tuning_midi", [40]))),
            max_midi=max_midi,
        )

        tick_buckets: dict[int, list[dict]] = {}
        for n in folded_notes:
            shifted_beat = float(n["onset_beat"]) + pickup_shift_beats
            st_raw = max(0, int(round(shifted_beat * base_ticks_per_beat)))
            st = int(round(st_raw / grid_step)) * grid_step
            dt_raw = max(grid_step, int(round(float(n["dur_beats"]) * base_ticks_per_beat)))
            dt = max(grid_step, int(round(dt_raw / grid_step)) * grid_step)
            tick_buckets.setdefault(st, []).append({**n, "start_tick": st, "dur_ticks": dt})

        sorted_ticks = sorted(tick_buckets.keys())
        chord_groups = []
        for idx, st in enumerate(sorted_ticks):
            bucket = tick_buckets[st]
            if mode in ("LEAD", "ARRANGE") and len(bucket) > 1:
                top_note = max(bucket, key=lambda x: (x.get("velocity", 0.5), x["rel_pitch"]))
                bucket = [top_note]

            raw_dur = max(item["dur_ticks"] for item in bucket)
            if idx + 1 < len(sorted_ticks):
                gap_to_next = sorted_ticks[idx + 1] - st
                if raw_dur > gap_to_next:
                    raw_dur = gap_to_next
                elif (gap_to_next - raw_dur) <= legato_gap_ticks:
                    raw_dur = gap_to_next
            raw_dur = max(grid_step, min(raw_dur, ticks_per_bar * 2))
            chord_groups.append({"start_tick": st, "dur_ticks": raw_dur, "notes": bucket})

        pure_melody_events = assign_fingerings_dp(
            chord_groups,
            guitar_cfg,
            prefer_high_strings=(mode in ("LEAD", "ARRANGE")),
        )

        # 为前奏/间奏单独计算一套限制在 0~5 品（最高不超过 7 品）的低把位舒适引子指法，避免弹唱前奏高把位乱跳
        low_pos_intro_groups = []
        for grp in chord_groups:
            adapted_grp_notes = []
            for item in grp["notes"]:
                rp = int(item["rel_pitch"])
                while rp > 69:  # A4 (1弦5品)，超过 5 品的高音折回第一把位自然音区
                    rp -= 12
                adapted_grp_notes.append({**item, "rel_pitch": rp})
            low_pos_intro_groups.append({**grp, "notes": adapted_grp_notes})

        intro_hook_events = (
            assign_fingerings_dp(
                low_pos_intro_groups,
                guitar_cfg,
                prefer_high_strings=True,
                max_fret_override=5,
            )
            if mode in ("LEAD", "ARRANGE")
            else []
        )

        shaped_chords = []
        for ch in score.get("chords", []):
            sb = float(ch["start_beat"]) + pickup_shift_beats
            eb = float(ch["end_beat"]) + pickup_shift_beats
            shaped_name = transpose_chord_name(int(ch["root"]), str(ch["quality"]), capo)
            if shaped_name != "N":
                st_c = max(0, int(round(sb * base_ticks_per_beat)))
                et_c = max(st_c + base_ticks_per_beat, int(round(eb * base_ticks_per_beat)))
                if shaped_chords and shaped_chords[-1]["name"] == shaped_name and st_c <= shaped_chords[-1]["end_tick"]:
                    shaped_chords[-1]["end_tick"] = max(shaped_chords[-1]["end_tick"], et_c)
                else:
                    shaped_chords.append(
                        {
                            "start_tick": st_c,
                            "end_tick": et_c,
                            "name": shaped_name,
                            "concert_name": ch["name"],
                        }
                    )

        max_event_tick = max((e["start_tick"] + e["dur_ticks"] for e in pure_melody_events), default=0)
        max_chord_tick = max((c["end_tick"] for c in shaped_chords), default=0)
        # Ignore a weak sustain at the end of an otherwise complete measure.
        # Keep any new attack or chord, even if it is very quiet.
        last_bar = (max_chord_tick // ticks_per_bar) * ticks_per_bar
        energy = meta.get("beat_energy", [])
        if (last_bar and 0 < max_chord_tick - last_bar <= base_ticks_per_beat
                and shaped_chords[-1]["start_tick"] < last_bar
                and len(energy) and energy[-1] < 0.25
                and (not pure_melody_events or pure_melody_events[-1]["start_tick"] < last_bar)):
            shaped_chords[-1]["end_tick"] = max_chord_tick = last_bar
        # A final note's short release tail should not create an otherwise empty bar.
        boundary = (max_event_tick // ticks_per_bar) * ticks_per_bar
        if (0 < max_event_tick - boundary <= 2 and max_chord_tick <= boundary
                and pure_melody_events and pure_melody_events[-1]["start_tick"] < boundary):
            pure_melody_events[-1]["dur_ticks"] = boundary - pure_melody_events[-1]["start_tick"]
            max_event_tick = boundary
        total_ticks = max(ticks_per_bar, max_event_tick, max_chord_tick)
        num_bars = int(np.ceil(total_ticks / ticks_per_bar))

        sections = (
            detect_song_sections(
                folded_notes=folded_notes,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                base_ticks_per_beat=base_ticks_per_beat,
                pickup_shift_beats=pickup_shift_beats,
                beat_energy=meta.get("beat_energy"),
                tab_source=str(meta.get("tab_source", "vocals")),
            )
            if mode in ("LEAD", "ARRANGE")
            else ["ORIGINAL"] * num_bars
        )

        bar_chords = build_bar_chord_chart(shaped_chords, num_bars, ticks_per_bar, sections=sections)
        chord_diagrams = build_chord_diagrams_metadata(shaped_chords)

        bpm_val = float(meta.get("bpm", 80.0))
        tier = _tempo_tier(bpm_val)

        if mode in ("LEAD", "ARRANGE") and shaped_chords:
            max_span_val = int(guitar_cfg.get("max_hand_span", 4))
            sing_strum_events, markers_main = build_singing_practice_track(
                shaped_chords=shaped_chords,
                sections=sections,
                intro_hook_events=intro_hook_events,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                bpm=bpm_val,
                allow_strum=True,
                max_span=max_span_val,
            )
            sing_finger_events, markers_finger = build_singing_practice_track(
                shaped_chords=shaped_chords,
                sections=sections,
                intro_hook_events=intro_hook_events,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                bpm=bpm_val,
                allow_strum=False,
                max_span=max_span_val,
            )
            solo_chord_melody_events = enrich_melody_with_chord_tones(
                pure_melody_events,
                shaped_chords,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                max_span=max_span_val,
            )
            arranged_tracks = [
                {
                    "name": "吉他弹唱谱 (前奏 + 主歌分解 + 副歌扫弦)",
                    "kind": "sing_practice",
                    "events": sing_strum_events,
                    "section_markers": {str(k): list(v) for k, v in markers_main.items()},
                },
                {
                    "name": "纯分解弹唱谱 (全曲舒缓指弹伴奏 · 不扫弦)",
                    "kind": "sing_fingerstyle",
                    "events": sing_finger_events,
                    "section_markers": {str(k): list(v) for k, v in markers_finger.items()},
                },
                {
                    "name": "指弹独奏参考 (含人声主旋律 + 和弦)",
                    "kind": "solo_reference",
                    "events": solo_chord_melody_events,
                    "section_markers": {},
                },
            ]
            primary_events = sing_strum_events
        else:
            arranged_tracks = [
                {
                    "name": "原版吉他声部",
                    "kind": "original",
                    "events": pure_melody_events,
                    "section_markers": {},
                },
            ]
            primary_events = pure_melody_events

        has_chorus_strum = "CHORUS" in sections
        if tier == "upbeat":
            verse_tip = "主歌 (轻快不赶拍)：根(4分) - 抓123(4分) - 根(4分) - 抓123(4分) “咚-嚓-咚-嚓”四分律动"
            chorus_tip = "副歌扫弦：↓(4分)  ↓(4分)  ↓(4分)  ↓↑(8分) 稳健四分推进" if has_chorus_strum else verse_tip
        elif tier == "mid":
            verse_tip = "主歌 (中速稳拍)：根(4分留白) - 3 - 2 - 抓(12)(4分) - 3 - 2（首拍四分扎稳根音，从容换弦）"
            chorus_tip = "副歌扫弦：↓(4分)  ↓↑(8分)  ↓(4分)  ↓↑(8分) 舒展对拍扫弦" if has_chorus_strum else verse_tip
        else:
            verse_tip = "主歌 (慢板抒情)：根 - 3 - 抓(12) - 3 - 2 - 3  与  5 - 3 - 2 - 3 - 1 - 3 - 2 - 3"
            chorus_tip = (
                "副歌扫弦：↓  ↓↑ (空)↑↓↑（第 1 拍扫低音根音弦，第 3 拍正拍空扫延音，上挑 ↑ 仅轻扫高音 1~3 弦）"
                if has_chorus_strum
                else "全曲分解：根 - 3 - 2 - 3 - 1 - 3 - 2 - 3（换和弦时重弹新根音）"
            )
        practice_guide = {
            "tempo_tier": tier,
            "verse_pattern": verse_tip,
            "chorus_pattern": chorus_tip,
        }
        if mode == "ORIGINAL":
            practice_guide = {"tempo_tier": tier}

        return {
            "instrument": "guitar",
            "meta": {
                "title": meta.get("title", "Untitled"),
                "bpm": meta.get("bpm", 96.0),
                "time_signature": meta.get("time_signature", [4, 4]),
                "original_key": capo_info["original_key"],
                "shape_key": capo_info["shape_key"],
                "capo": capo,
                "mode": mode,
                "tab_source": meta.get("tab_source", "unknown"),
                "subdivision": user_subdiv,
                "ticks_per_bar": ticks_per_bar,
                "num_bars": num_bars,
                "practice_guide": practice_guide,
            },
            "chord_diagrams": chord_diagrams,
            "bar_chords": bar_chords,
            "chords": shaped_chords,
            "events": primary_events,
            "tracks": arranged_tracks,
        }
