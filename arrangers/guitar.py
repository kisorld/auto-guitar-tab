"""S7 吉他弹唱 & 指弹编排引擎（高还原度升级版）：
- 基于【全曲实际和弦集大横按率最小化】的智能变调夹推导（支持 C/G/D/A/E/Am/Em/Dm 开放指法，免疫五度调性误判）
- 完整支持流行吉他核心和弦指法库：大小三和弦 + 斜杠转位低音（G/B, D/F#, C/E, Am/G, F/G 等）+ 七/挂留色彩和弦（7, maj7, m7, m7b5, sus4, add9）
- 支持曲中动态 2/4 呼吸扩展小节（variable bar_ticks）与曲末升调（转调）标注
- 真实前奏/间奏器乐 Riff 保留（双声部旋律+和弦根音，不再只留每小节第 1 拍 1 个音）
- 原曲伴奏律动特征驱动（Audio-Driven Groove）：支持右手拍弦切音 (Dead Note x)、摇滚闷音推进 ({pm})、16分细腻分解、三连音/3/4华尔兹与经典民谣分解/扫弦
- 乐句级八度连贯规划、指弹伴奏音高上限避让（杜绝抢 1 弦）、跨把位空弦撕裂抑制与同弦击勾弦 ({h}) / 滑音 ({sl}) 生成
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

FRIENDLY_MAJOR_SHAPES = [
    (0, "C", 0.0),
    (7, "G", 0.12),
    (2, "D", 0.72),
    (9, "A", 0.88),
    (4, "E", 0.96),
]
FRIENDLY_MINOR_SHAPES = [
    (9, "Am", 0.0),
    (4, "Em", 0.12),
    (2, "Dm", 0.72),
]

# 标准调弦各弦空弦 MIDI (1弦=64 高音E .. 6弦=40 低音E)
STANDARD_STRING_MIDI: dict[int, int] = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}

# 流行吉他核心和弦标准指法库: (首选低音根音弦号, {弦号: 品格})
CHORD_VOICINGS: dict[str, tuple[int, dict[int, int]]] = {
    # --- 24 个基础大/小三和弦 ---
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
    # --- 流行吉他高频斜杠转位低音和弦 (全部保持在 0~4 品舒适把位) ---
    "G/B": (5, {5: 2, 4: 0, 3: 0, 2: 3, 1: 3}),
    "C/E": (6, {6: 0, 5: 3, 4: 2, 3: 0, 2: 1, 1: 0}),
    "C/G": (6, {6: 3, 5: 3, 4: 2, 3: 0, 2: 1, 1: 0}),
    "D/F#": (6, {6: 2, 4: 0, 3: 2, 2: 3, 1: 2}),
    "Am/G": (6, {6: 3, 4: 2, 3: 2, 2: 1, 1: 0}),
    "F/G": (6, {6: 3, 4: 3, 3: 2, 2: 1, 1: 0}),
    "F/A": (5, {5: 0, 4: 3, 3: 2, 2: 1, 1: 1}),
    "C/D": (4, {4: 0, 3: 0, 2: 1, 1: 0}),
    "G/D": (4, {4: 0, 3: 0, 2: 0, 1: 3}),
    "G/A": (5, {5: 0, 4: 0, 3: 0, 2: 0, 1: 3}),
    "Em/D": (4, {4: 0, 3: 0, 2: 0, 1: 0}),
    "A/C#": (5, {5: 4, 4: 2, 3: 2, 2: 2, 1: 0}),
    "Bb/D": (4, {4: 0, 3: 3, 2: 3, 1: 1}),
    "Bm/A": (5, {5: 0, 4: 4, 3: 4, 2: 3, 1: 2}),
    # --- 七和弦 / 大七 / 小七 / 半减七 / 挂留 / 加九色彩和弦 ---
    "C7": (5, {5: 3, 4: 2, 3: 3, 2: 1, 1: 0}),
    "Cmaj7": (5, {5: 3, 4: 2, 3: 0, 2: 0, 1: 0}),
    "Cadd9": (5, {5: 3, 4: 2, 3: 0, 2: 3, 1: 0}),
    "Csus4": (5, {5: 3, 4: 3, 3: 0, 2: 1, 1: 1}),
    "D7": (4, {4: 0, 3: 2, 2: 1, 1: 2}),
    "Dmaj7": (4, {4: 0, 3: 2, 2: 2, 1: 2}),
    "Dm7": (4, {4: 0, 3: 2, 2: 1, 1: 1}),
    "Dm7b5": (4, {4: 0, 3: 1, 2: 1, 1: 1}),
    "Dsus4": (4, {4: 0, 3: 2, 2: 3, 1: 3}),
    "Dsus2": (4, {4: 0, 3: 2, 2: 3, 1: 0}),
    "E7": (6, {6: 0, 5: 2, 4: 0, 3: 1, 2: 0, 1: 0}),
    "Emaj7": (6, {6: 0, 5: 2, 4: 1, 3: 1, 2: 0, 1: 0}),
    "Em7": (6, {6: 0, 5: 2, 4: 0, 3: 0, 2: 0, 1: 0}),
    "Em7b5": (6, {6: 0, 5: 1, 4: 2, 3: 0, 2: 3, 1: 0}),
    "Esus4": (6, {6: 0, 5: 2, 4: 2, 3: 2, 2: 0, 1: 0}),
    "F7": (6, {6: 1, 5: 3, 4: 1, 3: 2, 2: 1, 1: 1}),
    "Fmaj7": (4, {4: 3, 3: 2, 2: 1, 1: 0}),
    "Fm7": (6, {6: 1, 5: 3, 4: 1, 3: 1, 2: 1, 1: 1}),
    "Fsus4": (6, {6: 1, 5: 3, 4: 3, 3: 3, 2: 1, 1: 1}),
    "F#7": (6, {6: 2, 5: 4, 4: 2, 3: 3, 2: 2, 1: 2}),
    "F#m7": (6, {6: 2, 4: 2, 3: 2, 2: 2, 1: 2}),
    "F#m7b5": (6, {6: 2, 4: 2, 3: 2, 2: 1, 1: 0}),
    "G7": (6, {6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 1}),
    "Gmaj7": (6, {6: 3, 4: 0, 3: 0, 2: 0, 1: 2}),
    "Gm7": (6, {6: 3, 5: 5, 4: 3, 3: 3, 2: 3, 1: 3}),
    "Gsus4": (6, {6: 3, 5: 3, 4: 0, 3: 0, 2: 1, 1: 3}),
    "A7": (5, {5: 0, 4: 2, 3: 0, 2: 2, 1: 0}),
    "Amaj7": (5, {5: 0, 4: 2, 3: 1, 2: 2, 1: 0}),
    "Am7": (5, {5: 0, 4: 2, 3: 0, 2: 1, 1: 0}),
    "Am7b5": (5, {5: 0, 4: 1, 3: 2, 2: 1, 1: 0}),
    "Asus4": (5, {5: 0, 4: 2, 3: 2, 2: 3, 1: 0}),
    "Asus2": (5, {5: 0, 4: 2, 3: 2, 2: 0, 1: 0}),
    "Bb7": (5, {5: 1, 4: 3, 3: 1, 2: 3, 1: 1}),
    "Bbmaj7": (5, {5: 1, 4: 3, 3: 2, 2: 3, 1: 1}),
    "B7": (5, {5: 2, 4: 1, 3: 2, 2: 0, 1: 2}),
    "Bm7": (5, {5: 2, 4: 0, 3: 2, 2: 0, 1: 2}),
    "Bm7b5": (5, {5: 2, 4: 3, 3: 2, 2: 3}),
    "Bsus4": (5, {5: 2, 4: 4, 3: 4, 2: 0, 1: 0}),
}

EASY_OPEN_CHORDS: set[str] = {
    "C", "G", "D", "A", "E", "Am", "Em", "Dm",
    "G/B", "D/F#", "C/E", "C/G", "Am/G", "F/G", "C/D", "G/D", "G/A", "Em/D", "A/C#",
    "Cmaj7", "Cadd9", "C7", "D7", "Dmaj7", "Dm7", "Dsus4", "Dsus2",
    "E7", "Em7", "Esus4", "Fmaj7", "F#m7b5", "G7", "Gmaj7", "Gsus4",
    "A7", "Amaj7", "Am7", "Asus4", "Asus2", "B7", "Bm7", "Bm7b5", "Bsus4",
}

COMMON_SINGLE_BARRES: set[str] = {"F", "Bm", "F#m", "C#m", "F/A", "Bb/D"}

# 经典民谣弹唱顺阶低音经过音连接表: (当前和弦, 下一小节和弦) -> (弦号, 品格)
BASS_WALK_TRANSITIONS: dict[tuple[str, str], tuple[int, int]] = {
    ("C", "Am"): (5, 2),
    ("C", "Am7"): (5, 2),
    ("Am", "C"): (5, 2),
    ("Am", "Em"): (6, 3),
    ("Am", "F"): (6, 3),
    ("Am", "G"): (6, 2),
    ("G", "Em"): (6, 2),
    ("G", "Em7"): (6, 2),
    ("Em", "G"): (6, 2),
    ("Em", "C"): (5, 2),
    ("Em", "Dm"): (5, 2),
    ("G", "C"): (5, 2),
    ("C", "G"): (5, 2),
    ("C", "F"): (4, 3),
    ("F", "C"): (5, 2),
    ("F", "Em"): (6, 1),
    ("Dm", "C"): (5, 2),
    ("D", "Bm"): (5, 4),
    ("D", "Em"): (6, 2),
    ("A", "F#m"): (6, 4),
    ("E", "C#m"): (5, 2),
}

SECTION_LABELS_CN: dict[str, tuple[str, str]] = {
    "ORIGINAL": ("独奏", "原版吉他声部"),
    "INTRO": ("前奏", "前奏引子"),
    "VERSE": ("主歌", "分解伴奏"),
    "CHORUS": ("副歌", "民谣扫弦"),
    "INTERLUDE": ("间奏", "间奏衔接"),
    "OUTRO": ("尾奏", "渐弱收尾"),
}


def get_chord_voicing(ch_name: str) -> tuple[int, dict[int, int]] | None:
    """安全获取和弦按法：若特殊扩展或罕见斜杠转位未单独定义，自动优雅降级到同根音基础三和弦指法。"""
    if not ch_name or ch_name in ("N", "-"):
        return None
    if ch_name in CHORD_VOICINGS:
        return CHORD_VOICINGS[ch_name]
    base = ch_name.split("/", 1)[0]
    if base in CHORD_VOICINGS:
        return CHORD_VOICINGS[base]
    # 剥离色彩后缀回退到 maj / min
    for p_name in sorted(PITCH_NAMES, key=len, reverse=True):
        if base.startswith(p_name):
            rest = base[len(p_name) :]
            fallback = f"{p_name}m" if rest.startswith("m") and not rest.startswith("maj") else p_name
            return CHORD_VOICINGS.get(fallback)
    return None


def transpose_chord_name(root: int, quality: str, capo: int, bass: int | None = None) -> str:
    if root < 0 or quality == "none":
        return "N"
    rel_root = (root - capo) % 12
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
    base_name = f"{PITCH_NAMES[rel_root]}{suffix}"
    if bass is not None and int(bass) >= 0:
        rel_bass = (int(bass) - capo) % 12
        if rel_bass != rel_root:
            slash_cand = f"{base_name}/{PITCH_NAMES[rel_bass]}"
            if slash_cand in CHORD_VOICINGS:
                return slash_cand
    return base_name


def _chord_grip_difficulty(shaped_name: str) -> float:
    if shaped_name in EASY_OPEN_CHORDS:
        return 0.04
    if shaped_name in COMMON_SINGLE_BARRES:
        return 0.85 if shaped_name == "F" else 0.92
    base = shaped_name.split("/", 1)[0]
    if base in EASY_OPEN_CHORDS:
        return 0.12
    if base in COMMON_SINGLE_BARRES:
        return 0.95
    return 2.55


def choose_capo(
    key_root: int,
    key_mode: str,
    max_capo: int = 7,
    chords: list[dict] | None = None,
) -> dict:
    """将原曲调性映射为最易按的开放指法调并计算变调夹品位。
    当提供全曲实际和弦序列 chords 时，联合最小化【全曲大横按持续时长代价 + 指法调陌生度 + 变调夹高度】，
    即使上游发生五度调性误判（如 B major 误判为 F# major），也能自动锁定横按最少的真实开放指法调！
    """
    primary_chords = [c for c in (chords or []) if not c.get("modulated") and int(c.get("root", -1)) >= 0]
    if not primary_chords:
        # 无和弦上下文时保持经典 C/G/Am/Em 查表兼容行为
        candidates = FRIENDLY_MAJOR_SHAPES[:2] if key_mode == "major" else FRIENDLY_MINOR_SHAPES[:2]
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
        if best is not None:
            return best
        return {
            "capo": 0,
            "shape_root": key_root,
            "shape_key": f"{PITCH_NAMES[key_root]}{'' if key_mode == 'major' else 'm'}",
            "original_key": f"{PITCH_NAMES[key_root]} {key_mode}",
        }

    total_beats = sum(max(1.0, float(c["end_beat"]) - float(c["start_beat"])) for c in primary_chords)
    shape_table = FRIENDLY_MAJOR_SHAPES if key_mode == "major" else FRIENDLY_MINOR_SHAPES

    # 识别和弦集合在各品位 Capo 下最匹配的开放调指法与实际按弦难度
    best_plan: dict | None = None
    best_total_cost = 1e9

    for capo in range(0, max_capo + 1):
        grip_cost_sum = 0.0
        shaped_beat_weights: dict[str, float] = {}
        for c in primary_chords:
            dur_b = max(1.0, float(c["end_beat"]) - float(c["start_beat"]))
            s_name = transpose_chord_name(int(c["root"]), str(c["quality"]), capo, c.get("bass"))
            grip_cost_sum += dur_b * _chord_grip_difficulty(s_name)
            base_s = s_name.split("/", 1)[0]
            shaped_beat_weights[base_s] = shaped_beat_weights.get(base_s, 0.0) + dur_b

        avg_grip_cost = grip_cost_sum / max(1.0, total_beats)

        # 挑选在该 Capo 下最契合本曲顺阶和弦与原调关系的指法调名（如 C / G / D / A / E 或 Am / Em / Dm）
        best_shape_for_capo = None
        best_shape_score = 1e9
        for shape_root, shape_name, shape_pen in shape_table:
            implied_concert_root = (shape_root + capo) % 12
            # 与上游识别调一致给首选奖励；若相差纯五度/纯四度（常见五度混淆），只要和弦按法显著更轻松也允许纠偏
            semi_dist = (implied_concert_root - key_root) % 12
            if semi_dist == 0:
                key_align_pen = 0.0
            elif semi_dist in (5, 7):
                key_align_pen = 0.42
            else:
                key_align_pen = 1.65

            # 检查该开放指法调的主和弦与属/下属和弦是否在谱面真实出现
            if key_mode == "major":
                core_names = {
                    PITCH_NAMES[shape_root],
                    PITCH_NAMES[(shape_root + 5) % 12],
                    PITCH_NAMES[(shape_root + 7) % 12],
                    f"{PITCH_NAMES[(shape_root + 9) % 12]}m",
                }
            else:
                core_names = {
                    f"{PITCH_NAMES[shape_root]}m",
                    PITCH_NAMES[(shape_root + 3) % 12],
                    PITCH_NAMES[(shape_root + 8) % 12],
                    PITCH_NAMES[(shape_root + 10) % 12],
                }
            core_cov = sum(w for nm, w in shaped_beat_weights.items() if nm in core_names) / max(1.0, total_beats)
            s_cost = shape_pen + key_align_pen - 0.55 * core_cov
            if s_cost < best_shape_score:
                best_shape_score = s_cost
                best_shape_for_capo = (shape_root, shape_name, implied_concert_root)

        if best_shape_for_capo is None:
            continue
        sh_root, sh_name, implied_root = best_shape_for_capo
        total_cost = avg_grip_cost * 2.1 + best_shape_score + capo * 0.14
        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_plan = {
                "capo": capo,
                "shape_root": sh_root,
                "shape_key": sh_name,
                "original_key": f"{PITCH_NAMES[implied_root]} {key_mode}",
            }

    if best_plan is not None:
        return best_plan
    return choose_capo(key_root, key_mode, max_capo=max_capo, chords=None)


def build_chord_diagrams_metadata(shaped_chords: list[dict]) -> list[dict]:
    """按出现顺序提取本曲用到的所有和弦指法图定义（1弦->6弦顺序，供 alphaTex \\chord 与网页卡片展示）。"""
    seen: set[str] = set()
    diagrams: list[dict] = []
    for ch in shaped_chords:
        name = ch["name"]
        voicing = get_chord_voicing(name)
        if name in seen or voicing is None:
            continue
        seen.add(name)
        bass_s, shape = voicing
        frets_1_to_6 = [shape[s] if s in shape else "x" for s in range(1, 7)]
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


ARRANGED_MODES = ("ARRANGE", "LEAD", "FINGERSTYLE")


def fold_pitch_to_guitar(
    notes: list[dict],
    capo: int,
    mode: str,
    min_midi: int = 40,
    max_midi: int = 76,
) -> list[dict]:
    """减去变调夹偏移后，按乐句（Phrase）为单位整体规划八度并折算进吉他音区，保护副歌高潮旋律线条不断裂。"""
    if not notes:
        return []

    rel_pitches = [int(n["pitch"]) - capo for n in notes]
    global_shift = 0
    if mode in ARRANGED_MODES and rel_pitches:
        best_score = -1e9
        for shift in (0, 12, -12, 24, -24):
            in_upper_melody = sum(1 for p in rel_pitches if 57 <= (p + shift) <= min(75, max_midi))
            in_playable = sum(1 for p in rel_pitches if 52 <= (p + shift) <= max_midi)
            too_high = sum(1 for p in rel_pitches if (p + shift) > max_midi)
            score = in_upper_melody * 2.5 + in_playable * 1.0 - too_high * 1.6 - abs(shift) * 0.01
            if score > best_score:
                best_score = score
                global_shift = shift

    melody_floor = max(min_midi, 52) if mode in ARRANGED_MODES else min_midi
    if melody_floor > max_midi:
        melody_floor = min_midi

    # 按唱词换气间隔 (>= 0.70s) 划分乐句，同一乐句尽量采用统一的局部八度偏移以维持旋律起伏方向
    phrases: list[list[dict]] = []
    for n in notes:
        if (
            phrases
            and mode in ARRANGED_MODES
            and (float(n.get("onset_s", 0.0)) - float(phrases[-1][-1].get("offset_s", 0.0))) < 0.70
        ):
            phrases[-1].append(n)
        else:
            phrases.append([n])

    adapted: list[dict] = []
    for phrase in phrases:
        phrase_shift = global_shift
        if mode in ARRANGED_MODES and len(phrase) >= 2:
            base_ps = [int(x["pitch"]) - capo for x in phrase]
            best_ph_sc = -1e9
            for cand_sh in (global_shift, global_shift - 12, global_shift + 12):
                in_bounds = sum(1 for p in base_ps if melody_floor <= (p + cand_sh) <= max_midi)
                # 严厉惩罚需要在同一乐句内部硬折八度的情况
                wraps = len(base_ps) - in_bounds
                sc = in_bounds * 3.0 - wraps * 2.5 - (0.35 if cand_sh != global_shift else 0.0)
                if sc > best_ph_sc:
                    best_ph_sc = sc
                    phrase_shift = cand_sh

        for n in phrase:
            p = int(n["pitch"]) - capo + phrase_shift
            while p < melody_floor:
                p += 12
            while p > max_midi:
                p -= 12
            if p < min_midi:
                p = min_midi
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
        # 抑制“空弦 + 高把位(>=6品)”的反物理手位撕裂组合（如 10.1 + 0.3），引导同把位自然按弦
        high_open_tear_pen = 0.0
        if open_cnt > 0 and fretted and max(fretted) >= 6:
            high_open_tear_pen = (max(fretted) - 5) * 0.62
        cost = w_span * span + w_fret * mean_fret - w_open * open_cnt + string_pen + high_open_tear_pen
        combo_sorted = sorted(combo, key=lambda x: x[0])
        valid.append((cost, mean_fret, combo_sorted))

    valid.sort(key=lambda x: x[0])
    return valid[:max_candidates]


def _velocity_to_dynamics(vel: float) -> str:
    if vel >= 0.82:
        return "f"
    if vel >= 0.56:
        return "mf"
    if vel >= 0.34:
        return "mp"
    return "p"


def assign_fingerings_dp(
    chord_groups: list[dict],
    guitar_cfg: dict,
    prefer_high_strings: bool = False,
    max_fret_override: int | None = None,
    annotate_articulations: bool = False,
) -> list[dict]:
    """使用 Viterbi 动态规划分配最顺手的弦与品格，支持保留动态层次与同弦连奏（击勾弦/滑音）。"""
    if not chord_groups:
        return []

    tuning_6_to_1 = list(guitar_cfg.get("tuning_midi", [40, 45, 50, 55, 59, 64]))
    string_open_midis = {6 - idx: int(m) for idx, m in enumerate(tuning_6_to_1)}

    max_fret = int(max_fret_override if max_fret_override is not None else guitar_cfg.get("max_fret", 12))
    max_span = int(guitar_cfg.get("max_hand_span", 4))
    max_cands = int(guitar_cfg.get("max_candidates_per_group", 50))
    weights = dict(guitar_cfg.get("weights", {}))
    if max_fret_override is not None and max_fret_override <= 7:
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
        prev_cands = all_candidates[t - 1]
        prev_costs = dp_costs[t - 1]
        prev_pos = dp_hand_pos[t - 1]

        cur_cost_arr = np.zeros(len(curr_cands), dtype=float)
        cur_ptr_arr = np.zeros(len(curr_cands), dtype=int)
        cur_pos_arr = np.zeros(len(curr_cands), dtype=float)

        for j, (local_cost, hand_pos, curr_combo) in enumerate(curr_cands):
            # 单音旋律相邻音同弦/邻弦音色连贯微奖，减少无谓跨三根弦跳跃
            str_jump_pen = np.zeros(len(prev_cands), dtype=float)
            if len(curr_combo) == 1:
                cs = curr_combo[0][0]
                for pi, (_, _, p_combo) in enumerate(prev_cands):
                    if len(p_combo) == 1:
                        ds = abs(cs - p_combo[0][0])
                        if ds >= 2:
                            str_jump_pen[pi] = (ds - 1) * 0.28

            if hand_pos == 0.0:
                trans_costs = prev_costs + local_cost + str_jump_pen
                best_i = int(np.argmin(trans_costs))
                cur_cost_arr[j] = trans_costs[best_i]
                cur_ptr_arr[j] = best_i
                cur_pos_arr[j] = prev_pos[best_i]
            else:
                trans_costs = prev_costs + local_cost + w_shift * np.abs(hand_pos - prev_pos) + str_jump_pen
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
    for step_i, (grp, idx) in enumerate(zip(chord_groups, chosen_indices)):
        _, _, positions = all_candidates[step_i][idx]
        mean_vel = float(np.mean([float(n.get("velocity", 0.6)) for n in grp["notes"]])) if grp.get("notes") else 0.6
        pos_dicts = [
            {
                "string": s,
                "fret": f,
                # 在指弹/原版复音模式下对中低音弦赋予自然共鸣延音（后续导出器会在换和弦边界自动止音防串音）
                "let_ring": bool(annotate_articulations and (s >= 4 or len(positions) >= 2)),
            }
            for s, f in positions
        ]
        ev: dict = {
            "start_tick": grp["start_tick"],
            "dur_ticks": grp["dur_ticks"],
            "positions": pos_dicts,
        }
        if annotate_articulations:
            ev["dynamics"] = _velocity_to_dynamics(mean_vel)
            if len(pos_dicts) >= 3:
                ev["brush_type"] = "bd"
                ev["brush_ticks"] = 68
        arranged_events.append(ev)

    # 为相邻短时值同弦大二度/小二度单音标记地道击勾弦 {h} 或短滑音 {sl}
    if annotate_articulations and len(arranged_events) >= 2:
        for i in range(len(arranged_events) - 1):
            cur_ev = arranged_events[i]
            nxt_ev = arranged_events[i + 1]
            if (
                len(cur_ev["positions"]) == 1
                and len(nxt_ev["positions"]) == 1
                and cur_ev["dur_ticks"] <= 2
                and cur_ev["start_tick"] + cur_ev["dur_ticks"] == nxt_ev["start_tick"]
            ):
                p0, p1 = cur_ev["positions"][0], nxt_ev["positions"][0]
                if p0["string"] == p1["string"] and p0["fret"] != p1["fret"]:
                    df = abs(int(p1["fret"]) - int(p0["fret"]))
                    if 1 <= df <= 2 and min(int(p0["fret"]), int(p1["fret"])) <= 5:
                        p0["hammer_pull"] = True
                    elif df in (2, 3) and int(p0["fret"]) >= 2 and int(p1["fret"]) >= 2:
                        p0["slide"] = True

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


def _build_bar_specs(
    beats: np.ndarray,
    downbeats: np.ndarray,
    bar_beat_starts_meta: list[int],
    default_beats_per_bar: int,
    base_ticks_per_beat: int,
    min_required_ticks: int,
) -> tuple[list[dict], float]:
    """根据强拍序列构建每小节精确起止 tick 与拍号规格表（原生支持曲中 2/4 呼吸过渡小节与常规恒定拍号）。"""
    std_bar_ticks = default_beats_per_bar * base_ticks_per_beat

    starts: list[int] = []
    if bar_beat_starts_meta:
        starts = sorted(set(int(x) for x in bar_beat_starts_meta if int(x) >= 0))
    elif len(downbeats) > 0 and len(beats) > 0:
        for db in downbeats:
            k = int(np.argmin(np.abs(beats - float(db))))
            if not starts or k > starts[-1]:
                starts.append(k)

    if not starts:
        pickup_shift_beats = 0.0
        n_bars = max(1, int(np.ceil(max(std_bar_ticks, min_required_ticks) / std_bar_ticks)))
        specs = [
            {
                "bar_idx": i,
                "start_tick": i * std_bar_ticks,
                "end_tick": (i + 1) * std_bar_ticks,
                "dur_ticks": std_bar_ticks,
                "ts": [default_beats_per_bar, 4],
            }
            for i in range(n_bars)
        ]
        return specs, pickup_shift_beats

    first_bar_beat = starts[0] % default_beats_per_bar
    pickup_shift_beats = float((default_beats_per_bar - first_bar_beat) % default_beats_per_bar)
    shift_ticks = int(round(pickup_shift_beats * base_ticks_per_beat))

    shifted_bar_ticks: list[int] = []
    if shift_ticks > 0 and starts[0] > 0:
        # 补入首强拍前的完整对齐小节起点 0
        cur_pre = starts[0] * base_ticks_per_beat + shift_ticks - std_bar_ticks
        pre_list = []
        while cur_pre >= 0:
            pre_list.append(cur_pre)
            cur_pre -= std_bar_ticks
        pre_list.reverse()
        shifted_bar_ticks.extend(pre_list)

    for b_idx in starts:
        t_pos = b_idx * base_ticks_per_beat + shift_ticks
        if not shifted_bar_ticks or t_pos > shifted_bar_ticks[-1]:
            shifted_bar_ticks.append(t_pos)

    if not shifted_bar_ticks or shifted_bar_ticks[0] > 0:
        shifted_bar_ticks.insert(0, 0)

    # 规范每小节宽度：仅接受标准拍号（4/4=16 ticks, 3/4=12 ticks）或曲中真实的 2/4 过渡小节（8 ticks）
    specs: list[dict] = []
    cursor = 0
    for i in range(len(shifted_bar_ticks) - 1):
        raw_gap = shifted_bar_ticks[i + 1] - cursor
        if raw_gap <= 0:
            continue
        while raw_gap > std_bar_ticks:
            specs.append(
                {
                    "bar_idx": len(specs),
                    "start_tick": cursor,
                    "end_tick": cursor + std_bar_ticks,
                    "dur_ticks": std_bar_ticks,
                    "ts": [default_beats_per_bar, 4],
                }
            )
            cursor += std_bar_ticks
            raw_gap -= std_bar_ticks
        if default_beats_per_bar == 4 and raw_gap == 8:
            dur_t, ts_pair = 8, [2, 4]
        elif default_beats_per_bar == 3 and raw_gap == 12:
            dur_t, ts_pair = 12, [3, 4]
        else:
            dur_t, ts_pair = std_bar_ticks, [default_beats_per_bar, 4]
        specs.append(
            {
                "bar_idx": len(specs),
                "start_tick": cursor,
                "end_tick": cursor + dur_t,
                "dur_ticks": dur_t,
                "ts": ts_pair,
            }
        )
        cursor += dur_t

    target_end = max(std_bar_ticks, min_required_ticks)
    while cursor < target_end or not specs:
        specs.append(
            {
                "bar_idx": len(specs),
                "start_tick": cursor,
                "end_tick": cursor + std_bar_ticks,
                "dur_ticks": std_bar_ticks,
                "ts": [default_beats_per_bar, 4],
            }
        )
        cursor += std_bar_ticks

    return specs, pickup_shift_beats


def _bar_index_for_tick(bar_specs: list[dict], tick: int) -> int:
    for sp in bar_specs:
        if sp["start_tick"] <= tick < sp["end_tick"]:
            return sp["bar_idx"]
    return max(0, len(bar_specs) - 1)


def detect_song_sections(
    folded_notes: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    base_ticks_per_beat: int,
    pickup_shift_beats: float,
    beat_energy: list[float] | None = None,
    tab_source: str = "vocals",
    bar_specs: list[dict] | None = None,
) -> list[str]:
    """根据人声/器乐分布、伴奏能量与旋律音高包络划分段落，抑制歌手短换气引起的伪间奏抽搐切换。"""
    if num_bars <= 0:
        return []

    specs = bar_specs or [
        {"bar_idx": i, "start_tick": i * ticks_per_bar, "end_tick": (i + 1) * ticks_per_bar, "dur_ticks": ticks_per_bar}
        for i in range(num_bars)
    ]
    vocal_cnt = np.zeros(num_bars, dtype=int)
    inst_cnt = np.zeros(num_bars, dtype=int)
    vocal_pitches_per_bar: list[list[int]] = [[] for _ in range(num_bars)]

    has_vocals_in_source = "vocals" in str(tab_source)

    for n in folded_notes:
        sb = float(n["onset_beat"]) + pickup_shift_beats
        st = max(0, int(round(sb * base_ticks_per_beat)))
        b = _bar_index_for_tick(specs, st)
        role = n.get("note_role")
        if role == "inst" or (not has_vocals_in_source and role != "vocal"):
            inst_cnt[b] += 1
        else:
            vocal_cnt[b] += 1
            vocal_pitches_per_bar[b].append(int(n["pitch"]))

    vocal_bars = [b for b in range(num_bars) if vocal_cnt[b] > 0]
    if not vocal_bars:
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

    # 仅当曲中连续 >= 4 小节无人声演唱时才标为真正的器乐间奏 (INTERLUDE)，避免歌手 2 小节换气打断副歌扫弦
    b = first_v
    while b <= last_v:
        if vocal_cnt[b] == 0:
            g_end = b
            while g_end <= last_v and vocal_cnt[g_end] == 0:
                g_end += 1
            if g_end - b >= 4:
                for k in range(b, g_end):
                    sections[k] = "INTERLUDE"
            b = g_end
        else:
            b += 1

    if num_bars >= 12:
        bar_energy = np.zeros(num_bars, dtype=float)
        if beat_energy and len(beat_energy) > 0:
            be_arr = np.asarray(beat_energy, dtype=float)
            for b_i in range(num_bars):
                bt0 = max(0, int(round(specs[b_i]["start_tick"] / base_ticks_per_beat - pickup_shift_beats)))
                bt1 = max(bt0 + 1, int(round(specs[b_i]["end_tick"] / base_ticks_per_beat - pickup_shift_beats)))
                if bt0 < len(be_arr):
                    bar_energy[b_i] = float(np.mean(be_arr[bt0 : min(len(be_arr), bt1)]))
        else:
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

            verse_indices = [i for i in range(num_bars) if sections[i] == "VERSE"]
            thresh = max(0.54, float(np.percentile(intensity[verse_indices], 55)))
            min_chorus_bar = first_v + min(8, max(4, len(verse_indices) // 4))

            b_cursor = first_v
            while b_cursor <= last_v:
                if sections[b_cursor] != "VERSE":
                    b_cursor += 1
                    continue
                win = []
                while len(win) < 4 and (b_cursor + len(win)) <= last_v and sections[b_cursor + len(win)] == "VERSE":
                    win.append(b_cursor + len(win))
                if win and win[0] >= min_chorus_bar and float(np.mean(intensity[win])) >= thresh:
                    for w_b in win:
                        sections[w_b] = "CHORUS"
                b_cursor += max(1, len(win))

            # 平滑消除夹在两段副歌之间仅 1~2 小节的孤立跌落，保持副歌律动完整贯通
            for b_i in range(first_v + 1, last_v):
                if sections[b_i] == "VERSE" and sections[b_i - 1] == "CHORUS":
                    if (b_i + 1 <= last_v and sections[b_i + 1] == "CHORUS") or (
                        b_i + 2 <= last_v and sections[b_i + 1] == "VERSE" and sections[b_i + 2] == "CHORUS" and intensity[b_i] >= thresh * 0.82
                    ):
                        sections[b_i] = "CHORUS"

    return sections


def _strum_positions(shape: dict[int, int], bass_s: int, region: str, let_ring: bool = True) -> list[dict]:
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
        [{"string": s, "fret": shape[s], "let_ring": let_ring} for s in picked],
        key=lambda x: x["string"],
    )


def _slap_mute_positions() -> list[dict]:
    """右手拍弦切音符号（fret 保持 int 0 兼容数值检查，dead=True 导出为 x.2 x.3 x.4）。"""
    return [
        {"string": 2, "fret": 0, "dead": True, "let_ring": False},
        {"string": 3, "fret": 0, "dead": True, "let_ring": False},
        {"string": 4, "fret": 0, "dead": True, "let_ring": False},
    ]


def _bar_chord_segments(shaped_chords: list[dict], b_start: int, b_end: int) -> list[tuple[int, int, str]]:
    segs: list[tuple[int, int, str]] = []
    for ch in shaped_chords:
        ov_s = max(b_start, int(ch["start_tick"]))
        ov_e = min(b_end, int(ch["end_tick"]))
        if ov_e - ov_s >= 2 and get_chord_voicing(ch["name"]) is not None:
            if segs and segs[-1][2] == ch["name"] and ov_s <= segs[-1][1]:
                segs[-1] = (segs[-1][0], ov_e, ch["name"])
            else:
                segs.append((ov_s, ov_e, ch["name"]))
    if not segs:
        fallback = _chord_at_tick(shaped_chords, b_start)
        if fallback and get_chord_voicing(fallback) is not None:
            segs = [(b_start, b_end, fallback)]
    # 补齐小节内间隙以确保小节内和弦覆盖连续
    if segs:
        if segs[0][0] > b_start:
            segs[0] = (b_start, segs[0][1], segs[0][2])
        if segs[-1][1] < b_end:
            segs[-1] = (segs[-1][0], b_end, segs[-1][2])
    return segs


def _tempo_tier(bpm: float) -> str:
    if bpm >= 106.0:
        return "upbeat"
    if bpm >= 84.0:
        return "mid"
    if bpm >= 73.0:
        return "ballad"
    return "slow_ballad"


def _emit_guitar_fill_half_bar(
    st: int,
    ch_name: str,
    next_bar_chord: str | None,
    tempo_tier: str,
    allow_let_ring: bool = True,
) -> list[dict]:
    """在歌手两句唱词之间的后半小节（8 ticks）编入顺手自然的吉他挂留音击勾弦/加九音小过门（全在 0~4 品舒适把位）。"""
    voicing = get_chord_voicing(ch_name)
    if voicing is None:
        return []
    bass_s, shape = voicing
    base = ch_name.split("/", 1)[0]
    walk = BASS_WALK_TRANSITIONS.get((ch_name, next_bar_chord or "")) or BASS_WALK_TRANSITIONS.get((base, (next_bar_chord or "").split("/", 1)[0]))

    def atom(s: int, f: int, hp: bool = False) -> dict:
        d: dict = {"string": s, "fret": f, "let_ring": allow_let_ring}
        if hp:
            d["hammer_pull"] = True
        return d

    tail_walk = [atom(walk[0], walk[1])] if (walk is not None and walk[1] <= 4) else None

    # 针对高频开放和弦设计地道 8-tick 吉他手加花过门
    if base in ("D", "Dsus4", "Dsus2"):
        # D -> Dsus4 -> D -> Dsus2 (1弦 2品击3品回2品放0品)
        seq = [
            (0, 2, [atom(1, 2, hp=True), atom(4, 0)], "mf"),
            (2, 2, [atom(1, 3)], "mp"),
            (4, 2, [atom(1, 2)], "mp"),
            (6, 2, tail_walk or [atom(1, 0)], "mp" if tail_walk else "p"),
        ]
    elif base in ("C", "Cmaj7", "Cadd9"):
        # C -> Cadd9 -> C (2弦 1品击3品回1品)
        seq = [
            (0, 2, [atom(2, 1, hp=True), atom(5, 3)], "mf"),
            (2, 2, [atom(2, 3)], "mp"),
            (4, 2, [atom(2, 1)], "mp"),
            (6, 2, tail_walk or [atom(3, 0)], "mp" if tail_walk else "p"),
        ]
    elif base in ("Am", "Am7", "Asus2"):
        # Asus2 -> Am 击弦 + 内音回应
        seq = [
            (0, 2, [atom(2, 0, hp=True), atom(5, 0)], "mf"),
            (2, 2, [atom(2, 1)], "mp"),
            (4, 2, [atom(3, 2)], "p"),
            (6, 2, tail_walk or [atom(1, 0)], "mp"),
        ]
    elif base in ("G", "Gmaj7", "Gsus4"):
        # G -> Gsus4 -> G (2弦 0品击1品回0品)
        seq = [
            (0, 2, [atom(2, 0, hp=True), atom(6, 3)], "mf"),
            (2, 2, [atom(2, 1)], "mp"),
            (4, 2, [atom(2, 0)], "mp"),
            (6, 2, tail_walk or [atom(3, 0)], "mp" if tail_walk else "p"),
        ]
    elif base in ("Dm", "Dm7"):
        # Dsus2 -> Dm (1弦 0品击1品 + 2弦3品)
        seq = [
            (0, 2, [atom(1, 0, hp=True), atom(4, 0)], "mf"),
            (2, 2, [atom(1, 1)], "mp"),
            (4, 2, [atom(2, 3)], "mp"),
            (6, 2, tail_walk or [atom(3, 2)], "mp" if tail_walk else "p"),
        ]
    elif base in ("Em", "Em7"):
        # Em 低中音 4弦 0品击2品共鸣填充
        seq = [
            (0, 2, [atom(4, 0, hp=True), atom(6, 0)], "mf"),
            (2, 2, [atom(4, 2)], "mp"),
            (4, 2, [atom(2, 0)], "mp"),
            (6, 2, tail_walk or [atom(3, 0)], "mp" if tail_walk else "p"),
        ]
    elif base in ("A", "Asus4", "Asus2"):
        seq = [
            (0, 2, [atom(2, 2, hp=True), atom(5, 0)], "mf"),
            (2, 2, [atom(2, 3)], "mp"),
            (4, 2, [atom(2, 2)], "mp"),
            (6, 2, tail_walk or [atom(3, 2)], "mp" if tail_walk else "p"),
        ]
    elif base in ("E", "Esus4", "E7"):
        seq = [
            (0, 2, [atom(3, 1, hp=True), atom(6, 0)], "mf"),
            (2, 2, [atom(3, 2)], "mp"),
            (4, 2, [atom(3, 1)], "mp"),
            (6, 2, tail_walk or [atom(2, 0)], "mp" if tail_walk else "p"),
        ]
    elif base in ("F", "Fmaj7"):
        seq = [
            (0, 2, [atom(2, 1, hp=True), atom(bass_s, shape[bass_s])], "mf"),
            (2, 2, [atom(2, 3)], "mp"),
            (4, 2, [atom(2, 1)], "mp"),
            (6, 2, tail_walk or [atom(3, 2)], "mp" if tail_walk else "p"),
        ]
    else:
        return []

    # 慢板曲速下把第 3 拍加花细化出 16 分灵动呼吸感
    if tempo_tier == "slow_ballad" and len(seq) == 4:
        seq = [
            (0, 1, seq[0][2], "mf"),
            (1, 1, seq[1][2], "mp"),
            (2, 2, seq[2][2], "mp"),
            (4, 2, [atom(3, shape.get(3, 0))], "p"),
            (6, 2, seq[3][2], seq[3][3]),
        ]

    return [
        {
            "start_tick": st + rel_t,
            "dur_ticks": d_t,
            "positions": sorted(pos, key=lambda x: x["string"]),
            "dynamics": dyn,
            "brush_type": "bd" if len(pos) >= 2 else None,
            "brush_ticks": 56 if len(pos) >= 2 else 0,
        }
        for rel_t, d_t, pos, dyn in seq
    ]


def _plan_bar_accompaniment_directives(
    num_bars: int,
    bar_specs: list[dict],
    sections: list[str],
    base_ticks_per_beat: int,
    pickup_shift_beats: float,
    bpm: float,
    groove_style: str,
    groove_info: dict | None,
    triplet_feel: bool,
    folded_notes: list[dict] | None,
) -> list[dict]:
    """联合原曲多轨逐拍包络与人声换气分布，按 2~4 小节乐句聚类稳定右手律动型，并标记停顿留白与换气加花小节。"""
    tier = _tempo_tier(bpm)
    profiles = (groove_info or {}).get("beat_profiles") or {}
    b_rms = profiles.get("beat_rms") or []
    b_sus = profiles.get("beat_sustain") or []
    b_drm = profiles.get("beat_drum") or []
    b_snr = profiles.get("beat_snare") or []
    sub_b = profiles.get("sub16_bass") or []
    sub_m = profiles.get("sub16_mid") or []
    sub_h = profiles.get("sub16_high") or []
    has_profiles = len(b_rms) >= 4

    # 统计每小节前半/后半是否有唱词发声，识别句尾换气留白窗口
    vocal_first_half = [False] * num_bars
    vocal_second_half = [False] * num_bars
    for n in folded_notes or []:
        if n.get("note_role") != "vocal":
            continue
        on_t = max(0, int(round((float(n["onset_beat"]) + pickup_shift_beats) * base_ticks_per_beat)))
        off_t = max(on_t + 1, int(round((float(n["onset_beat"]) + float(n["dur_beats"]) + pickup_shift_beats) * base_ticks_per_beat)))
        for b_i, sp in enumerate(bar_specs):
            bs, be = sp["start_tick"], sp["end_tick"]
            bm = bs + (be - bs) // 2
            if min(off_t, bm) - max(on_t, bs) >= 2:
                vocal_first_half[b_i] = True
            if min(off_t, be) - max(on_t, bm) >= 2:
                vocal_second_half[b_i] = True

    raw_bar_stats: list[dict] = []
    for b_i, sp in enumerate(bar_specs):
        bt0 = max(0, int(round(sp["start_tick"] / base_ticks_per_beat - pickup_shift_beats)))
        bt1 = max(bt0 + 1, int(round(sp["end_tick"] / base_ticks_per_beat - pickup_shift_beats)))
        if has_profiles and bt0 < len(b_rms):
            sl_end = min(len(b_rms), bt1)
            rms_slice = b_rms[bt0:sl_end]
            sus_slice = b_sus[bt0:sl_end] if bt0 < len(b_sus) else [0.5]
            drm_slice = b_drm[bt0:sl_end] if bt0 < len(b_drm) else [0.0]
            snr_slice = b_snr[bt0:sl_end] if bt0 < len(b_snr) else [0.0]

            mean_rms = float(np.mean(rms_slice))
            mean_sus = float(np.mean(sus_slice))
            mean_drm = float(np.mean(drm_slice))
            # 4/4 拍第 2、4 拍军鼓/切音强度
            backbeats = [snr_slice[k] for k in range(len(snr_slice)) if k % 2 == 1]
            backbeat_snr = float(np.mean(backbeats)) if backbeats else 0.0

            dens_counts = []
            offbeat_hits = 0
            onbeat_hits = 0
            high_peak_pos = []
            for k_b in range(bt0, min(len(sub_m), sl_end)):
                tot4 = [
                    0.75 * sub_b[k_b][s] + sub_m[k_b][s] + 0.85 * sub_h[k_b][s]
                    for s in range(4)
                ]
                pk = max(tot4) + 1e-6
                active_slots = sum(1 for v in tot4 if v >= max(0.24, 0.36 * pk))
                dens_counts.append(active_slots)
                if tot4[0] >= 0.25:
                    onbeat_hits += 1
                if max(tot4[1], tot4[2], tot4[3]) >= 0.28:
                    offbeat_hits += 1
                high_peak_pos.append(int(np.argmax(sub_h[k_b])))

            sub16_dens = float(np.mean(dens_counts)) if dens_counts else 1.6
            sync_ratio = offbeat_hits / float(max(1, onbeat_hits + offbeat_hits))

            half_n = len(rms_slice) // 2
            first_h_rms = float(np.mean(rms_slice[:half_n])) if half_n >= 1 else mean_rms
            second_h_rms = float(np.mean(rms_slice[half_n:])) if half_n >= 1 else mean_rms
            second_half_stop = bool(
                len(rms_slice) >= 4
                and first_h_rms >= 0.24
                and second_h_rms < 0.075
                and second_h_rms < first_h_rms * 0.26
            )
            full_quiet = bool(mean_rms < 0.045)
            contour_bright_early = bool(high_peak_pos and np.mean(high_peak_pos) <= 1.2)
        else:
            mean_rms, mean_sus, mean_drm, backbeat_snr = 0.45, 0.42, 0.18, 0.0
            sub16_dens = 2.3 if tier == "slow_ballad" else 1.7
            sync_ratio = 0.35
            second_half_stop = False
            full_quiet = False
            contour_bright_early = False

        raw_bar_stats.append(
            {
                "rms": mean_rms,
                "sustain": mean_sus,
                "drum": mean_drm,
                "snare": backbeat_snr,
                "density": sub16_dens,
                "sync": sync_ratio,
                "second_half_stop": second_half_stop,
                "full_quiet": full_quiet,
                "bright_early": contour_bright_early,
            }
        )

    # 按段落内部每 4 小节为一个乐句聚类统一顺手的右手律动型
    directives: list[dict] = [{"phrase_groove": groove_style, "fill_half": False, "half_stop": False, "quiet_pad": False, "soft_chorus": False} for _ in range(num_bars)]
    idx = 0
    while idx < num_bars:
        sec = sections[idx] if idx < len(sections) else "VERSE"
        sec_end = idx + 1
        while sec_end < num_bars and (sections[sec_end] if sec_end < len(sections) else "VERSE") == sec:
            sec_end += 1

        # 在该段落内按 4 小节分句
        for p0 in range(idx, sec_end, 4):
            p1 = min(sec_end, p0 + 4)
            chunk = raw_bar_stats[p0:p1]
            p_rms = float(np.mean([c["rms"] for c in chunk]))
            p_sus = float(np.mean([c["sustain"] for c in chunk]))
            p_drm = float(np.mean([c["drum"] for c in chunk]))
            p_snr = float(np.mean([c["snare"] for c in chunk]))
            p_den = float(np.mean([c["density"] for c in chunk]))
            p_syn = float(np.mean([c["sync"] for c in chunk]))
            p_bright = sum(1 for c in chunk if c["bright_early"]) > (len(chunk) // 2)

            if groove_style in ("percussive_chill", "palm_mute_drive"):
                ph_groove = groove_style
            elif triplet_feel:
                ph_groove = "triplet_lilt"
            elif has_profiles and p_sus >= 0.56 and p_den <= 1.48 and p_drm < 0.22 and p_rms < 0.46:
                # 稀疏钢琴/弦乐柱式长音留白乐句 -> 温暖柱式抓弦+呼吸留白
                ph_groove = "sparse_block_breathe"
            elif has_profiles and p_snr >= 0.44 and p_drm >= 0.26 and tier in ("mid", "ballad", "upbeat"):
                ph_groove = "percussive_chill"
            elif has_profiles and p_syn >= 0.52 and 1.15 <= p_den <= 2.15 and p_sus >= 0.46:
                ph_groove = "syncopated_pinch"
            elif tier == "slow_ballad" or groove_style == "sixteenth_flow" or (has_profiles and p_den >= 2.35 and tier != "upbeat"):
                ph_groove = "sixteenth_flow"
            elif has_profiles and p_bright:
                ph_groove = "pinch_contour"
            else:
                ph_groove = groove_style

            soft_ch = bool(sec == "CHORUS" and has_profiles and p_drm < 0.16 and p_rms < 0.36 and p0 == idx)

            for b_k in range(p0, p1):
                st_b = raw_bar_stats[b_k]
                directives[b_k]["phrase_groove"] = ph_groove
                directives[b_k]["half_stop"] = st_b["second_half_stop"]
                directives[b_k]["quiet_pad"] = st_b["full_quiet"]
                directives[b_k]["soft_chorus"] = soft_ch

        idx = sec_end

    # 在主歌/尾奏的唱词句尾换气留白窗口标记顺手小加花（先确立段落律动再加花，且控制最小间距 >= 2 小节）
    last_fill_bar = -99
    for b_i in range(1, num_bars):
        sec = sections[b_i] if b_i < len(sections) else "VERSE"
        if sec not in ("VERSE", "OUTRO"):
            continue
        if (sections[b_i - 1] if (b_i - 1) < len(sections) else "VERSE") != sec:
            continue
        if directives[b_i]["half_stop"] or directives[b_i]["quiet_pad"]:
            continue
        if bar_specs[b_i]["dur_ticks"] != 16:
            continue
        prev_sang = vocal_first_half[b_i - 1] or vocal_second_half[b_i - 1]
        gap_here = (not vocal_second_half[b_i]) and (vocal_first_half[b_i] or prev_sang)
        if gap_here and (b_i - last_fill_bar) >= 2:
            directives[b_i]["fill_half"] = True
            last_fill_bar = b_i

    return directives


def _render_intro_riff_bar(
    b_start: int,
    b_end: int,
    segs: list[tuple[int, int, str]],
    bar_hook_evs: list[dict],
    max_span: int = 4,
) -> list[dict]:
    """编排完整保留原曲旋律记忆点的前奏/间奏双声部指弹小节（旋律 + 和弦根音支点 + 长音间隙内音衔接）。"""
    ordered = sorted(bar_hook_evs, key=lambda e: int(e["start_tick"]))
    seg_starts = {s0 for s0, _, _ in segs}
    bar_dur = b_end - b_start
    half_tick = b_start + bar_dur // 2

    riff_evs: list[dict] = []
    for idx, ev in enumerate(ordered):
        st = max(b_start, int(ev["start_tick"]))
        nxt_st = int(ordered[idx + 1]["start_tick"]) if (idx + 1 < len(ordered)) else b_end
        dur = max(1, min(int(ev["dur_ticks"]), nxt_st - st, b_end - st))
        pos = [dict(p) for p in ev["positions"]]
        ch_here = _chord_at_tick(
            [{"start_tick": s0, "end_tick": s1, "name": cn} for s0, s1, cn in segs],
            st,
        )
        voicing = get_chord_voicing(ch_here or "")
        is_anchor = (st == b_start) or (st == half_tick and bar_dur >= 16) or (st in seg_starts)

        # 在小节首拍或换和弦点为单音前奏 Riff 叠上当前和弦低音根音，形成饱满原声吉他引子
        if is_anchor and voicing is not None and len(pos) == 1:
            bass_s, shape = voicing
            ms, mf = int(pos[0]["string"]), int(pos[0]["fret"])
            bf = shape[bass_s]
            if bass_s > ms and _within_span([mf, bf], max_span):
                pos = sorted(
                    [
                        {"string": ms, "fret": mf, "let_ring": len(segs) == 1},
                        {"string": bass_s, "fret": bf, "let_ring": len(segs) == 1},
                    ],
                    key=lambda x: x["string"],
                )
            else:
                pos[0]["let_ring"] = len(segs) == 1
        else:
            for p in pos:
                p["let_ring"] = len(segs) == 1

        riff_evs.append(
            {
                "start_tick": st,
                "dur_ticks": dur,
                "positions": pos,
                "dynamics": "mf" if is_anchor else "mp",
                "brush_type": "bd" if len(pos) >= 2 else None,
                "brush_ticks": 68 if len(pos) >= 2 else 0,
            }
        )

        # 若前奏长音留白 >= 6 ticks，在旋律音下方轻补分解和弦内音维持前奏律动不断层
        gap_after = min(nxt_st, b_end) - (st + dur)
        if gap_after >= 4 and voicing is not None:
            mel_pitch = min(STANDARD_STRING_MIDI[int(p["string"])] + int(p["fret"]) for p in pos)
            pseudo_chords = [{"start_tick": s0, "end_tick": s1, "name": cn} for s0, s1, cn in segs]
            riff_evs.extend(
                _generate_arpeggio_fill(
                    st + dur,
                    min(nxt_st, b_end),
                    pseudo_chords,
                    step_ticks=2,
                    ceiling_pitch=mel_pitch,
                    allow_let_ring=(len(segs) == 1),
                )
            )

    return sorted(riff_evs, key=lambda e: e["start_tick"])


def _emit_fingerpick_segment(
    st: int,
    dur: int,
    ch_name: str,
    next_bar_chord: str | None,
    style: str = "standard",
    is_bar_end: bool = False,
    tempo_tier: str = "ballad",
    melody_hint_pos: dict | None = None,
    groove_style: str = "default",
    allow_let_ring: bool = True,
) -> list[dict]:
    """根据曲速档位与原曲伴奏律动特征（切音/闷音/16分分解/柱式留白）生成协调自然的吉他伴奏。"""
    voicing = get_chord_voicing(ch_name)
    if voicing is None:
        return []
    bass_s, shape = voicing

    def note_on(s: int, palm_mute: bool = False) -> dict:
        actual_s = s if s in shape else bass_s
        d: dict = {"string": actual_s, "fret": shape[actual_s], "let_ring": allow_let_ring and not palm_mute}
        if palm_mute:
            d["palm_mute"] = True
        return d

    pinch_12 = sorted([note_on(1), note_on(2)], key=lambda x: x["string"])
    if len({p["string"] for p in pinch_12}) < 2:
        pinch_12 = [note_on(1)]

    pinch_123 = sorted(
        {p["string"]: p for p in [note_on(1), note_on(2), note_on(3)]}.values(),
        key=lambda x: x["string"],
    )

    lead_pinch: list[dict] | None = None
    if melody_hint_pos is not None:
        ms, mf = int(melody_hint_pos["string"]), int(melody_hint_pos["fret"])
        bf = shape[bass_s]
        if ms < bass_s and mf <= 4 and _within_span([bf, mf], 4):
            lead_pinch = sorted(
                [
                    {"string": ms, "fret": mf, "let_ring": allow_let_ring},
                    {"string": bass_s, "fret": bf, "let_ring": allow_let_ring},
                ],
                key=lambda x: x["string"],
            )

    events: list[dict] = []

    # 1) 4/4 拍整小节单和弦 (16 ticks)
    if dur == 16:
        walk = BASS_WALK_TRANSITIONS.get((ch_name, next_bar_chord or "")) if is_bar_end else None
        first_bass = lead_pinch if lead_pinch is not None else [note_on(bass_s)]

        if style == "cue_breath":
            if tempo_tier == "upbeat":
                seq = [
                    (0, 4, [note_on(bass_s)], "mf", 0),
                    (4, 4, pinch_12, "mp", 0),
                    (8, 8, _strum_positions(shape, bass_s, "full", allow_let_ring), "mf", 220),
                ]
            else:
                seq = [
                    (0, 4, [note_on(bass_s)], "mf", 0),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 8, _strum_positions(shape, bass_s, "full", allow_let_ring), "mf", 220),
                ]
        elif style == "build_up":
            if tempo_tier in ("upbeat", "mid"):
                seq = [
                    (0, 4, [note_on(bass_s)], "mp", 0),
                    (4, 4, pinch_12, "mp", 0),
                    (8, 4, _strum_positions(shape, bass_s, "bass", allow_let_ring), "mf", 72),
                    (12, 4, _strum_positions(shape, bass_s, "full", allow_let_ring), "f", 84),
                ]
            else:
                seq = [
                    (0, 2, [note_on(bass_s)], "mp", 0),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 2, [note_on(2)], "mp", 0),
                    (6, 2, [note_on(3)], "mp", 0),
                    (8, 4, _strum_positions(shape, bass_s, "bass", allow_let_ring), "mf", 72),
                    (12, 2, _strum_positions(shape, bass_s, "full", allow_let_ring), "f", 84),
                    (14, 2, _strum_positions(shape, bass_s, "treble", allow_let_ring), "mf", -56),
                ]
        elif groove_style == "percussive_chill":
            # 原曲带鲜明木吉他右手拍弦切音(Slap x)：根 - 3 - 拍弦切音(x) - 抓弦 - 3 - 拍弦切音(x) - 抓弦
            slap = _slap_mute_positions()
            seq = [
                (0, 3, first_bass, "mf", 0),
                (3, 1, [note_on(3)], "p", 0),
                (4, 2, slap, "mp", 0),
                (6, 2, pinch_12, "mp", 0),
                (8, 2, [note_on(bass_s)], "mp", 0),
                (10, 2, [note_on(3)], "p", 0),
                (12, 2, slap, "mp", 0),
                (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else pinch_12, "mp", 0),
            ]
        elif groove_style == "palm_mute_drive":
            # 原曲为闷音八分律动推进：低音弦 {pm} 稳健脉冲点缀第 2/4 拍双音
            seq = [
                (0, 2, [note_on(bass_s, palm_mute=True)], "mf", 0),
                (2, 2, [note_on(bass_s, palm_mute=True)], "p", 0),
                (4, 2, pinch_12, "mf", 0),
                (6, 2, [note_on(3, palm_mute=True)], "p", 0),
                (8, 2, [note_on(bass_s, palm_mute=True)], "mp", 0),
                (10, 2, [note_on(bass_s, palm_mute=True)], "p", 0),
                (12, 2, pinch_12, "mf", 0),
                (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": False, "palm_mute": True}] if walk else [note_on(3, palm_mute=True)], "p", 0),
            ]
        elif groove_style in ("sparse_block_breathe", "sustained_ballad"):
            # 稀疏钢琴/弦乐柱式长音留白段落：温暖柱式抓弦/琶音 + 呼吸留白，拒绝机械铺满 8 分音符
            warm_block = sorted(
                {p["string"]: p for p in [note_on(bass_s), note_on(3), note_on(2)]}.values(),
                key=lambda x: x["string"],
            )
            tail_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)]
            if style == "breathe":
                seq = [
                    (0, 8, warm_block, "mp", 180),
                    (8, 6, pinch_12, "p", 0),
                    (14, 2, tail_pos, "mp" if walk else "p", 0),
                ]
            else:
                seq = [
                    (0, 6, warm_block, "mf", 170),
                    (6, 2, [note_on(3)], "p", 0),
                    (8, 6, pinch_12, "mp", 0),
                    (14, 2, tail_pos, "mp" if walk else "p", 0),
                ]
        elif groove_style == "syncopated_pinch":
            # 现代流行/R&B 钢琴吉他切分抓弦：1拍附点4分(6) -> 2拍半切分抓弦(4) -> 3拍半内音(2) -> 4拍(4)
            warm_head = sorted(
                {p["string"]: p for p in [note_on(bass_s), note_on(2)]}.values(),
                key=lambda x: x["string"],
            )
            tail_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(2)]
            seq = [
                (0, 6, lead_pinch or warm_head, "mf", 64),
                (6, 4, pinch_123, "mp", 0),
                (10, 2, [note_on(3)], "p", 0),
                (12, 4, tail_pos, "mp" if walk else "p", 0),
            ]
        elif groove_style == "triplet_lilt":
            # 6/8 慢摇 / 三连音律动投射 (3+3+2 复合节拍摇摆感)
            tail_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)]
            seq = [
                (0, 3, first_bass, "mf", 0),
                (3, 3, [note_on(3)], "p", 0),
                (6, 2, [note_on(2)], "mp", 0),
                (8, 3, [note_on(1)], "mp", 0),
                (11, 3, [note_on(2)], "p", 0),
                (14, 2, tail_pos, "mp" if walk else "p", 0),
            ]
        elif groove_style == "sixteenth_flow" or tempo_tier == "slow_ballad":
            # 慢板(56~73 BPM)与密集分解段落：采用 16 分细腻原声律动，彻底告别慢歌 0.5 秒一拍的拖沓断层感
            s_mid = 4 if (4 in shape and bass_s > 4) else 3
            tail_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(2)]
            if style == "breathe":
                seq = [
                    (0, 3, first_bass, "mf", 0),
                    (3, 1, [note_on(3)], "p", 0),
                    (4, 2, pinch_12, "mp", 0),
                    (6, 1, [note_on(3)], "p", 0),
                    (7, 1, [note_on(2)], "p", 0),
                    (8, 3, [note_on(s_mid)], "mp", 0),
                    (11, 1, [note_on(3)], "p", 0),
                    (12, 2, [note_on(2)], "mp", 0),
                    (14, 2, tail_pos, "mp" if walk else "p", 0),
                ]
            else:
                seq = [
                    (0, 2, first_bass, "mf", 0),
                    (2, 1, [note_on(s_mid)], "p", 0),
                    (3, 1, [note_on(3)], "p", 0),
                    (4, 2, [note_on(2)], "mp", 0),
                    (6, 1, [note_on(3)], "p", 0),
                    (7, 1, [note_on(2)], "p", 0),
                    (8, 2, [note_on(1)], "mp", 0),
                    (10, 1, [note_on(3)], "p", 0),
                    (11, 1, [note_on(2)], "p", 0),
                    (12, 2, [note_on(3)], "mp", 0),
                    (14, 2, tail_pos, "mp" if walk else "p", 0),
                ]
        elif groove_style == "pinch_contour":
            # 原曲高音旋律音前置轮廓：交替低音与双音抓弦回应
            alt_b = 4 if (4 in shape and bass_s > 4) else 3
            tail_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)]
            seq = [
                (0, 2, first_bass, "mf", 0),
                (2, 2, [note_on(3)], "p", 0),
                (4, 2, pinch_12, "mp", 0),
                (6, 2, [note_on(3)], "p", 0),
                (8, 2, [note_on(alt_b)], "mp", 0),
                (10, 2, [note_on(2)], "p", 0),
                (12, 2, [note_on(1)], "mp", 0),
                (14, 2, tail_pos, "mp" if walk else "p", 0),
            ]
        elif tempo_tier == "upbeat":
            alt_bass_s = 4 if (bass_s in (5, 6) and 4 in shape) else bass_s
            last_beat_pos = (
                [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}]
                if walk is not None
                else pinch_123
            )
            if style == "breathe":
                seq = [
                    (0, 6, first_bass, "mf", 0),
                    (6, 2, [note_on(3)], "p", 0),
                    (8, 4, pinch_12, "mp", 0),
                    (12, 4, last_beat_pos, "mp" if walk else "p", 0),
                ]
            else:
                seq = [
                    (0, 4, first_bass, "mf", 0),
                    (4, 4, pinch_123, "mp", 0),
                    (8, 4, [note_on(alt_bass_s)], "mp", 0),
                    (12, 4, last_beat_pos, "mp", 0),
                ]
        elif tempo_tier == "mid":
            end_pos = [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(2)]
            if style == "breathe":
                seq = [
                    (0, 4, first_bass, "mf", 0),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 4, pinch_12, "mp", 0),
                    (12, 2, [note_on(3)], "p", 0),
                    (14, 2, end_pos, "mp" if walk else "p", 0),
                ]
            else:
                head_pos = (
                    lead_pinch
                    if lead_pinch is not None
                    else (
                        sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"])
                        if (style == "phrase_head" and bass_s > 2)
                        else [note_on(bass_s)]
                    )
                )
                seq = [
                    (0, 4, head_pos, "mf", 0),
                    (4, 2, [note_on(3)], "p", 0),
                    (6, 2, [note_on(2)], "mp", 0),
                    (8, 2, [note_on(1)], "mp", 0),
                    (10, 2, [note_on(3)], "p", 0),
                    (12, 2, [note_on(2)], "mp", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)], "mp" if walk else "p", 0),
                ]
        else:
            if style == "breathe":
                seq = [
                    (0, 2, first_bass, "mf", 0),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 4, pinch_12, "mp", 0),
                    (8, 2, [note_on(3)], "p", 0),
                    (10, 2, [note_on(2)], "mp", 0),
                    (12, 2, [note_on(3)], "p", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(2)], "mp" if walk else "p", 0),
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
                    (0, 2, first_pos, "mf", 0),
                    (2, 2, [note_on(3)], "p", 0),
                    (4, 2, [note_on(2)], "mp", 0),
                    (6, 2, [note_on(3)], "p", 0),
                    (8, 2, [note_on(1)], "mp", 0),
                    (10, 2, [note_on(3)], "p", 0),
                    (12, 2, [note_on(2)], "mp", 0),
                    (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)], "mp" if walk else "p", 0),
                ]

        for rel_t, d_t, pos, dyn, br in seq:
            b_type = "ad" if br >= 160 else ("bu" if br < 0 else ("bd" if br > 0 else None))
            events.append(
                {
                    "start_tick": st + rel_t,
                    "dur_ticks": d_t,
                    "positions": pos,
                    "dynamics": dyn,
                    "brush_ticks": abs(br),
                    "brush_type": b_type,
                }
            )
        return events

    # 2) 3/4 拍整小节单和弦 (12 ticks)
    if dur == 12:
        if tempo_tier == "upbeat":
            seq_34 = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 4, pinch_123, "mp", 0),
                (8, 4, pinch_123, "p", 0),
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
            events.append(
                {
                    "start_tick": st + rel_t,
                    "dur_ticks": d_t,
                    "positions": pos,
                    "dynamics": dyn,
                    "brush_ticks": br,
                    "brush_type": "bd" if br > 0 else None,
                }
            )
        return events

    # 3) 半小节和弦或 2/4 呼吸扩展小节 (8 ticks)
    if dur == 8:
        if groove_style == "percussive_chill":
            slap = _slap_mute_positions()
            half_seq = [
                (0, 3, [note_on(bass_s)], "mf", 0),
                (3, 1, [note_on(3)], "p", 0),
                (4, 2, slap, "mp", 0),
                (6, 2, pinch_12, "mp", 0),
            ]
        elif groove_style in ("sparse_block_breathe", "sustained_ballad"):
            warm_block = sorted(
                {p["string"]: p for p in [note_on(bass_s), note_on(3), note_on(2)]}.values(),
                key=lambda x: x["string"],
            )
            half_seq = [
                (0, 6, warm_block, "mp", 165),
                (6, 2, [note_on(3)], "p", 0),
            ]
        elif groove_style == "syncopated_pinch":
            half_seq = [
                (0, 3, [note_on(bass_s)], "mf", 0),
                (3, 3, pinch_12, "mp", 0),
                (6, 2, [note_on(3)], "p", 0),
            ]
        elif tempo_tier == "slow_ballad" or groove_style == "sixteenth_flow":
            s_mid = 4 if (4 in shape and bass_s > 4) else 3
            half_seq = [
                (0, 2, [note_on(bass_s)], "mf", 0),
                (2, 1, [note_on(s_mid)], "p", 0),
                (3, 1, [note_on(3)], "p", 0),
                (4, 2, pinch_12 if style == "breathe" else [note_on(1)], "mp", 0),
                (6, 1, [note_on(3)], "p", 0),
                (7, 1, [note_on(2)], "p", 0),
            ]
        elif tempo_tier == "upbeat":
            half_seq = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 4, pinch_123, "mp", 0),
            ]
        elif tempo_tier == "mid":
            half_seq = [
                (0, 4, [note_on(bass_s)], "mf", 0),
                (4, 2, [note_on(3)], "p", 0),
                (6, 2, pinch_12, "mp", 0),
            ]
        else:
            half_seq = [
                (0, 2, [note_on(bass_s)], "mf", 0),
                (2, 2, [note_on(3)], "p", 0),
                (4, 2, pinch_12 if style == "breathe" else [note_on(1)], "mp", 0),
                (6, 2, [note_on(3)] if style == "breathe" else [note_on(2)], "p", 0),
            ]
        for rel_t, d_t, pos, dyn, br in half_seq:
            b_type = "ad" if br >= 160 else ("bd" if br > 0 else None)
            events.append(
                {
                    "start_tick": st + rel_t,
                    "dur_ticks": d_t,
                    "positions": pos,
                    "dynamics": dyn,
                    "brush_ticks": br,
                    "brush_type": b_type,
                }
            )
        return events

    # 4) 短过门和弦 (如 4 ticks 一拍顺阶低音连接 C -> G/B -> Am)
    if dur == 4 and tempo_tier in ("mid", "upbeat"):
        pos = sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"]) if bass_s > 2 else [note_on(bass_s)]
        return [
            {
                "start_tick": st,
                "dur_ticks": 4,
                "positions": pos,
                "dynamics": "mf",
                "brush_ticks": 0,
                "brush_type": None,
            }
        ]

    t_cur = 0
    step_strings = [bass_s, 3, 2, 1, 3, 2]
    idx = 0
    while t_cur + 2 <= dur:
        if idx == 0 and dur >= 4 and bass_s > 2:
            pos = sorted([note_on(bass_s), note_on(2)], key=lambda x: x["string"])
            dyn = "mf"
        else:
            pos = [note_on(step_strings[idx % len(step_strings)])]
            dyn = "mf" if idx == 0 else "p"
        events.append({"start_tick": st + t_cur, "dur_ticks": 2, "positions": pos, "dynamics": dyn, "brush_ticks": 0})
        t_cur += 2
        idx += 1
    if t_cur < dur:
        events.append({"start_tick": st + t_cur, "dur_ticks": dur - t_cur, "positions": [note_on(bass_s)], "dynamics": "mp", "brush_ticks": 0})
    return events


def _emit_strum_segment(
    st: int,
    dur: int,
    ch_name: str,
    tempo_tier: str = "ballad",
    groove_style: str = "default",
    allow_let_ring: bool = True,
    soft_chorus: bool = False,
) -> list[dict]:
    """根据曲速档位与原曲能量/切音特征生成物理扫弦时值（含慢板 16 分律动扫弦与轻柔副歌半扫渐进）。"""
    voicing = get_chord_voicing(ch_name)
    if voicing is None:
        return []
    bass_s, shape = voicing
    bass_pos = _strum_positions(shape, bass_s, "bass", allow_let_ring)
    full_pos = _strum_positions(shape, bass_s, "full", allow_let_ring)
    treb_pos = _strum_positions(shape, bass_s, "treble", allow_let_ring)

    if dur == 16:
        if soft_chorus:
            # 轻柔抒情副歌前半段（无鼓组渐入）：温暖慢琶音 + 轻扫回应，保留呼吸层次
            pattern = [
                (0, 6, full_pos, "mf", "ad", 170),
                (6, 2, treb_pos, "p", "bu", 54),
                (8, 4, bass_pos, "mp", "bd", 72),
                (12, 2, full_pos, "mf", "bd", 82),
                (14, 2, treb_pos, "p", "bu", 52),
            ]
        elif groove_style == "percussive_chill":
            # 切音民谣扫弦：↓  ✕↑  (空)↑✕↑
            slap = _slap_mute_positions()
            pattern = [
                (0, 4, bass_pos, "f", "bd", 72),
                (4, 2, slap, "mf", None, 0),
                (6, 4, treb_pos, "mp", "bu", 54),
                (10, 2, treb_pos, "mf", "bu", 54),
                (12, 2, slap, "mf", None, 0),
                (14, 2, treb_pos, "p", "bu", 50),
            ]
        elif tempo_tier == "slow_ballad":
            # 56~73 BPM 抒情慢板经典 16-beat 民谣推进扫弦：↓ ↓↑(延)↑↓↑ | ↓ ↓↑(延)↑↓↑，彻底消除 1 秒空洞断层
            pattern = [
                (0, 2, bass_pos, "f", "bd", 74),
                (2, 1, full_pos, "mf", "bd", 84),
                (3, 2, treb_pos, "mp", "bu", 54),
                (5, 1, treb_pos, "mf", "bu", 54),
                (6, 1, full_pos, "mf", "bd", 82),
                (7, 1, treb_pos, "p", "bu", 50),
                (8, 2, bass_pos, "mf", "bd", 72),
                (10, 1, full_pos, "mf", "bd", 84),
                (11, 2, treb_pos, "mp", "bu", 54),
                (13, 1, treb_pos, "mf", "bu", 54),
                (14, 1, full_pos, "mf", "bd", 82),
                (15, 1, treb_pos, "p", "bu", 50),
            ]
        elif tempo_tier == "upbeat":
            pattern = [
                (0, 4, bass_pos, "f", "bd", 72),
                (4, 4, full_pos, "mf", "bd", 82),
                (8, 4, bass_pos, "mf", "bd", 72),
                (12, 2, full_pos, "mf", "bd", 82),
                (14, 2, treb_pos, "p", "bu", 54),
            ]
        elif tempo_tier == "mid":
            pattern = [
                (0, 4, bass_pos, "f", "bd", 72),
                (4, 2, full_pos, "mf", "bd", 84),
                (6, 2, treb_pos, "mp", "bu", 56),
                (8, 4, bass_pos, "mf", "bd", 72),
                (12, 2, full_pos, "mf", "bd", 84),
                (14, 2, treb_pos, "p", "bu", 54),
            ]
        else:
            pattern = [
                (0, 4, bass_pos, "f", "bd", 74),
                (4, 2, full_pos, "mf", "bd", 88),
                (6, 4, treb_pos, "mp", "bu", 58),
                (10, 2, treb_pos, "mf", "bu", 58),
                (12, 2, full_pos, "mf", "bd", 84),
                (14, 2, treb_pos, "p", "bu", 52),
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
        if soft_chorus:
            pattern_half = [
                (0, 6, full_pos, "mf", "ad", 165),
                (6, 2, treb_pos, "p", "bu", 52),
            ]
        elif tempo_tier == "slow_ballad":
            pattern_half = [
                (0, 2, bass_pos, "f", "bd", 74),
                (2, 1, full_pos, "mf", "bd", 84),
                (3, 2, treb_pos, "mp", "bu", 54),
                (5, 1, treb_pos, "mf", "bu", 54),
                (6, 1, full_pos, "mf", "bd", 82),
                (7, 1, treb_pos, "p", "bu", 50),
            ]
        elif tempo_tier == "upbeat":
            pattern_half = [
                (0, 4, bass_pos, "f", "bd", 72),
                (4, 4, full_pos, "mf", "bd", 82),
            ]
        else:
            pattern_half = [
                (0, 4, bass_pos, "f", "bd", 72),
                (4, 2, full_pos, "mf", "bd", 84),
                (6, 2, treb_pos, "mp", "bu", 54),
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
            (0, 4, bass_pos, "f", "bd", 72),
            (4, 4 if tempo_tier == "upbeat" else 2, full_pos, "mf", "bd", 84),
        ]
        if tempo_tier == "upbeat":
            pattern_34.append((8, 4, full_pos, "mp", "bd", 78))
        else:
            pattern_34.extend(
                [
                    (6, 2, treb_pos, "mp", "bu", 54),
                    (8, 2, full_pos, "mf", "bd", 80),
                    (10, 2, treb_pos, "p", "bu", 52),
                ]
            )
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
            "brush_ticks": 80,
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
    bar_specs: list[dict] | None = None,
    groove_style: str = "default",
    modulation_bar: int | None = None,
    modulation_semitones: int = 0,
    *,
    groove_info: dict | None = None,
    triplet_feel: bool = False,
    folded_notes: list[dict] | None = None,
    pickup_shift_beats: float = 0.0,
    base_ticks_per_beat: int = 4,
) -> tuple[list[dict], dict[int, tuple[str, str]]]:
    """构建贴合原曲前奏 Riff、多轨呼吸层次与句尾换气加花的【原曲律动吉他弹唱谱】。"""
    tier = _tempo_tier(bpm)
    specs = bar_specs or [
        {"bar_idx": i, "start_tick": i * ticks_per_bar, "end_tick": (i + 1) * ticks_per_bar, "dur_ticks": ticks_per_bar}
        for i in range(num_bars)
    ]
    bar_directives = _plan_bar_accompaniment_directives(
        num_bars=num_bars,
        bar_specs=specs,
        sections=sections,
        base_ticks_per_beat=base_ticks_per_beat,
        pickup_shift_beats=pickup_shift_beats,
        bpm=bpm,
        groove_style=groove_style,
        groove_info=groove_info,
        triplet_feel=triplet_feel,
        folded_notes=folded_notes,
    )
    events: list[dict] = []
    section_markers: dict[int, tuple[str, str]] = {}

    hooks_by_bar: dict[int, list[dict]] = {}
    bar_lead_hint: dict[int, dict] = {}
    for ev in intro_hook_events:
        st_ev = int(ev["start_tick"])
        b_idx = _bar_index_for_tick(specs, st_ev)
        if 0 <= b_idx < num_bars:
            hooks_by_bar.setdefault(b_idx, []).append(ev)
            if b_idx not in bar_lead_hint and (st_ev - specs[b_idx]["start_tick"]) <= 2 and ev.get("positions"):
                bar_lead_hint[b_idx] = ev["positions"][0]

    prev_sec = None
    sec_local_idx = 0
    first_verse_seen = False
    is_current_first_verse = False

    for b in range(num_bars):
        b_start = specs[b]["start_tick"]
        b_end = specs[b]["end_tick"]
        bar_dur = b_end - b_start
        sec = sections[b] if b < len(sections) else "VERSE"
        b_dir = bar_directives[b]
        active_groove = str(b_dir["phrase_groove"])

        if sec != prev_sec:
            sec_local_idx = 0
            if sec == "VERSE":
                is_current_first_verse = not first_verse_seen
                first_verse_seen = True
            if num_bars >= 4:
                if sec == "CHORUS" and not allow_strum:
                    section_markers[b] = ("副歌", "饱满分解推进")
                elif sec == "VERSE":
                    if active_groove == "sparse_block_breathe":
                        sub_txt = "柱式抓弦呼吸留白"
                    elif active_groove == "syncopated_pinch":
                        sub_txt = "切分抓弦律动"
                    elif active_groove == "triplet_lilt":
                        sub_txt = "三连音慢摇分解"
                    elif active_groove == "percussive_chill":
                        sub_txt = "民谣拍弦切音律动"
                    elif active_groove == "palm_mute_drive":
                        sub_txt = "闷音八分律动"
                    elif active_groove == "sixteenth_flow" or tier == "slow_ballad":
                        sub_txt = "16分细腻原声分解"
                    elif tier == "upbeat":
                        sub_txt = "轻快根音抓弦"
                    elif tier == "mid":
                        sub_txt = "稳拍留白分解"
                    else:
                        sub_txt = "抒情抓弦分解" if is_current_first_verse else "原曲律动分解"
                    section_markers[b] = ("主歌", sub_txt)
                else:
                    section_markers[b] = SECTION_LABELS_CN.get(sec, ("段落", "弹唱伴奏"))
            prev_sec = sec
        else:
            sec_local_idx += 1

        if modulation_bar is not None and b == modulation_bar and modulation_semitones > 0:
            section_markers[b] = ("转调副歌", f"原曲升 {modulation_semitones} 半音")

        segs = _bar_chord_segments(shaped_chords, b_start, b_end)
        if not segs:
            continue

        single_chord_bar = len(segs) == 1
        next_sec = sections[b + 1] if (b + 1) < len(sections) else None
        next_bar_ch = _chord_at_tick(shaped_chords, b_end) if (b + 1) < num_bars else None

        if b == num_bars - 1 and num_bars >= 6:
            last_ch = segs[0][2]
            voicing_last = get_chord_voicing(last_ch)
            if voicing_last is not None:
                bass_s, shape = voicing_last
                events.append(
                    {
                        "start_tick": b_start,
                        "dur_ticks": bar_dur,
                        "positions": _strum_positions(shape, bass_s, "full", True),
                        "dynamics": "mf",
                        "brush_type": "ad",
                        "brush_ticks": 240,
                    }
                )
                continue

        if b_dir.get("quiet_pad") and sec not in ("INTRO", "INTERLUDE"):
            v_pad = get_chord_voicing(segs[0][2])
            if v_pad is not None:
                bass_s, shape = v_pad
                events.append(
                    {
                        "start_tick": b_start,
                        "dur_ticks": bar_dur,
                        "positions": _strum_positions(shape, bass_s, "bass", True),
                        "dynamics": "p",
                        "brush_type": "ad",
                        "brush_ticks": 190,
                    }
                )
                continue

        if b_dir.get("half_stop") and single_chord_bar and bar_dur == 16 and sec in ("VERSE", "CHORUS"):
            v_brk = get_chord_voicing(segs[0][2])
            if v_brk is not None:
                bass_s, shape = v_brk
                events.extend(
                    _emit_fingerpick_segment(
                        b_start, 8, segs[0][2], None, style="breathe", tempo_tier=tier, groove_style=active_groove, allow_let_ring=True
                    )
                )
                events.append(
                    {
                        "start_tick": b_start + 8,
                        "dur_ticks": 8,
                        "positions": _strum_positions(shape, bass_s, "full", True),
                        "dynamics": "mp",
                        "brush_type": "ad",
                        "brush_ticks": 180,
                    }
                )
                continue

        if sec in ("INTRO", "INTERLUDE"):
            bar_hooks = hooks_by_bar.get(b, [])
            is_vocal_entry_cue = next_sec in ("VERSE", "CHORUS") and single_chord_bar and bar_dur == 16
            if len(bar_hooks) >= 2 and not is_vocal_entry_cue:
                events.extend(_render_intro_riff_bar(b_start, b_end, segs, bar_hooks, max_span=max_span))
                continue
            if is_vocal_entry_cue:
                if len(bar_hooks) >= 2:
                    first_half_hooks = [h for h in bar_hooks if int(h["start_tick"]) < b_start + 8]
                    if first_half_hooks:
                        events.extend(
                            _render_intro_riff_bar(
                                b_start, b_start + 8, [(b_start, b_start + 8, segs[0][2])], first_half_hooks, max_span=max_span
                            )
                        )
                    else:
                        events.extend(
                            _emit_fingerpick_segment(
                                b_start, 8, segs[0][2], None, style="breathe", tempo_tier=tier, groove_style=active_groove
                            )
                        )
                    bass_s, shape = get_chord_voicing(segs[0][2])  # type: ignore[misc]
                    events.append(
                        {
                            "start_tick": b_start + 8,
                            "dur_ticks": 8,
                            "positions": _strum_positions(shape, bass_s, "full", True),
                            "dynamics": "mf",
                            "brush_type": "ad",
                            "brush_ticks": 210,
                        }
                    )
                else:
                    events.extend(
                        _emit_fingerpick_segment(
                            b_start, 16, segs[0][2], next_bar_ch, style="cue_breath", tempo_tier=tier, groove_style=active_groove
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
                        groove_style=active_groove,
                        allow_let_ring=(single_chord_bar or idx_seg == len(segs) - 1),
                    )
                )
            continue

        if sec == "CHORUS" and allow_strum:
            for idx_seg, (s0, s1, cn) in enumerate(segs):
                events.extend(
                    _emit_strum_segment(
                        s0,
                        s1 - s0,
                        cn,
                        tempo_tier=tier,
                        groove_style=active_groove,
                        allow_let_ring=(single_chord_bar or idx_seg == len(segs) - 1),
                        soft_chorus=bool(b_dir.get("soft_chorus")),
                    )
                )
            continue

        is_pre_chorus_build = allow_strum and sec == "VERSE" and next_sec == "CHORUS"

        if (
            b_dir.get("fill_half")
            and not is_pre_chorus_build
            and single_chord_bar
            and bar_dur == 16
        ):
            fill_evs = _emit_guitar_fill_half_bar(
                st=b_start + 8,
                ch_name=segs[0][2],
                next_bar_chord=next_bar_ch,
                tempo_tier=tier,
                allow_let_ring=True,
            )
            if fill_evs:
                events.extend(
                    _emit_fingerpick_segment(
                        st=b_start,
                        dur=8,
                        ch_name=segs[0][2],
                        next_bar_chord=None,
                        style="breathe" if active_groove == "sparse_block_breathe" else "standard",
                        is_bar_end=False,
                        tempo_tier=tier,
                        groove_style=active_groove,
                        allow_let_ring=True,
                    )
                )
                events.extend(fill_evs)
                continue

        for idx_seg, (s0, s1, cn) in enumerate(segs):
            seg_dur = s1 - s0
            is_last_seg = idx_seg == len(segs) - 1
            is_phrase_end = is_last_seg and ((sec_local_idx % 2 == 1) or next_sec != sec)

            if is_pre_chorus_build and single_chord_bar and seg_dur == 16:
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
                    groove_style=active_groove if sec in ("VERSE", "OUTRO") else groove_style,
                    allow_let_ring=(single_chord_bar or is_last_seg),
                )
            )

    events.sort(key=lambda e: e["start_tick"])
    return events, section_markers


def _parse_chord_pitch_classes(ch_name: str | None) -> tuple[int, int, set[int]] | None:
    """解析和弦名对应的 (根音PC, 低音PC, 和弦内音PC集合)，供中高把位 CAGED 双声部指弹动态配音使用。"""
    if not ch_name or ch_name in ("N", "-"):
        return None
    parts = ch_name.split("/", 1)
    base = parts[0]
    slash_str = parts[1] if len(parts) > 1 else None

    root_pc = -1
    qual = ""
    for p_name in sorted(PITCH_NAMES, key=len, reverse=True):
        if base.startswith(p_name):
            root_pc = PITCH_NAMES.index(p_name)
            qual = base[len(p_name) :]
            break
    if root_pc < 0:
        return None

    bass_pc = root_pc
    if slash_str:
        for p_name in sorted(PITCH_NAMES, key=len, reverse=True):
            if slash_str.startswith(p_name):
                bass_pc = PITCH_NAMES.index(p_name)
                break

    if qual.startswith("m7b5"):
        ivs = (0, 3, 6, 10)
    elif qual.startswith("maj7"):
        ivs = (0, 4, 7, 11)
    elif qual.startswith("m7"):
        ivs = (0, 3, 7, 10)
    elif qual.startswith("m"):
        ivs = (0, 3, 7)
    elif qual.startswith("sus4"):
        ivs = (0, 5, 7)
    elif qual.startswith("sus2"):
        ivs = (0, 2, 7)
    elif qual.startswith("add9"):
        ivs = (0, 2, 4, 7)
    elif qual.startswith("7"):
        ivs = (0, 4, 7, 10)
    else:
        ivs = (0, 4, 7)

    pcs = {(root_pc + iv) % 12 for iv in ivs} | {bass_pc}
    return root_pc, bass_pc, pcs


def _resolve_fingerstyle_support(
    ch_name: str | None,
    mel_s: int,
    mel_f: int,
    max_span: int = 4,
) -> tuple[tuple[int, int] | None, list[tuple[int, int]]]:
    """为任意把位（0~12品）的主旋律音匹配物理可按的低音根音与下方和弦内音（解决高把位副歌退化为光杆单音问题）。"""
    mel_pitch = STANDARD_STRING_MIDI[mel_s] + mel_f
    voicing = get_chord_voicing(ch_name or "")
    parsed = _parse_chord_pitch_classes(ch_name)
    if voicing is None and parsed is None:
        return None, []

    used_frets = [mel_f] if mel_f > 0 else []
    bass_choice: tuple[int, int] | None = None
    inner_choices: list[tuple[int, int]] = []

    if voicing is not None:
        bass_s, shape = voicing
        for bs in [bass_s] + [s for s in (6, 5, 4) if s != bass_s and s in shape]:
            if bs > mel_s and bs in shape:
                bf = shape[bs]
                b_pitch = STANDARD_STRING_MIDI[bs] + bf
                if b_pitch <= mel_pitch - 3 and _within_span(used_frets + ([bf] if bf > 0 else []), max_span):
                    bass_choice = (bs, bf)
                    if bf > 0:
                        used_frets.append(bf)
                    break

        if bass_choice is not None:
            for ins in (3, 4, 2, 5):
                if ins <= mel_s or ins == bass_choice[0] or ins not in shape:
                    continue
                inf = shape[ins]
                in_pitch = STANDARD_STRING_MIDI[ins] + inf
                if (
                    in_pitch <= mel_pitch - 2
                    and (mel_pitch - in_pitch) % 12 != 1
                    and _within_span(used_frets + ([inf] if inf > 0 else []), max_span)
                ):
                    inner_choices.append((ins, inf))
                    if inf > 0:
                        used_frets.append(inf)
                    if len(inner_choices) >= 3:
                        break
            if inner_choices or mel_f <= 4:
                return bass_choice, inner_choices

    if parsed is None:
        return bass_choice, inner_choices
    root_pc, bass_pc, chord_pcs = parsed
    used_frets = [mel_f] if mel_f > 0 else []

    if bass_choice is None:
        for bs in (6, 5, 4):
            if bs <= mel_s:
                continue
            open_p = STANDARD_STRING_MIDI[bs]
            if (open_p % 12) in (bass_pc, root_pc) and open_p <= mel_pitch - 3:
                bass_choice = (bs, 0)
                break

    if bass_choice is None:
        best_b: tuple[float, int, int] | None = None
        f_lo = max(1, mel_f - 3) if mel_f > 0 else 1
        f_hi = min(12, (mel_f + 2) if mel_f > 0 else 4)
        for bs in (6, 5, 4):
            if bs <= mel_s:
                continue
            for bf in range(f_lo, f_hi + 1):
                if not _within_span(used_frets + [bf], max_span):
                    continue
                bp = STANDARD_STRING_MIDI[bs] + bf
                if bp > mel_pitch - 3:
                    continue
                pc = bp % 12
                if pc in (bass_pc, root_pc) or pc in chord_pcs:
                    role_cost = 0.0 if pc == bass_pc else (0.35 if pc == root_pc else 1.4)
                    dist_cost = abs(bf - max(2, mel_f)) * 0.22 - bs * 0.08
                    cand = (role_cost + dist_cost, bs, bf)
                    if best_b is None or cand[0] < best_b[0]:
                        best_b = cand
        if best_b is not None:
            bass_choice = (best_b[1], best_b[2])
            if best_b[2] > 0:
                used_frets.append(best_b[2])

    inner_choices = []
    anchor_f = mel_f if mel_f > 0 else (bass_choice[1] if (bass_choice and bass_choice[1] > 0) else 2)
    f_lo = max(0 if anchor_f <= 5 else 1, anchor_f - 3)
    f_hi = min(12, anchor_f + 3)
    for ins in (3, 2, 4, 5):
        if ins <= mel_s or (bass_choice is not None and ins == bass_choice[0]):
            continue
        best_in: tuple[float, int] | None = None
        for inf in range(f_lo, f_hi + 1):
            trial_frets = used_frets + ([inf] if inf > 0 else [])
            if not _within_span(trial_frets, max_span):
                continue
            inp = STANDARD_STRING_MIDI[ins] + inf
            if inp > mel_pitch - 2 or (mel_pitch - inp) % 12 == 1:
                continue
            if (inp % 12) in chord_pcs:
                c_sc = abs(inf - anchor_f) * 0.25 + (0.35 if (inf == 0 and anchor_f >= 6) else 0.0)
                if best_in is None or c_sc < best_in[0]:
                    best_in = (c_sc, inf)
        if best_in is not None:
            inner_choices.append((ins, best_in[1]))
            if best_in[1] > 0:
                used_frets.append(best_in[1])
            if len(inner_choices) >= 3:
                break

    return bass_choice, inner_choices


def enrich_melody_with_chord_tones(
    melody_events: list[dict],
    shaped_chords: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    max_span: int = 4,
    bar_offset_ticks: int = 0,
    total_end_tick: int | None = None,
    *,
    sections: list[str] | None = None,
    bpm: float = 84.0,
    bar_specs: list[dict] | None = None,
) -> list[dict]:
    """将单音旋律升级为【真实单把吉他双声部指弹独奏】：
    - 旋律长音保持连音发声（tied_hold -> -.string）期间，下方中低音弦持续按律动走低音与分解和弦内音（伴奏不断流）
    - 副歌高把位（5~12品）自动启用空弦主根音与 CAGED 同把位和弦指型托底，彻底根治高潮退化为光杆单音
    - 副歌强拍与反拍融入“刷弦带旋律（扫弦最高音精准落在主旋律音上）”
    """
    win_start = bar_offset_ticks
    win_end = total_end_tick if total_end_tick is not None else (bar_offset_ticks + num_bars * ticks_per_bar)
    half_bar = max(2, ticks_per_bar // 2)
    chord_start_ticks = {int(c["start_tick"]) for c in shaped_chords}
    tier = _tempo_tier(bpm)
    pulse_step = 2
    specs = bar_specs or [
        {"bar_idx": i, "start_tick": win_start + i * ticks_per_bar, "end_tick": win_start + (i + 1) * ticks_per_bar, "dur_ticks": ticks_per_bar}
        for i in range(max(1, num_bars))
    ]

    enriched_melody: list[dict] = []
    active_bass_hold: tuple[int, int, str] | None = None

    for ev in melody_events:
        st = int(ev["start_tick"])
        if st < win_start or st >= win_end:
            continue
        dur = min(int(ev["dur_ticks"]), win_end - st)
        raw_pos = [dict(p) for p in ev["positions"]]
        if not raw_pos:
            continue

        if len(raw_pos) >= 2 and dur <= pulse_step:
            active_bass_hold = None
            enriched_melody.append(
                {
                    "start_tick": st,
                    "dur_ticks": dur,
                    "positions": sorted(raw_pos, key=lambda x: x["string"]),
                    "dynamics": ev.get("dynamics", "mf"),
                    "brush_type": "bd" if len(raw_pos) >= 3 else None,
                    "brush_ticks": 68 if len(raw_pos) >= 3 else 0,
                }
            )
            continue

        top_atom = min(raw_pos, key=lambda p: int(p["string"]))
        mel_s = int(top_atom["string"])
        mel_f = int(top_atom["fret"])

        slice_points = [st]
        if dur >= 4:
            nxt_grid = ((st // pulse_step) + 1) * pulse_step
            while nxt_grid < st + dur:
                if nxt_grid - slice_points[-1] >= pulse_step:
                    slice_points.append(nxt_grid)
                nxt_grid += pulse_step
        slice_points.append(st + dur)

        inner_rot = 0
        for sl_idx in range(len(slice_points) - 1):
            t_cur = slice_points[sl_idx]
            d_cur = slice_points[sl_idx + 1] - t_cur
            is_mel_attack = sl_idx == 0

            b_idx = _bar_index_for_tick(specs, t_cur)
            b_sp = specs[b_idx] if b_idx < len(specs) else specs[-1]
            rel_bar_t = t_cur - b_sp["start_tick"]
            sec_here = sections[b_idx] if (sections and b_idx < len(sections)) else "VERSE"
            is_chorus = sec_here == "CHORUS"

            ch_name = _chord_at_tick(shaped_chords, t_cur)
            bass_sup, inner_sups = _resolve_fingerstyle_support(ch_name, mel_s, mel_f, max_span=max_span)

            is_bar_downbeat = (rel_bar_t == 0) or (t_cur in chord_start_ticks)
            is_half_accent = (rel_bar_t == half_bar)
            is_chorus_strum_slot = is_chorus and (rel_bar_t in (0, 6, 8, 12) if tier != "slow_ballad" else rel_bar_t in (0, 4, 8, 12))

            pos_slice: list[dict] = []
            if is_mel_attack:
                mel_dict: dict = {"string": mel_s, "fret": mel_f, "let_ring": False}
                if top_atom.get("hammer_pull") and len(slice_points) == 2:
                    mel_dict["hammer_pull"] = True
                elif top_atom.get("slide") and len(slice_points) == 2:
                    mel_dict["slide"] = True
                pos_slice.append(mel_dict)
            else:
                pos_slice.append({"string": mel_s, "fret": mel_f, "tied_hold": True})

            used_f = [mel_f] if mel_f > 0 else []

            if is_mel_attack and (is_bar_downbeat or is_half_accent or is_chorus_strum_slot):
                if bass_sup is not None:
                    bs, bf = bass_sup
                    pos_slice.append({"string": bs, "fret": bf, "let_ring": False})
                    if bf > 0:
                        used_f.append(bf)
                    active_bass_hold = (bs, bf, ch_name or "")
                else:
                    active_bass_hold = None

                want_inner = 2 if (is_chorus or is_bar_downbeat) else 1
                added = 0
                for ins, inf in inner_sups:
                    if added >= want_inner:
                        break
                    if any(p["string"] == ins for p in pos_slice):
                        continue
                    if _within_span(used_f + ([inf] if inf > 0 else []), max_span):
                        pos_slice.append({"string": ins, "fret": inf, "let_ring": False})
                        if inf > 0:
                            used_f.append(inf)
                        added += 1
            elif not is_mel_attack:
                if is_bar_downbeat and bass_sup is not None:
                    bs, bf = bass_sup
                    pos_slice.append({"string": bs, "fret": bf, "let_ring": False})
                    if bf > 0:
                        used_f.append(bf)
                    active_bass_hold = (bs, bf, ch_name or "")
                else:
                    if (
                        active_bass_hold is not None
                        and ch_name == active_bass_hold[2]
                        and active_bass_hold[0] != mel_s
                        and _within_span(used_f + ([active_bass_hold[1]] if active_bass_hold[1] > 0 else []), max_span)
                    ):
                        pos_slice.append({"string": active_bass_hold[0], "fret": active_bass_hold[1], "tied_hold": True})
                        if active_bass_hold[1] > 0:
                            used_f.append(active_bass_hold[1])
                    elif bass_sup is not None and is_half_accent:
                        bs, bf = bass_sup
                        pos_slice.append({"string": bs, "fret": bf, "let_ring": False})
                        if bf > 0:
                            used_f.append(bf)
                        active_bass_hold = (bs, bf, ch_name or "")
                    else:
                        active_bass_hold = None

                    avail_in = [
                        (ins, inf)
                        for ins, inf in inner_sups
                        if all(p["string"] != ins for p in pos_slice)
                        and _within_span(used_f + ([inf] if inf > 0 else []), max_span)
                    ]
                    if avail_in:
                        pick_in = avail_in[inner_rot % len(avail_in)]
                        inner_rot += 1
                        pos_slice.append({"string": pick_in[0], "fret": pick_in[1], "let_ring": False})
                        if pick_in[1] > 0:
                            used_f.append(pick_in[1])
                        if is_chorus and rel_bar_t in (4, 12) and len(avail_in) >= 2:
                            pick_in2 = avail_in[inner_rot % len(avail_in)]
                            if pick_in2[0] != pick_in[0] and _within_span(used_f + ([pick_in2[1]] if pick_in2[1] > 0 else []), max_span):
                                pos_slice.append({"string": pick_in2[0], "fret": pick_in2[1], "let_ring": False})
                    elif bass_sup is not None and all(p["string"] != bass_sup[0] for p in pos_slice):
                        pos_slice.append({"string": bass_sup[0], "fret": bass_sup[1], "let_ring": False})
                        active_bass_hold = (bass_sup[0], bass_sup[1], ch_name or "")
            else:
                if (
                    active_bass_hold is not None
                    and ch_name == active_bass_hold[2]
                    and all(int(p["string"]) != active_bass_hold[0] for p in pos_slice)
                    and _within_span(used_f + ([active_bass_hold[1]] if active_bass_hold[1] > 0 else []), max_span)
                ):
                    pos_slice.append({"string": active_bass_hold[0], "fret": active_bass_hold[1], "tied_hold": True})
                elif bass_sup is not None and (rel_bar_t % 4 == 0):
                    bs, bf = bass_sup
                    pos_slice.append({"string": bs, "fret": bf, "let_ring": False})
                    active_bass_hold = (bs, bf, ch_name or "")
                else:
                    active_bass_hold = None

            pos_slice.sort(key=lambda x: x["string"])
            real_attack_cnt = sum(1 for p in pos_slice if not p.get("tied_hold"))
            if is_bar_downbeat and real_attack_cnt >= 3:
                dyn_mark = "f"
            elif is_mel_attack and (is_bar_downbeat or is_half_accent or is_chorus):
                dyn_mark = "mf"
            elif not is_mel_attack:
                dyn_mark = "mp" if is_chorus else "p"
            else:
                dyn_mark = "mp"

            if is_mel_attack and real_attack_cnt >= 4:
                brush = 82
            elif is_mel_attack and real_attack_cnt == 3:
                brush = 68
            elif is_mel_attack and real_attack_cnt == 2 and (is_bar_downbeat or is_chorus_strum_slot):
                brush = 54
            else:
                brush = 0

            enriched_melody.append(
                {
                    "start_tick": t_cur,
                    "dur_ticks": d_cur,
                    "positions": pos_slice,
                    "dynamics": dyn_mark,
                    "brush_type": "bd" if brush > 0 else None,
                    "brush_ticks": brush,
                }
            )

    filled_events: list[dict] = []
    cursor = win_start
    prev_mel_pitch = 72
    for ev in sorted(enriched_melody, key=lambda e: e["start_tick"]):
        st = ev["start_tick"]
        mel_atoms = [p for p in ev["positions"] if not p.get("tied_hold")]
        cur_mel_pitch = (
            max(STANDARD_STRING_MIDI[int(p["string"])] + int(p["fret"]) for p in mel_atoms)
            if mel_atoms
            else prev_mel_pitch
        )
        if st - cursor >= 2:
            ceil_p = min(prev_mel_pitch, cur_mel_pitch)
            filled_events.extend(
                _generate_arpeggio_fill(cursor, st, shaped_chords, step_ticks=2, ceiling_pitch=ceil_p)
            )
        filled_events.append(ev)
        cursor = st + ev["dur_ticks"]
        prev_mel_pitch = cur_mel_pitch

    if win_end - cursor >= 2:
        filled_events.extend(
            _generate_arpeggio_fill(cursor, win_end, shaped_chords, step_ticks=2, ceiling_pitch=prev_mel_pitch)
        )

    filled_events.sort(key=lambda e: e["start_tick"])
    return filled_events


def _generate_arpeggio_fill(
    start_tick: int,
    end_tick: int,
    shaped_chords: list[dict],
    step_ticks: int = 2,
    ceiling_pitch: int = 76,
    allow_let_ring: bool = True,
) -> list[dict]:
    """在旋律空白拍生成过渡分解填充，严格限制填充音高低于前后主旋律音区，杜绝伴奏抢弹 1 弦反客为主。"""
    events: list[dict] = []
    t = start_tick
    step_idx = 0
    while t + step_ticks <= end_tick:
        ch_name = _chord_at_tick(shaped_chords, t)
        voicing = get_chord_voicing(ch_name or "")
        if voicing is not None:
            bass_s, shape = voicing
            # 筛选严格低于主旋律音高至少大二度(2半音)的可用伴奏弦
            allowed_inner = [
                s
                for s in (3, 2, 4, 1, 5)
                if s in shape and s != bass_s and (STANDARD_STRING_MIDI[s] + shape[s]) <= (ceiling_pitch - 2)
            ]
            if not allowed_inner:
                allowed_inner = [s for s in (4, 3, 5) if s in shape and s != bass_s] or [bass_s]

            cycle = [bass_s] + [allowed_inner[i % len(allowed_inner)] for i in range(7)]
            bar_pos = (t % 16) // 2
            if step_idx == 0 or (t % 16 == 0):
                s_hi = allowed_inner[0]
                if s_hi != bass_s:
                    pos = sorted(
                        [
                            {"string": bass_s, "fret": shape[bass_s], "let_ring": allow_let_ring},
                            {"string": s_hi, "fret": shape[s_hi], "let_ring": allow_let_ring},
                        ],
                        key=lambda x: x["string"],
                    )
                else:
                    pos = [{"string": bass_s, "fret": shape[bass_s], "let_ring": allow_let_ring}]
                arp_dyn = "mp"
            else:
                target_s = cycle[step_idx % len(cycle)]
                pos = [{"string": target_s, "fret": shape[target_s], "let_ring": allow_let_ring}]
                arp_dyn = "mp" if bar_pos in (2, 4, 6) else "p"
            events.append(
                {
                    "start_tick": t,
                    "dur_ticks": step_ticks,
                    "positions": pos,
                    "dynamics": arp_dyn,
                    "brush_type": None,
                    "brush_ticks": 0,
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
    bar_specs: list[dict] | None = None,
) -> list[dict]:
    specs = bar_specs or [
        {"bar_idx": i, "start_tick": i * ticks_per_bar, "end_tick": (i + 1) * ticks_per_bar, "dur_ticks": ticks_per_bar, "ts": [ticks_per_bar // 4, 4]}
        for i in range(num_bars)
    ]
    bars_summary = []
    prev_sec = None
    for b in range(num_bars):
        b_start = specs[b]["start_tick"]
        b_end = specs[b]["end_tick"]
        bar_chords: list[str] = []
        for ch in chords:
            overlap = min(b_end, ch["end_tick"]) - max(b_start, ch["start_tick"])
            if overlap >= 2:
                if not bar_chords or bar_chords[-1] != ch["name"]:
                    bar_chords.append(ch["name"])
        sec_code = sections[b] if (sections and b < len(sections)) else "VERSE"
        sec_cn, pattern_cn = SECTION_LABELS_CN.get(sec_code, ("段落", "弹唱伴奏"))
        if specs[b].get("ts") == [2, 4]:
            pattern_cn = "2/4 过渡拍"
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
                "time_signature": specs[b].get("ts", [4, 4]),
            }
        )
    return bars_summary


class GuitarArranger(BaseArranger):
    """吉他谱编排器（支持和弦集智能变调夹、2/4过渡拍、完整前奏Riff与原曲律动自适应）。"""

    def arrange(self, score: dict) -> dict:
        guitar_cfg = load_config()["guitar"]
        meta = score["meta"]
        mode = str(meta.get("mode", "LEAD"))

        base_ticks_per_beat = 4
        beats_per_bar = int(meta["time_signature"][0])
        ticks_per_bar = beats_per_bar * base_ticks_per_beat

        groove_info = meta.get("accompaniment_groove") or {}
        groove_style = str(groove_info.get("recommended_style", "default"))
        triplet_feel = bool(meta.get("triplet_feel", False))

        if mode in ARRANGED_MODES:
            user_subdiv = int(guitar_cfg.get("lead_subdivision", 2))
        else:
            user_subdiv = int(guitar_cfg.get("original_subdivision", 4))
        grid_step = max(1, base_ticks_per_beat // max(1, user_subdiv))
        legato_gap_ticks = int(round(float(guitar_cfg.get("legato_max_gap_beats", 1.0)) * base_ticks_per_beat))

        capo_info = choose_capo(
            key_root=int(meta.get("key_root", 0)),
            key_mode=str(meta.get("key_mode", "major")),
            max_capo=int(guitar_cfg.get("max_capo", 7)),
            chords=score.get("chords") or None,
        )
        capo = capo_info["capo"]

        beats = np.asarray(meta.get("beats", [0.0, 0.5]), dtype=float)
        downbeats = np.asarray(meta.get("downbeats", [0.0]), dtype=float)
        bar_beat_starts_meta = list(meta.get("bar_beat_starts") or [])

        # 先确定 pickup_shift_beats 以对齐所有音符与和弦起止点
        if bar_beat_starts_meta:
            first_bar_beat = int(bar_beat_starts_meta[0]) % beats_per_bar
        elif len(downbeats) > 0 and len(beats) > 0:
            first_bar_beat = int(np.argmin(np.abs(beats - downbeats[0]))) % beats_per_bar
        else:
            first_bar_beat = 0
        pickup_shift_beats = float((beats_per_bar - first_bar_beat) % beats_per_bar)

        raw_notes = score["tracks"][0]["notes"] if score.get("tracks") else []
        # 弹唱/指弹高潮副歌允许上探至 1 弦 12 品 (E5=76)，避免副歌高音被逐音硬砍八度
        max_midi = max(76, int(guitar_cfg.get("comfortable_max_midi", 74)))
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
            step_here = 1 if (mode in ARRANGED_MODES and n.get("note_role") == "inst") else grid_step
            st = int(round(st_raw / step_here)) * step_here
            dt_raw = max(step_here, int(round(float(n["dur_beats"]) * base_ticks_per_beat)))
            dt = max(step_here, int(round(dt_raw / step_here)) * step_here)
            tick_buckets.setdefault(st, []).append({**n, "start_tick": st, "dur_ticks": dt})

        sorted_ticks = sorted(tick_buckets.keys())
        chord_groups = []
        for idx, st in enumerate(sorted_ticks):
            bucket = tick_buckets[st]
            if mode in ARRANGED_MODES and len(bucket) > 1:
                top_note = max(bucket, key=lambda x: (x.get("velocity", 0.5), x["rel_pitch"]))
                bucket = [top_note]

            raw_dur = max(item["dur_ticks"] for item in bucket)
            if idx + 1 < len(sorted_ticks):
                gap_to_next = sorted_ticks[idx + 1] - st
                if raw_dur > gap_to_next:
                    raw_dur = gap_to_next
                elif (gap_to_next - raw_dur) <= legato_gap_ticks:
                    raw_dur = gap_to_next
            raw_dur = max(1, min(raw_dur, ticks_per_bar * 2))
            chord_groups.append({"start_tick": st, "dur_ticks": raw_dur, "notes": bucket})

        pure_melody_events = assign_fingerings_dp(
            chord_groups,
            guitar_cfg,
            prefer_high_strings=(mode in ARRANGED_MODES),
            annotate_articulations=True,
        )

        # 前奏/间奏引子指法：若有原曲木吉他双声部复音引子则优先融合，保持在 0~7 品舒适中低把位
        low_pos_intro_groups = []
        raw_intro_poly = list(meta.get("intro_poly_notes") or [])
        if mode in ARRANGED_MODES and raw_intro_poly:
            poly_folded = fold_pitch_to_guitar(
                raw_intro_poly,
                capo=capo,
                mode="ORIGINAL",
                min_midi=int(min(guitar_cfg.get("tuning_midi", [40]))),
                max_midi=71,
            )
            poly_buckets: dict[int, list[dict]] = {}
            for pn in poly_folded:
                sb_p = float(pn["onset_beat"]) + pickup_shift_beats
                st_p = max(0, int(round(sb_p * base_ticks_per_beat)))
                dt_p = max(1, int(round(float(pn["dur_beats"]) * base_ticks_per_beat)))
                poly_buckets.setdefault(st_p, []).append({**pn, "start_tick": st_p, "dur_ticks": dt_p})
            p_ticks = sorted(poly_buckets.keys())
            for p_i, st_p in enumerate(p_ticks):
                bkt = sorted(poly_buckets[st_p], key=lambda x: -x.get("velocity", 0.5))[:2]
                dur_p = max(item["dur_ticks"] for item in bkt)
                if p_i + 1 < len(p_ticks):
                    dur_p = min(dur_p, max(1, p_ticks[p_i + 1] - st_p))
                low_pos_intro_groups.append({"start_tick": st_p, "dur_ticks": max(1, min(dur_p, ticks_per_bar)), "notes": bkt})
        else:
            for grp in chord_groups:
                if not any(n.get("note_role") == "inst" for n in grp["notes"]):
                    continue
                adapted_grp_notes = []
                for item in grp["notes"]:
                    rp = int(item["rel_pitch"])
                    while rp > 71:  # B4 (1弦7品)
                        rp -= 12
                    adapted_grp_notes.append({**item, "rel_pitch": rp})
                low_pos_intro_groups.append({**grp, "notes": adapted_grp_notes})

        intro_hook_events = (
            assign_fingerings_dp(
                low_pos_intro_groups,
                guitar_cfg,
                prefer_high_strings=True,
                max_fret_override=7,
                annotate_articulations=True,
            )
            if (mode in ARRANGED_MODES and low_pos_intro_groups)
            else []
        )

        shaped_chords = []
        for ch in score.get("chords", []):
            sb = float(ch["start_beat"]) + pickup_shift_beats
            eb = float(ch["end_beat"]) + pickup_shift_beats
            shaped_name = transpose_chord_name(
                int(ch["root"]),
                str(ch["quality"]),
                capo,
                bass=ch.get("bass"),
            )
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
                            "modulated": bool(ch.get("modulated", False)),
                        }
                    )

        max_event_tick = max((e["start_tick"] + e["dur_ticks"] for e in pure_melody_events), default=0)
        max_chord_tick = max((c["end_tick"] for c in shaped_chords), default=0)

        # 构建精确的小节网格（包含任何曲中 2/4 呼吸过渡小节）
        prelim_max_tick = max(ticks_per_bar, max_event_tick, max_chord_tick)
        bar_specs, _ = _build_bar_specs(
            beats=beats,
            downbeats=downbeats,
            bar_beat_starts_meta=bar_beat_starts_meta,
            default_beats_per_bar=beats_per_bar,
            base_ticks_per_beat=base_ticks_per_beat,
            min_required_ticks=prelim_max_tick,
        )

        # 修剪尾随极微弱余音跨入的空白尾小节
        if len(bar_specs) >= 2:
            last_sp = bar_specs[-1]
            last_bar = last_sp["start_tick"]
            energy = meta.get("beat_energy", [])
            if (
                last_bar > 0
                and 0 < max_chord_tick - last_bar <= base_ticks_per_beat
                and shaped_chords
                and shaped_chords[-1]["start_tick"] < last_bar
                and len(energy)
                and energy[-1] < 0.25
                and (not pure_melody_events or pure_melody_events[-1]["start_tick"] < last_bar)
            ):
                shaped_chords[-1]["end_tick"] = max_chord_tick = last_bar
            if (
                last_bar > 0
                and 0 < max_event_tick - last_bar <= 2
                and max_chord_tick <= last_bar
                and pure_melody_events
                and pure_melody_events[-1]["start_tick"] < last_bar
            ):
                pure_melody_events[-1]["dur_ticks"] = last_bar - pure_melody_events[-1]["start_tick"]
                max_event_tick = last_bar
            if max(max_event_tick, max_chord_tick) <= last_bar:
                bar_specs.pop()

        num_bars = len(bar_specs)
        total_end_tick = bar_specs[-1]["end_tick"]

        # 在 ORIGINAL 原版吉他模式下，同样在小节换和弦边界截断跨和弦 Let Ring 防浑浊，并在同和弦内保留低音弦连音共鸣
        if mode == "ORIGINAL" and shaped_chords:
            chord_change_set = {int(c["start_tick"]) for c in shaped_chords}
            for sp in bar_specs:
                changes_in_bar = [t for t in chord_change_set if sp["start_tick"] < t < sp["end_tick"]]
                if changes_in_bar:
                    first_chg = min(changes_in_bar)
                    for ev in pure_melody_events:
                        if sp["start_tick"] <= ev["start_tick"] < first_chg:
                            for p in ev["positions"]:
                                p["let_ring"] = False

        sections = (
            detect_song_sections(
                folded_notes=folded_notes,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                base_ticks_per_beat=base_ticks_per_beat,
                pickup_shift_beats=pickup_shift_beats,
                beat_energy=meta.get("beat_energy"),
                tab_source=str(meta.get("tab_source", "vocals")),
                bar_specs=bar_specs,
            )
            if mode in ARRANGED_MODES
            else ["ORIGINAL"] * num_bars
        )

        modulation = meta.get("modulation")
        mod_bar_idx: int | None = None
        mod_semis = 0
        if isinstance(modulation, dict) and modulation.get("semitones"):
            mod_tick = int(round((float(modulation["start_beat"]) + pickup_shift_beats) * base_ticks_per_beat))
            mod_bar_idx = _bar_index_for_tick(bar_specs, mod_tick)
            mod_semis = int(modulation["semitones"])

        bar_chords = build_bar_chord_chart(
            shaped_chords, num_bars, ticks_per_bar, sections=sections, bar_specs=bar_specs
        )
        chord_diagrams = build_chord_diagrams_metadata(shaped_chords)

        bpm_val = float(meta.get("bpm", 80.0))
        tier = _tempo_tier(bpm_val)

        guide_events: list[dict] = []
        if mode in ARRANGED_MODES and shaped_chords:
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
                bar_specs=bar_specs,
                groove_style=groove_style,
                modulation_bar=mod_bar_idx,
                modulation_semitones=mod_semis,
                groove_info=groove_info,
                triplet_feel=triplet_feel,
                folded_notes=folded_notes,
                pickup_shift_beats=pickup_shift_beats,
                base_ticks_per_beat=base_ticks_per_beat,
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
                bar_specs=bar_specs,
                groove_style=groove_style,
                modulation_bar=mod_bar_idx,
                modulation_semitones=mod_semis,
                groove_info=groove_info,
                triplet_feel=triplet_feel,
                folded_notes=folded_notes,
                pickup_shift_beats=pickup_shift_beats,
                base_ticks_per_beat=base_ticks_per_beat,
            )
            solo_chord_melody_events = enrich_melody_with_chord_tones(
                pure_melody_events,
                shaped_chords,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                max_span=max_span_val,
                total_end_tick=total_end_tick,
                sections=sections,
                bpm=bpm_val,
                bar_specs=bar_specs,
            )
            track_sing_main = {
                "name": "原曲律动弹唱谱 (呼吸伴奏 + 换气加花 + 副歌扫弦)",
                "kind": "sing_practice",
                "events": sing_strum_events,
                "section_markers": {str(k): list(v) for k, v in markers_main.items()},
            }
            track_sing_finger = {
                "name": "舒缓纯分解弹唱谱 (全曲指弹伴奏 · 不扫弦)",
                "kind": "sing_fingerstyle",
                "events": sing_finger_events,
                "section_markers": {str(k): list(v) for k, v in markers_finger.items()},
            }
            track_fingerstyle_solo = {
                "name": "双声部指弹独奏谱 (主旋律 + 持续低音分解伴奏)",
                "kind": "solo_reference",
                "events": solo_chord_melody_events,
                "section_markers": {str(k): list(v) for k, v in markers_main.items()},
            }
            if mode == "FINGERSTYLE":
                arranged_tracks = [track_fingerstyle_solo, track_sing_main, track_sing_finger]
                primary_events = solo_chord_melody_events
            else:
                arranged_tracks = [track_sing_main, track_sing_finger, track_fingerstyle_solo]
                primary_events = sing_strum_events
            if any(n.get("note_role") == "vocal" for n in folded_notes):
                guide_events = pure_melody_events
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
        if groove_style == "percussive_chill":
            verse_tip = "主歌 (原曲拍弦切音律动)：根 - 3 - 拍弦切音(x) - 抓(12)（第 2、4 拍右手轻拍琴弦切音还原原曲轻快弹性）"
            chorus_tip = "副歌扫弦：↓  ✕↑ (空)↑✕↑（第 2、4 拍正拍右手鱼际切音扫弦）" if has_chorus_strum else verse_tip
        elif groove_style == "palm_mute_drive":
            verse_tip = "主歌 (原曲闷音推进)：右手鱼际轻靠琴桥闷音 {pm} 弹八分根音脉冲，第 2、4 拍点缀高音双音"
            chorus_tip = "副歌扫弦：放开闷音饱满推进扫弦 ↓  ↓↑  ↓  ↓↑" if has_chorus_strum else verse_tip
        elif groove_style == "sixteenth_flow" and tier == "ballad":
            verse_tip = "主歌 (原曲 16 分细腻分解)：根 - 43 - 2 - 32 - 1 - 32 - 3 - 2（贴合原曲密集指弹分解织体）"
            chorus_tip = "副歌扫弦：↓  ↓↑ (空)↑↓↑（强拍扎稳低音弦，上挑轻扫 1~3 弦）" if has_chorus_strum else verse_tip
        elif tier == "upbeat":
            verse_tip = "主歌 (轻快不赶拍)：根(4分) - 抓123(4分) - 根(4分) - 抓123(4分) “咚-嚓-咚-嚓”四分律动"
            chorus_tip = "副歌扫弦：↓(4分)  ↓(4分)  ↓(4分)  ↓↑(8分) 稳健四分推进" if has_chorus_strum else verse_tip
        elif tier == "mid":
            verse_tip = "主歌 (中速稳拍)：根(4分留白) - 3 - 2 - 抓(12)(4分) - 3 - 2（首拍四分扎稳根音，从容换弦）"
            chorus_tip = "副歌扫弦：↓(4分)  ↓↑(8分)  ↓(4分)  ↓↑(8分) 舒展对拍扫弦" if has_chorus_strum else verse_tip
        elif tier == "slow_ballad":
            verse_tip = "主歌 (慢板原曲呼吸律动)：柱式抓弦留白渐进至 16 分细腻分解（根 - 43 - 2 - 32 - 1 - 32 - 3 - 2），换气空隙带挂留音加花"
            chorus_tip = (
                "副歌扫弦 (慢板 16 分推进)：↓  ↓↑(延)↑↓↑ | ↓  ↓↑(延)↑↓↑（16 分细腻律动托起慢歌高潮，不断拍）"
                if has_chorus_strum
                else "全曲 16 分分解：根 - 43 - 2 - 32 - 1 - 32 - 3 - 2（换和弦扎稳新根音）"
            )
        else:
            verse_tip = "主歌 (慢板抒情)：根 - 3 - 抓(12) - 3 - 2 - 3  与  5 - 3 - 2 - 3 - 1 - 3 - 2 - 3"
            chorus_tip = (
                "副歌扫弦：↓  ↓↑ (空)↑↓↑（第 1 拍扫低音根音弦，第 3 拍正拍空扫延音，上挑 ↑ 仅轻扫高音 1~3 弦）"
                if has_chorus_strum
                else "全曲分解：根 - 3 - 2 - 3 - 1 - 3 - 2 - 3（换和弦时重弹新根音）"
            )

        practice_guide: dict = {
            "tempo_tier": tier,
            "groove_style": groove_style,
            "verse_pattern": verse_tip,
            "chorus_pattern": chorus_tip,
        }
        if mod_bar_idx is not None and mod_semis > 0:
            practice_guide["modulation_tip"] = f"第 {mod_bar_idx + 1} 小节起原曲整体升 {mod_semis} 个半音转调"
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
                "bar_specs": bar_specs,
                "modulation": modulation,
                "practice_guide": practice_guide,
            },
            "chord_diagrams": chord_diagrams,
            "bar_chords": bar_chords,
            "chords": shaped_chords,
            "events": primary_events,
            "tracks": arranged_tracks,
            "guide_events": guide_events,
        }
