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
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from operator import itemgetter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arrangers.base import BaseArranger
from arrangers.phrases import Pattern, brush_direction, choose_patterns, measure_phrases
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
    "F/G": (6, {6: 3, 4: 3, 3: 2, 2: 1, 1: 1}),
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
    "Esus2": (6, {6: 0, 5: 2, 4: 4, 3: 4, 2: 0, 1: 0}),
    "F7": (6, {6: 1, 5: 3, 4: 1, 3: 2, 2: 1, 1: 1}),
    "Fmaj7": (4, {4: 3, 3: 2, 2: 1, 1: 0}),
    "Fm7": (6, {6: 1, 5: 3, 4: 1, 3: 1, 2: 1, 1: 1}),
    "Fsus4": (6, {6: 1, 5: 3, 4: 3, 3: 3, 2: 1, 1: 1}),
    "Fsus2": (6, {6: 1, 4: 3, 3: 0, 2: 1, 1: 1}),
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
    "Am7b5": (5, {5: 0, 4: 1, 3: 0, 2: 1}),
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
    ("G", "Em"): (6, 2),
    ("G", "Em7"): (6, 2),
    ("Em", "G"): (6, 2),
    ("Em", "C"): (5, 2),
    ("G", "C"): (5, 2),
    ("C", "G"): (5, 2),
    ("D", "Bm"): (5, 4),
    ("D", "Em"): (6, 2),
}

SECTION_LABELS_CN: dict[str, tuple[str, str]] = {
    "ORIGINAL": ("独奏", "原版吉他声部"),
    "INTRO": ("前奏", "前奏引子"),
    "VERSE": ("主歌", "分解伴奏"),
    "CHORUS": ("副歌", "民谣扫弦"),
    "INTERLUDE": ("间奏", "间奏衔接"),
    "OUTRO": ("尾奏", "渐弱收尾"),
}

# Each group is one beat. B = root/slash bass, digits = string, P/H = pinch
# two/three treble strings, m = muted bass, d/D/u = low/full downstroke or
# treble upstroke, x = slap, a = rolled chord. A dash continues the sound.
SINGABLE_TEMPLATES = (
    Pattern("held", "长音抓弦", "pick", "B--- ---- P--- ----", "sustained_ballad"),
    Pattern("bass_chuck", "根音抓弦", "pick", "B--- H--- B--- H---"),
    Pattern("gentle", "稳拍分解", "pick", "B--- 3-2- P--- 3-2-"),
    Pattern("flow", "八分分解", "pick", "B-3- 2-3- 1-3- 2-3-"),
    Pattern("fine", "十六分分解", "pick", "B-43 2-32 1-32 3-2-", "sixteenth_flow"),
    Pattern("slap_pick", "拍弦切音分解", "pick", "B--3 x-P- B-3- x-P-", "percussive_chill"),
    Pattern("muted", "闷音八分推进", "pick", "m-m- P-m- m-m- P-m-", "palm_mute_drive"),
    Pattern("folk", "民谣切分扫弦", "strum", "d--- D-u- --u- D-u-", "folk"),
    Pattern("folk_hold", "民谣切分长扫", "strum", "d--- D-u- --u- D---", "folk"),
    Pattern("slap", "切音民谣扫弦", "strum", "d--- x-u- --u- x-u-", "percussive_chill"),
    Pattern("straight", "对拍扫弦", "strum", "d--- D-u- d--- D-u-", "straight"),
    Pattern("backbeat", "中间两拍加花", "strum", "d--- D-u- d-u- D---"),
    Pattern("drive", "四分推进扫弦", "strum", "d--- D--- d--- D-u-", "drive"),
    Pattern("quarter", "四分下扫", "strum", "d--- D--- d--- D---"),
    Pattern("half", "二分长扫", "strum", "d--- ---- D--- ----"),
    Pattern("slow_return", "长扫回挑", "strum", "d--- ---- D--- u---"),
    Pattern("slow_drive", "长扫推进", "strum", "d--- ---- D--- D-u-"),
    Pattern("pairs", "双下扫延音", "strum", "d-D- ---- d-D- ----"),
    Pattern("eighth", "八分上下扫", "strum", "d-u- D-u- d-u- D-u-"),
    Pattern("sixteenths", "十六分回扫", "strum", "d--- D-Du d--- D-Du", "sixteenth_flow"),
    Pattern("driving_return", "连续下扫加回挑", "strum", "d-D- D-Du d-D- D-Du", "sixteenth_flow"),
    Pattern("syncopated", "十六分切分扫弦", "strum", "d--u --D- d--u --D-", "sixteenth_flow"),
    Pattern("shuffle", "后半拍加花", "strum", "d--- D--u duD- D-Du", "sixteenth_flow"),
    Pattern("funk", "十六分交替扫弦", "strum", "d-Du -uD- du-u D-Du", "sixteenth_flow"),
    Pattern("waltz", "三拍抓弦", "pick", "B--- H--- P---"),
    Pattern("waltz_flow", "三拍分解", "pick", "B-3- 2-1- 2-3-"),
    Pattern("waltz_down", "三拍下扫", "strum", "d--- D--- D---", "drive"),
    Pattern("waltz_strum", "三拍上下扫", "strum", "d--- D-u- D-u-", "straight"),
    Pattern("waltz_eighth", "三拍八分扫弦", "strum", "d-u- D-u- D-u-"),
    Pattern("waltz_slap", "三拍切音扫弦", "strum", "d--- x-u- D-u-", "percussive_chill"),
    Pattern("bridge", "2/4 过渡拍", "fill", "B--- 3-2-"),
)
BUILD_UP = {
    16: Pattern("build", "副歌前过门", "fill", "B-3- 2-3- d--- D-u-"),
    12: Pattern("build_3", "三拍过门", "fill", "B--- P--- D-u-"),
}
ENTRY_CUE = {
    16: Pattern("entry", "进唱提示", "fill", "B--- 3-2- a--- ----"),
    12: Pattern("entry_3", "三拍进唱提示", "fill", "B--- 3-2- a---"),
}


def count_hand_shifts(groups: Iterable[Iterable[int]]) -> int:
    """Minimum shifts between four-fret hand positions. Open strings do not move the hand."""
    low, high = 1, float("inf")
    shifts = 0
    for group in groups:
        frets = [f for f in group if f > 0]
        if not frets:
            continue
        right = min(frets)
        left = min(right, max(1, max(frets) - 3))
        if left > high or right < low:
            shifts += 1
            low, high = left, right
        else:
            low, high = max(low, left), min(high, right)
    return shifts


def get_chord_voicing(ch_name: str) -> tuple[int, dict[int, int]] | None:
    """优先采用常用按法。挂留与半减七和弦平移同类指法，避免引入不属于目标和弦的音。"""
    if not ch_name or ch_name in ("N", "-"):
        return None
    if ch_name in CHORD_VOICINGS:
        return CHORD_VOICINGS[ch_name]
    base = ch_name.split("/", 1)[0]
    if base in CHORD_VOICINGS:
        return CHORD_VOICINGS[base]
    for p_name in sorted(PITCH_NAMES, key=len, reverse=True):
        if base.startswith(p_name):
            rest = base[len(p_name) :]
            if rest in ("sus2", "sus4", "m7b5"):
                root = PITCH_NAMES.index(p_name)
                for shift in range(1, 5):
                    source = CHORD_VOICINGS.get(PITCH_NAMES[(root - shift) % 12] + rest)
                    if source:
                        bass, grip = source
                        return bass, {s: f + shift for s, f in grip.items()}
            # Other extensions such as add9 can safely omit the colour tone.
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


def _concert_key(root: int, mode: str, chords: list[dict]) -> tuple[int, str]:
    """Check fifth ambiguity against the progression independently of fingering difficulty."""
    if len({c["root"] for c in chords}) < 3:
        return root, mode
    # A recurring dominant resolution at the end is useful for relative
    # major/minor pairs which share almost the same pitch-class histogram.
    last = chords[-1]
    if last["quality"] == "min":
        tonic = last["root"]
        resolutions = sum(
            b["root"] == tonic and b["quality"] == "min" and (a["root"] - tonic) % 12 == 7
            for a, b in zip(chords, chords[1:])
        )
        if resolutions >= 2 and (chords[-2]["root"] - tonic) % 12 == 7:
            return tonic, "minor"

    # Only correct to a neighbouring key if it accounts for more of the
    # actual chords and its tonic is present. Preserve the estimate on ties.
    major, minor = ({0, 5, 7}, {2, 4, 9}) if mode == "major" else ({3, 7, 8, 10}, {0, 5, 7})

    def support(candidate: int) -> float:
        return sum(
            c["end_beat"] - c["start_beat"] for c in chords
            if (c["root"] - candidate) % 12 in (minor if c["quality"].startswith("min") else major)
        )

    total = sum(c["end_beat"] - c["start_beat"] for c in chords)
    fifth = max(((root + 5) % 12, (root + 7) % 12), key=support)
    if fifth in (chords[0]["root"], last["root"]) and support(fifth) > support(root) + 0.10 * total:
        return fifth, mode
    return root, mode


def choose_capo(
    key_root: int,
    key_mode: str,
    max_capo: int = 7,
    chords: list[dict] | None = None,
    bass_headroom: list[int] | None = None,
    prefer_stable: bool = False,
) -> dict:
    """兼顾实际低音、整曲和弦的按弦难度和变调夹高度，指法调必须还原到原调。"""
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

    key_root, key_mode = _concert_key(key_root, key_mode, primary_chords)
    total_beats = sum(max(1.0, float(c["end_beat"]) - float(c["start_beat"])) for c in primary_chords)
    shape_table = FRIENDLY_MAJOR_SHAPES if key_mode == "major" else FRIENDLY_MINOR_SHAPES
    shape_cost = {root: cost for root, _, cost in shape_table}
    best_plan = None
    best_total_cost = float("inf")
    for capo in range(max_capo + 1):
        grip_cost_sum = 0.0
        grips = []
        for c in primary_chords:
            duration = max(1.0, float(c["end_beat"]) - float(c["start_beat"]))
            name = transpose_chord_name(int(c["root"]), str(c["quality"]), capo, c.get("bass"))
            grip_cost_sum += duration * _chord_grip_difficulty(name)
            if prefer_stable and (voicing := get_chord_voicing(name)):
                grips.append(voicing[1].values())

        # Raising the capo past a recorded bass note forces it up an
        # octave. Give recurring low notes more weight than an outlier.
        lost_bass = 0.0
        if bass_headroom:
            lost_bass = sum(n < capo for n in bass_headroom) / max(16, len(bass_headroom))
        shape_root = (key_root - capo) % 12
        total_cost = (
            2.1 * grip_cost_sum / total_beats + shape_cost.get(shape_root, 1.65)
            + capo * 0.14 + min(1.2, 7 * lost_bass)
            + 0.8 * count_hand_shifts(grips) / max(1, len(grips) - 1)
        )
        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_plan = {
                "capo": capo,
                "shape_root": shape_root,
                "shape_key": PITCH_NAMES[shape_root] + ("m" if key_mode == "minor" else ""),
                "original_key": f"{PITCH_NAMES[key_root]} {key_mode}",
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
    if mode in ("ARRANGE", "LEAD") and rel_pitches:
        best_score = -1e9
        for shift in (0, 12, -12, 24, -24):
            in_upper_melody = sum(1 for p in rel_pitches if 57 <= (p + shift) <= min(75, max_midi))
            in_playable = sum(1 for p in rel_pitches if 52 <= (p + shift) <= max_midi)
            too_high = sum(1 for p in rel_pitches if (p + shift) > max_midi)
            score = in_upper_melody * 2.5 + in_playable * 1.0 - too_high * 1.6 - abs(shift) * 0.01
            if score > best_score:
                best_score = score
                global_shift = shift

    melody_floor = max(min_midi, 52) if mode in ("ARRANGE", "LEAD") else min_midi
    if melody_floor > max_midi:
        melody_floor = min_midi

    # 按唱词换气间隔 (>= 0.70s) 划分乐句，同一乐句尽量采用统一的局部八度偏移以维持旋律起伏方向
    phrases: list[list[dict]] = []
    for n in notes:
        if (
            phrases
            and mode in ("ARRANGE", "LEAD")
            and (float(n.get("onset_s", 0.0)) - float(phrases[-1][-1].get("offset_s", 0.0))) < 0.70
        ):
            phrases[-1].append(n)
        else:
            phrases.append([n])

    adapted: list[dict] = []
    for phrase in phrases:
        phrase_shift = global_shift
        if mode in ("ARRANGE", "LEAD") and len(phrase) >= 2:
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
    ticks_per_beat: int = 4,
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
        if shape := grp.get("shape"):
            # Prefer the chord grip already under the hand, without replacing
            # a clear passing note or a different inversion with a chord tone.
            cands = [
                (cost + 1.6 * sum(shape.get(s) != f for s, f in combo), pos, combo)
                for cost, pos, combo in cands
            ]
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
            pluck = grp["notes"][0].get("pluck", {})
            if pluck.get("detached") or pluck.get("palm_mute"):
                for p in pos_dicts:
                    p["let_ring"] = False
                    if pluck.get("palm_mute"):
                        p["palm_mute"] = True
            if len(pos_dicts) >= 3:
                ev["brush_type"] = pluck.get("direction") or "bd"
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
                and cur_ev["dur_ticks"] <= ticks_per_beat // 2
                and not chord_groups[i + 1]["notes"][0].get("pluck")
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
        if default_beats_per_bar == 4 and raw_gap == 2 * base_ticks_per_beat:
            dur_t, ts_pair = raw_gap, [2, 4]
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
    return max(0, bisect_right(bar_specs, tick, key=itemgetter("start_tick")) - 1)


def _mark_tempo_changes(
    specs: list[dict], beats: np.ndarray, pickup: float, ticks_per_beat: int, bpm: float,
) -> None:
    """Fit playback tempo at bar lines. Ignore timing jitter within a phrase."""
    if bpm <= 0 or len(specs) < 4:
        return
    ticks = [s["start_tick"] for s in specs] + [specs[-1]["end_tick"]]
    indices = np.array(ticks) // ticks_per_beat - int(pickup)
    bars = np.flatnonzero((indices >= 0) & (indices < len(beats)))
    if len(bars) < 5:
        return
    x = indices[bars]
    y = beats[x]
    # Keep a single marking for steady recordings. For a performance that
    # speeds up or slows down, split at the largest accumulated timing error.
    if np.max(np.abs((y - y[0]) - (x - x[0]) * 60 / bpm)) < 0.12:
        return
    pending = [(0, len(x) - 1)]
    while pending:
        left, right = pending.pop()
        period = (y[right] - y[left]) / (x[right] - x[left])
        if not 0.25 <= period <= 2.0:
            continue
        if right - left >= 4:
            candidates = np.arange(left + 2, right - 1)
            error = np.abs(y[candidates] - y[left] - period * (x[candidates] - x[left]))
            peak = int(np.argmax(error))
            if error[peak] > 0.12:
                cut = int(candidates[peak])
                pending.extend([(left, cut), (cut, right)])
                continue
        specs[int(bars[left]) if left else 0]["tempo"] = round(60 / period, 2)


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


def _bar_chords(chords: list[dict], start: int, end: int) -> Iterator[dict]:
    """Visit only spans intersecting this bar in the sorted chord timeline."""
    index = bisect_right(chords, start, key=itemgetter("end_tick"))
    while index < len(chords) and chords[index]["start_tick"] < end:
        yield chords[index]
        index += 1


def _bar_chord_segments(
    shaped_chords: list[dict], b_start: int, b_end: int, *, min_ticks: int = 2,
) -> list[tuple[int, int, str]]:
    segs: list[tuple[int, int, str]] = []
    for ch in _bar_chords(shaped_chords, b_start, b_end):
        ov_s = max(b_start, int(ch["start_tick"]))
        ov_e = min(b_end, int(ch["end_tick"]))
        if ov_e - ov_s >= min_ticks and get_chord_voicing(ch["name"]) is not None:
            if segs and segs[-1][2] == ch["name"] and ov_s <= segs[-1][1]:
                segs[-1] = (segs[-1][0], ov_e, ch["name"])
            else:
                segs.append((ov_s, ov_e, ch["name"]))
    # Missing chord intervals are rests, including the space before a pickup.
    return segs


def _triplet_bars(attacks: list[dict], specs: list[dict], pickup: float, hint: bool) -> set[int]:
    """Only use thirds where measured offbeats fit them better than sixteenths."""
    starts = np.array([sp["start_tick"] for sp in specs])
    offbeats: dict[int, list[float]] = {}
    for onset in sorted({hit["onset_beat"] for hit in attacks}):
        pos = onset + pickup
        phase = pos % 1
        if 0.11 < phase < 0.89:
            bar = int(np.searchsorted(starts, 4 * pos, side="right")) - 1
            offbeats.setdefault(bar, []).append(phase)
    result = set()
    for bar, phases in offbeats.items():
        if len(phases) < 2:
            continue
        points = np.asarray(phases)
        even = np.abs(points - np.round(points * 4) / 4)
        thirds = np.abs(points - np.round(points * 3) / 3)
        if np.mean(thirds) < np.mean(even) * (1.0 if hint else 0.55) and np.median(thirds) < 0.07:
            result.add(bar)
    return result


def _adapt_keyboard_hit(pitches: list[int], voicing: tuple[int, dict], capo: int, anchor: bool) -> list[dict]:
    """Translate keyboard notes to distinct strings of the current chord grip."""
    bass, shape = voicing
    targets = sorted(p - capo for p in pitches)
    if len(targets) > 3:
        region = "treble" if targets[0] >= 55 and not anchor else "full"
        return _strum_positions(shape, bass, region)

    # Move the group by whole octaves if necessary. A high keyboard dyad
    # should stay a dyad, with its interval intact whenever the grip permits.
    strings = sorted(shape, reverse=True)
    size = min(len(strings), len(targets))

    def distance(group: tuple[int, ...]) -> float:
        played = [STANDARD_STRING_MIDI[s] + shape[s] for s in group]
        return min(
            sum(abs(p - target - shift) for p, target in zip(played, targets)) + 0.15 * abs(shift)
            for shift in (-24, -12, 0, 12)
        )

    chosen = min(itertools.combinations(strings, size), key=distance)
    positions = [{"string": s, "fret": shape[s]} for s in reversed(chosen)]
    if anchor and size == 1 and chosen[0] < bass and targets[0] >= 55:
        positions.append({"string": bass, "fret": shape[bass]})
    return positions


def _accompaniment_bars(
    groove: dict, chords: list[dict], specs: list[dict], pickup: float, capo: int, cfg: dict,
    triplet_hint: bool, beat_energy: list[float] | None = None,
) -> tuple[dict[int, list[dict]], int]:
    """Quantize measured accompaniment. A missing bar requests the usual practice pattern."""
    attacks = groove.get("attacks") or []
    pulses = groove.get("pulses") or []
    if not (attacks or pulses) or not cfg.get("follow_accompaniment", True):
        return {}, 1
    triplets = _triplet_bars(attacks, specs, pickup, triplet_hint)
    # 12 ticks per beat is the smallest grid accommodating thirds AND quarters.
    scale = 3 if triplets else 1
    starts = np.array([sp["start_tick"] for sp in specs])
    hits: dict[int, dict] = {}
    for hit in attacks:
        pos = hit["onset_beat"] + pickup
        bar = int(np.searchsorted(starts, 4 * pos, side="right")) - 1
        division = 3 if bar in triplets else 4
        tick = round(pos * division) * (4 * scale // division)
        if not 0 <= tick < specs[-1]["end_tick"] * scale:
            continue
        # Multiple transients of one brush can fall in the same subdivision.
        if tick not in hits or hit["strength"] > hits[tick]["strength"]:
            hits[tick] = hit

    # Keep the measured pitches and note durations in follow mode. A nearby
    # spectral observation can refine a brush but cannot add a new event.
    for stroke in groove.get("strums") or []:
        tick = round((stroke["onset_beat"] + pickup) * 4) * scale
        hit = hits.get(tick)
        if (hit and hit.get("source", groove.get("primary_source")) == "guitar"
                and len(hit["pitches"]) >= 3 and abs(hit["onset_beat"] - stroke["onset_beat"]) < 0.1):
            hits[tick] = {**hit, "centroid_delta": stroke.get("centroid_delta", 0),
                          "direction": stroke.get("direction") or hit.get("direction")}

    # Backing pulses carry no pitch information. Use them only in sparse
    # bars and never displace an identified note with a chord tone.
    support = {}
    for hit in pulses:
        tick = round((hit["onset_beat"] + pickup) * 4 * scale)
        if tick not in support or hit["strength"] > support[tick]["strength"]:
            support[tick] = hit

    groups, guitar_events = [], []
    max_fret = int(cfg.get("max_fret", 12))
    low, high = min(cfg["tuning_midi"]), max(cfg["tuning_midi"]) + max_fret
    bars: dict[int, list[dict]] = {}
    carry = None
    for sp in specs:
        idx = sp["bar_idx"]
        b0, b1 = sp["start_tick"], sp["end_tick"]
        stride = 4 if idx in triplets else scale
        candidates = [t for t in range(b0 * scale, b1 * scale, stride) if t in hits]
        ticks = [t for t in candidates if hits[t]["pitches"] or hits[t].get("dead")]
        segments = _bar_chord_segments(chords, b0, b1)
        if support and segments and idx not in triplets and len(ticks) < (b1 - b0) // 4:
            extra = [t for t in range(b0 * scale, b1 * scale, 2 * scale) if t in support and t not in ticks]
            if len(extra) >= 2:
                hits.update((t, support[t]) for t in extra)
                ticks = sorted(ticks + extra)
        if len(ticks) * 2 < len(candidates):
            carry = None
            continue

        # Continue a held chord without striking it again at a bar line.
        # The exporter splits a spanning event into tied notes.
        if carry and segments and segments[0][0] == b0 and segments[0][2] == carry[0]:
            name, event, release = carry
            end = min(segments[0][1] * scale, ticks[0] if ticks else b1 * scale, round(release / stride) * stride)
            if end > b0 * scale:
                event["dur_ticks"] = end - event["start_tick"]
                bars[idx] = []
                if end == b1 * scale:
                    continue
        carry = None
        if not ticks:
            first = int(b0 / 4 - pickup)
            last = int(b1 / 4 - pickup)
            if beat_energy and 0 <= first < last <= len(beat_energy) and max(beat_energy[first:last]) < 0.025:
                bars[idx] = []
            continue

        sixteenths = any(t % (2 * stride) for t in ticks)
        for t, next_t in zip(ticks, ticks[1:] + [b1 * scale]):
            hit = hits[t]
            source = hit.get("source", groove.get("primary_source"))
            segment = next((seg for seg in segments if seg[0] * scale <= t < seg[1] * scale), None)
            if not segment and (source != "guitar" or hit.get("pulse")):
                continue
            start, stop, name = segment or (b0, b1, "")
            voicing = get_chord_voicing(name)
            release = (hit["end_beat"] + pickup) * 4 * scale
            end = min(next_t, stop * scale, max(t + stride, round(release / stride) * stride))
            muted = hit.get("dead") or hit.get("palm_mute")
            if muted:
                end = min(end, t + stride)
            event = {
                "start_tick": t, "dur_ticks": end - t,
                "dynamics": _velocity_to_dynamics(hit["strength"]),
            }
            if not muted and end == b1 * scale and release > end:
                carry = (name, event, release)
            pitches = hit["pitches"]
            if hit.get("dead"):
                event["positions"] = _slap_mute_positions()
            elif hit.get("pulse"):
                bass, shape = voicing
                target = (bass, 3, 2, 3, 1, 3, 2, 3)[(t - start * scale) // (2 * scale) % 8]
                string = min(shape, key=lambda s: abs(s - target))
                event["positions"] = [{"string": string, "fret": shape[string]}]
            elif source == "guitar":
                # Keep actual inversions and passing notes. Fold only those
                # beyond the playable range, then optimize the fingering.
                notes = []
                for rank, pitch in enumerate(pitches):
                    p = pitch - capo
                    while p < low:
                        p += 12
                    while p > high:
                        p -= 12
                    notes.append({"rel_pitch": p, "velocity": 1.0 - rank * 0.1})
                groups.append({**event, "notes": notes, "shape": voicing[1] if voicing else None})
                guitar_events.append(event)
            else:
                event["positions"] = _adapt_keyboard_hit(pitches, voicing, capo, t == start * scale)
            step = t // stride
            upstroke = step % 3 == 2 if stride == 4 else (step if sixteenths else step // 2) % 2
            event["brush_type"] = brush_direction(hit, bool(upstroke), t % (4 * scale) == 0)
            event["ring"] = not muted and end == next_t and stop == b1
            bars.setdefault(idx, []).append(event)

    for event, fingering in zip(guitar_events, assign_fingerings_dp(groups, cfg)):
        event["positions"] = fingering["positions"]
    for events in bars.values():
        for event in events:
            hit = hits[event["start_tick"]]
            ring = event.pop("ring")
            for p in event["positions"]:
                p["let_ring"] = ring
                if hit.get("palm_mute"):
                    p["palm_mute"] = True
            if len(event["positions"]) >= 3 and not hit.get("dead"):
                event["brush_ticks"] = 54 if event["brush_type"] == "bu" else 76
            else:
                del event["brush_type"]
    return bars, scale


def _infer_macro_arrangement(
    groove: dict,
    sections: list[str],
    specs: list[dict],
    pickup: float,
    beat_energy: list[float] | None,
    base_style: str,
    bpm: float,
    modulation: int | None = None,
) -> dict:
    """先识别全曲风格与真正静音的小节，再逐乐句选型，每段副歌独立判断是否扫弦。"""
    attacks = groove.get("attacks") or []
    inferred_style = base_style or "default"

    if inferred_style == "default" and attacks:
        total = len(attacks)
        dead_cnt = sum(1 for h in attacks if h.get("dead"))
        pm_cnt = sum(1 for h in attacks if h.get("palm_mute"))
        if dead_cnt >= 2 and dead_cnt / total >= 0.15:
            inferred_style = "percussive_chill"
        elif pm_cnt >= 3 and pm_cnt / total >= 0.25:
            inferred_style = "palm_mute_drive"
        elif bpm < 92.0 and total >= 8:
            onsets = [float(h["onset_beat"]) for h in attacks]
            span_beats = max(onsets) - min(onsets) + 1
            density = total / span_beats
            sixteenth_hits = sum(abs((t * 4) % 2 - 1.0) < 0.25 for t in onsets)
            if density >= 2.4 and sixteenth_hits / total >= 0.20:
                inferred_style = "sixteenth_flow"

    silent_bars: set[int] = set()
    if beat_energy:
        for sp in specs:
            idx = int(sp["bar_idx"])
            b0 = max(0, round(sp["start_tick"] / 4 - pickup))
            b1 = int(round(sp["end_tick"] / 4 - pickup))
            if 0 <= b0 < b1 <= len(beat_energy) and max(beat_energy[b0:b1]) < 0.008:
                silent_bars.add(idx)

    patterns = picking = None
    phrases = []
    if all(sp["end_tick"] - sp["start_tick"] in (8, 12, 16) for sp in specs):
        patterns, picking, phrases = _plan_singable(
            groove, sections, specs, pickup, silent_bars, modulation, bpm, inferred_style,
        )
    return {
        "groove_style": inferred_style,
        "silent_bars": silent_bars,
        "patterns": patterns,
        "picking": picking,
        "phrases": phrases,
    }


def _tempo_tier(bpm: float) -> str:
    if bpm >= 106.0:
        return "upbeat"
    if bpm >= 86.0:
        return "mid"
    return "ballad"


def _plan_singable(
    groove: dict, sections: list[str], specs: list[dict], pickup: float, silent: set[int],
    modulation: int | None, bpm: float, style: str,
) -> tuple[list[Pattern], list[Pattern], list[dict]]:
    """Both practice tracks share the same phrase boundaries and observations."""
    phrases = measure_phrases(groove, sections, specs, pickup, silent, modulation)
    main = choose_patterns(phrases, SINGABLE_TEMPLATES, bpm, style, finger_only=False)
    finger = choose_patterns(phrases, SINGABLE_TEMPLATES, bpm, style, finger_only=True)
    primary, picking, summary = [], [], []
    for phrase, pattern, alternative in zip(phrases, main, finger, strict=True):
        size = phrase.stop - phrase.start
        primary.extend([pattern] * size)
        picking.extend([alternative] * size)
        summary.append({
            "start_bar": phrase.start + 1, "end_bar": phrase.stop, "section": phrase.section,
            "pattern": pattern.name, "finger_pattern": alternative.name,
            "density": round(phrase.density, 3),
            "voicing_intensity": round(phrase.voicing_intensity, 3),
            "rest_ratio": round(phrase.rest_ratio, 3),
        })
    # A fill is a marked exception to the loop, never a new figure selected
    # in response to an isolated energy peak.
    for b, (section, following) in enumerate(zip(sections, sections[1:])):
        width = len(primary[b].grid)
        if b in silent or b + 1 in silent or width not in BUILD_UP:
            continue
        if (section == "VERSE" and following == "CHORUS" and primary[b + 1].kind == "strum"
                and primary[b].kind == "pick"):
            primary[b] = BUILD_UP[width]
        elif section in ("INTRO", "INTERLUDE") and following in ("VERSE", "CHORUS") and primary[b].kind == "pick":
            primary[b] = ENTRY_CUE[width]
    return primary, picking, summary


def _pattern_tip(pattern: Pattern) -> str:
    symbols = {"B": "低", "m": "闷", "P": "抓12", "H": "抓123", "d": "↓", "D": "↓", "u": "↑",
               "x": "✕", "a": "琶", "-": "·"}
    step = 1 if any(t % 2 for t in pattern.steps) else 2
    beats = [
        "".join(symbols.get(c, c) for c in pattern.grid[i:i + 4:step])
        for i in range(0, len(pattern.grid), 4)
    ]
    return f"{pattern.label}（{'十六' if step == 1 else '八'}分） " + "  ".join(beats)


def _render_pattern(
    pattern: Pattern, bar_start: int, segs: list[tuple[int, int, str]],
) -> list[dict]:
    """Keep the right hand on the bar grid, even across half-bar chord changes."""
    events = []
    for i, (start, end, name) in enumerate(segs):
        voicing = get_chord_voicing(name)
        if not voicing:
            continue
        bass, shape = voicing
        ring = i == len(segs) - 1
        # A change during an air stroke needs a quiet new bass, not a
        # restart of the strum pattern or a tied note from the old chord.
        ticks = [start] + [bar_start + t for t in pattern.steps if start < bar_start + t < end]
        for tick, stop in zip(ticks, ticks[1:] + [end]):
            rel = tick - bar_start
            action = pattern.grid[rel]
            brush = None
            duration = 0
            if action == "x":
                positions = _slap_mute_positions()
            elif action in "dDua":
                region = {"d": "bass", "u": "treble"}.get(action, "full")
                positions = _strum_positions(shape, bass, region, ring)
                brush = {"u": "bu", "a": "ad"}.get(action, "bd")
                duration = {"u": 54, "a": 210, "d": 72, "D": 84}[action]
            else:
                if action in "PH":
                    strings = sorted(shape)[:2 if action == "P" else 3]
                elif action.isdigit() and tick != start:
                    strings = [min(shape, key=lambda s: abs(s - int(action)))]
                else:
                    strings = [bass]
                positions = [{"string": s, "fret": shape[s], "let_ring": ring} for s in strings]
                if action == "m":
                    positions[0].update(palm_mute=True, let_ring=False)
            dynamics = "mf" if rel % 4 == 0 else "mp"
            if action == "-":
                dynamics = "mp"
            elif rel == 0 and pattern.kind == "strum":
                dynamics = "f"
            events.append({
                "start_tick": tick, "dur_ticks": stop - tick, "positions": positions,
                "brush_type": brush, "brush_ticks": duration, "dynamics": dynamics,
            })
    return events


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
    # 若前奏第一个旋律音晚于小节首拍，先在小节开头铺一个和弦低音锚点，避免莫名其妙的开头休止
    if ordered:
        first_st = max(b_start, int(ordered[0]["start_tick"]))
        if first_st > b_start:
            ch_head = _chord_at_tick(
                [{"start_tick": s0, "end_tick": s1, "name": cn} for s0, s1, cn in segs],
                b_start,
            ) or (segs[0][2] if segs else "")
            voicing_head = get_chord_voicing(ch_head)
            if voicing_head is not None:
                bass_s, shape = voicing_head
                riff_evs.append(
                    {
                        "start_tick": b_start,
                        "dur_ticks": first_st - b_start,
                        "positions": [{"string": bass_s, "fret": shape[bass_s], "let_ring": len(segs) == 1}],
                        "dynamics": "mp",
                        "brush_type": None,
                        "brush_ticks": 0,
                    }
                )

    for idx, ev in enumerate(ordered):
        st = max(b_start, int(ev["start_tick"]))
        nxt_st = int(ordered[idx + 1]["start_tick"]) if (idx + 1 < len(ordered)) else b_end
        slot_end = min(nxt_st, b_end)
        dur = max(1, min(int(ev["dur_ticks"]), slot_end - st))
        gap_after = slot_end - (st + dur)
        # 短空隙 (< 4 ticks) 直接自然延音衔接，避免碎休止符；>= 4 ticks 用分解内音填充保持律动
        if 0 < gap_after < 4:
            dur = slot_end - st
            gap_after = 0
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

        # 若前奏长音留白 >= 4 ticks，在旋律音下方轻补分解和弦内音维持前奏律动不断层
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
        elif groove_style == "sixteenth_flow" and tempo_tier == "ballad":
            # 慢歌密集 16 分细腻原声分解（根 - 4 - 3 - 2 - 1 - 2 - 3 - 2 ...）
            s_mid = 4 if (4 in shape and bass_s > 4) else 3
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
                (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(2)], "mp" if walk else "p", 0),
            ]
        elif groove_style == "sustained_ballad" and style == "breathe":
            # 钢琴/弦乐留白抒情歌开篇：温暖二分琶音留白呼吸
            seq = [
                (0, 6, sorted({p["string"]: p for p in [note_on(bass_s), note_on(3), note_on(2)]}.values(), key=lambda x: x["string"]), "mp", 180),
                (6, 2, [note_on(3)], "p", 0),
                (8, 6, pinch_12, "mp", 0),
                (14, 2, [{"string": walk[0], "fret": walk[1], "let_ring": allow_let_ring}] if walk else [note_on(3)], "p", 0),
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
        if tempo_tier == "upbeat":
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
) -> list[dict]:
    """根据曲速档位与原曲切音特征生成物理扫弦时值（960 TPQN 尺度：bd 72~88 / bu 52~64）自然真实的副歌民谣扫弦。"""
    voicing = get_chord_voicing(ch_name)
    if voicing is None:
        return []
    bass_s, shape = voicing
    bass_pos = _strum_positions(shape, bass_s, "bass", allow_let_ring)
    full_pos = _strum_positions(shape, bass_s, "full", allow_let_ring)
    treb_pos = _strum_positions(shape, bass_s, "treble", allow_let_ring)

    if dur == 16:
        if groove_style == "percussive_chill":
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
        if tempo_tier == "upbeat":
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


def _singable_chords(
    chords: list[dict], specs: list[dict], silent: set[int], pickup_tick: int,
) -> list[dict]:
    """Give the chart, both practice tracks and the exporter the same continuous chord spans."""
    result = []
    index = 0
    for b, sp in enumerate(specs):
        if b in silent:
            continue
        tick = max(pickup_tick, sp["start_tick"])
        while tick < sp["end_tick"]:
            while index + 1 < len(chords) and chords[index + 1]["start_tick"] <= tick:
                index += 1
            end = sp["end_tick"]
            if index + 1 < len(chords):
                end = min(end, chords[index + 1]["start_tick"])
            chord = chords[index]
            if result and result[-1]["end_tick"] == tick and result[-1]["name"] == chord["name"]:
                result[-1]["end_tick"] = end
            else:
                result.append({**chord, "start_tick": tick, "end_tick": end})
            tick = end
    return result


def _fill_bar_chord_gaps(
    segs: list[tuple[int, int, str]],
    b_start: int,
    b_end: int,
    fallback_chord: str | None,
) -> list[tuple[int, int, str]]:
    """补齐弹唱小节内的和弦空隙，避免因为短暂识别空档产生莫名其妙的休止符。"""
    if not segs:
        if fallback_chord and get_chord_voicing(fallback_chord) is not None:
            return [(b_start, b_end, fallback_chord)]
        return []
    filled: list[tuple[int, int, str]] = []
    for s0, s1, cn in segs:
        if not filled:
            filled.append((b_start, s1, cn))
        else:
            prev0, prev1, prev_cn = filled[-1]
            if s0 > prev1:
                filled[-1] = (prev0, s0, prev_cn)
            filled.append((s0, s1, cn))
    last0, last1, last_cn = filled[-1]
    if last1 < b_end:
        filled[-1] = (last0, b_end, last_cn)
    return filled


def _smooth_accompaniment_continuity(
    events: list[dict],
    specs: list[dict],
    silent_bars: set[int] | None = None,
    source_indices: set[int] | None = None,
) -> None:
    """将同一伴奏小节内的微小空隙自然延音填满，保持连贯的弹唱律动。"""
    if not events:
        return
    skip = (silent_bars or set()) | (source_indices or set())
    by_bar: dict[int, list[dict]] = {}
    for ev in events:
        b_idx = _bar_index_for_tick(specs, int(ev["start_tick"]))
        if 0 <= b_idx < len(specs) and b_idx not in skip:
            by_bar.setdefault(b_idx, []).append(ev)
    for b_idx, bar_evs in by_bar.items():
        bar_evs.sort(key=lambda e: int(e["start_tick"]))
        b_end = int(specs[b_idx]["end_tick"])
        for i, ev in enumerate(bar_evs):
            st = int(ev["start_tick"])
            target_end = int(bar_evs[i + 1]["start_tick"]) if i + 1 < len(bar_evs) else b_end
            cur_end = st + int(ev["dur_ticks"])
            if cur_end < target_end and (i + 1 < len(bar_evs) or (target_end - cur_end) <= 4):
                ev["dur_ticks"] = target_end - st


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
    source_indices: set[int] | None = None,
    silent_bars: set[int] | None = None,
    patterns: list[Pattern] | None = None,
    pickup_tick: int = 0,
    chart: list[dict] | None = None,
) -> tuple[list[dict], dict[int, tuple[str, str]]]:
    """构建贴合原曲前奏 Riff 与伴奏织体律动的【吉他弹唱谱】。"""
    tier = _tempo_tier(bpm)
    specs = bar_specs or [
        {"bar_idx": i, "start_tick": i * ticks_per_bar, "end_tick": (i + 1) * ticks_per_bar, "dur_ticks": ticks_per_bar}
        for i in range(num_bars)
    ]
    events: list[dict] = []
    section_markers: dict[int, tuple[str, str]] = {}

    # 按小节归组完整的前奏/间奏器乐 Riff 事件（当某前奏/间奏小节识别出 >= 2 个引子音符时，完整保留原曲旋律记忆点！）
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
    last_seen_chord: str | None = None

    for b in range(num_bars):
        grid_start = specs[b]["start_tick"]
        b_start = max(grid_start, pickup_tick)
        b_end = specs[b]["end_tick"]
        bar_dur = b_end - b_start
        sec = sections[b] if b < len(sections) else "VERSE"

        if sec != prev_sec:
            sec_local_idx = 0
            if sec == "VERSE":
                is_current_first_verse = not first_verse_seen
                first_verse_seen = True
            if num_bars >= 4:
                if patterns and sec in ("VERSE", "CHORUS"):
                    label = patterns[b].label
                    if sec == "CHORUS" and patterns[b].kind == "strum":
                        label = "民谣扫弦"
                    section_markers[b] = (SECTION_LABELS_CN[sec][0], label)
                elif sec == "CHORUS" and not allow_strum:
                    section_markers[b] = ("副歌", "饱满分解推进")
                elif sec == "VERSE":
                    if groove_style == "percussive_chill":
                        sub_txt = "民谣拍弦切音分解"
                    elif groove_style == "palm_mute_drive":
                        sub_txt = "闷音八分律动"
                    elif groove_style == "sixteenth_flow" and tier == "ballad":
                        sub_txt = "16分细腻原声分解"
                    elif tier == "upbeat":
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

        if modulation_bar is not None and b == modulation_bar and modulation_semitones > 0:
            section_markers[b] = ("转调副歌", f"原曲升 {modulation_semitones} 半音")

        if source_indices and b in source_indices:
            if b in section_markers and b != modulation_bar:
                section_markers[b] = (section_markers[b][0], "跟随原曲伴奏")
            continue

        if silent_bars and b in silent_bars:
            if b in section_markers and b != modulation_bar:
                section_markers[b] = (section_markers[b][0], "留白休止")
            continue

        if chart is not None and patterns:
            chart[b].update(pattern_id=patterns[b].name, pattern_cn=patterns[b].label,
                            pattern_kind=patterns[b].kind)

        # A chord may extend a single sixteenth past a barline. Retain
        # that sound on both arranged tracks when the next grip starts late.
        segs = _bar_chord_segments(shaped_chords, b_start, b_end, min_ticks=1 if patterns else 2)
        # 在弹唱/编配模式下，用相邻或上一小节和弦无缝补齐小节内空隙，避免无意义休止符
        if not source_indices and not patterns:
            segs = _fill_bar_chord_gaps(segs, b_start, b_end, last_seen_chord)
        if not segs:
            continue
        last_seen_chord = segs[-1][2]

        # 小节内包含多个不同和弦时关闭跨拍持续 Let Ring，防止前半小节低音弦串入后半小节新和弦造成浑浊打架
        single_chord_bar = len(segs) == 1
        full_chord_bar = single_chord_bar and segs[0][:2] == (b_start, b_end)
        next_sec = sections[b + 1] if (b + 1) < len(sections) else None
        ending = b == num_bars - 1 and num_bars >= 6 and full_chord_bar
        if patterns:
            # A recorded brush can produce many Basic Pitch notes. Preserve
            # actual picked hooks without treating a repeated strum as a riff.
            has_riff = (sec in ("INTRO", "INTERLUDE") and patterns[b].kind != "strum"
                        and len(hooks_by_bar.get(b, [])) >= 2)
            ending = ending and sec == "OUTRO"
            if not ending and not has_riff:
                events.extend(_render_pattern(patterns[b], grid_start, segs))
                continue
            if chart is not None:
                chart[b].update(pattern_id="ending" if ending else "riff", pattern_kind="fill",
                                pattern_cn="琶音收尾" if ending else "器乐引子")

        # 全曲最后一小节：物理尺度真实的温暖慢速琶音收束和弦 ({ad 240})
        if ending:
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

        next_bar_ch = _chord_at_tick(shaped_chords, b_end) if (b + 1) < num_bars else None
        # 1) 前奏 / 间奏：有真实器乐引子 Riff (>=2 音) 时完整编排原曲双声部引子；进唱前最后半小节留出呼吸提示
        if sec in ("INTRO", "INTERLUDE"):
            bar_hooks = hooks_by_bar.get(b, [])
            is_vocal_entry_cue = next_sec in ("VERSE", "CHORUS") and full_chord_bar and bar_dur == 16
            if len(bar_hooks) >= 2 and not is_vocal_entry_cue:
                events.extend(_render_intro_riff_bar(b_start, b_end, segs, bar_hooks, max_span=max_span))
                continue
            if is_vocal_entry_cue:
                if len(bar_hooks) >= 2:
                    # 前半小节保留前奏尾句旋律，后半小节温暖琶音提示开口进唱
                    first_half_hooks = [h for h in bar_hooks if int(h["start_tick"]) < b_start + 8]
                    if first_half_hooks:
                        events.extend(
                            _render_intro_riff_bar(
                                b_start, b_start + 8, [(b_start, b_start + 8, segs[0][2])], first_half_hooks, max_span=max_span
                            )
                        )
                    else:
                        events.extend(
                            _emit_fingerpick_segment(b_start, 8, segs[0][2], None, style="breathe", tempo_tier=tier)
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
                        groove_style=groove_style,
                        allow_let_ring=(single_chord_bar or idx_seg == len(segs) - 1),
                    )
                )
            continue

        # 2) 副歌：曲速与原曲切音特征自适应的民谣扫弦
        if sec == "CHORUS" and allow_strum:
            for idx_seg, (s0, s1, cn) in enumerate(segs):
                events.extend(
                    _emit_strum_segment(
                        s0,
                        s1 - s0,
                        cn,
                        tempo_tier=tier,
                        groove_style=groove_style,
                        allow_let_ring=(single_chord_bar or idx_seg == len(segs) - 1),
                    )
                )
            continue

        # 3) 主歌 / 尾奏 / 纯分解副歌
        is_pre_chorus_build = allow_strum and sec == "VERSE" and next_sec == "CHORUS"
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
                    groove_style=groove_style if sec == "VERSE" else "default",
                    allow_let_ring=(single_chord_bar or is_last_seg),
                )
            )

    events.sort(key=lambda e: e["start_tick"])
    _smooth_accompaniment_continuity(events, specs, silent_bars=silent_bars, source_indices=source_indices)
    return events, section_markers


def enrich_melody_with_chord_tones(
    melody_events: list[dict],
    shaped_chords: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    max_span: int = 4,
    bar_offset_ticks: int = 0,
    total_end_tick: int | None = None,
) -> list[dict]:
    """将单音旋律升级为【双声部延音指弹合奏】：
    - 避免小二度半音伴奏碰撞
    - 伴奏填充音严格低于当前旋律音区（绝不抢弹 1 弦盖过主旋律）
    - 利用同和弦内的低音弦连音保持（tied_hold -> -.string）实现低音长延音且换和弦零串音
    """
    win_start = bar_offset_ticks
    win_end = total_end_tick if total_end_tick is not None else (bar_offset_ticks + num_bars * ticks_per_bar)
    half_bar = max(2, ticks_per_bar // 2)
    chord_start_ticks = {int(c["start_tick"]) for c in shaped_chords}

    enriched_melody: list[dict] = []
    active_bass_hold: tuple[int, int, str] | None = None  # (string, fret, chord_name)

    for ev in melody_events:
        st = int(ev["start_tick"])
        if st < win_start or st >= win_end:
            continue
        dur = min(int(ev["dur_ticks"]), win_end - st)
        pos_list = [dict(p) for p in ev["positions"]]
        ch_name = _chord_at_tick(shaped_chords, st)
        voicing = get_chord_voicing(ch_name or "")

        is_accent = ((st - win_start) % ticks_per_bar == 0) or ((st - win_start) % half_bar == 0) or (st in chord_start_ticks)
        if is_accent and voicing is not None and len(pos_list) == 1:
            mel_s = int(pos_list[0]["string"])
            mel_f = int(pos_list[0]["fret"])
            mel_pitch = STANDARD_STRING_MIDI[mel_s] + mel_f
            bass_s, shape = voicing

            is_strong_downbeat = ((st - win_start) % ticks_per_bar == 0) or (st in chord_start_ticks)
            chosen: list[dict] = [
                {
                    "string": mel_s,
                    "fret": mel_f,
                    "let_ring": False,
                    **(
                        {"hammer_pull": True}
                        if pos_list[0].get("hammer_pull")
                        else ({"slide": True} if pos_list[0].get("slide") else {})
                    ),
                }
            ]
            used_frets = [mel_f]
            new_bass_hold: tuple[int, int, str] | None = None

            bass_candidates = [bass_s] + [s for s in (6, 5, 4) if s != bass_s and s in shape]
            for bs in bass_candidates:
                if bs > mel_s and bs in shape:
                    bf = shape[bs]
                    b_pitch = STANDARD_STRING_MIDI[bs] + bf
                    if b_pitch < mel_pitch - 2 and _within_span(used_frets + [bf], max_span):
                        chosen.append({"string": bs, "fret": bf, "let_ring": False})
                        used_frets.append(bf)
                        new_bass_hold = (bs, bf, ch_name or "")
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
                    # 防止非和弦倚音与下方伴奏内音形成刺耳小二度(1半音)碰撞
                    if in_pitch <= mel_pitch - 2 and (mel_pitch - in_pitch) % 12 != 1 and _within_span(used_frets + [inf], max_span):
                        chosen.append({"string": ins, "fret": inf, "let_ring": False})
                        used_frets.append(inf)
                        added_inner += 1

            chosen.sort(key=lambda x: x["string"])
            pos_list = chosen
            active_bass_hold = new_bass_hold
        else:
            # 非强拍单音旋律运动时，若仍处于同一和弦内且低音弦未被占用，通过连音线延续低音根音共鸣（换和弦立即自动断止）
            if (
                active_bass_hold is not None
                and enriched_melody[-1]["start_tick"] + enriched_melody[-1]["dur_ticks"] == st
                and ch_name == active_bass_hold[2]
                and all(int(p["string"]) != active_bass_hold[0] for p in pos_list)
                and _within_span([active_bass_hold[1], *(int(p["fret"]) for p in pos_list)], max_span)
            ):
                pos_list.append({"string": active_bass_hold[0], "fret": active_bass_hold[1], "tied_hold": True})
                pos_list.sort(key=lambda x: x["string"])
            else:
                active_bass_hold = None

        is_bar_downbeat = ((st - win_start) % ticks_per_bar == 0)
        real_attack_cnt = sum(1 for p in pos_list if not p.get("tied_hold"))
        if is_bar_downbeat and real_attack_cnt >= 3:
            dyn_mark = "f"
        elif is_accent or dur >= 4:
            dyn_mark = "mf"
        else:
            dyn_mark = "mp"

        if real_attack_cnt >= 4:
            brush = 84
        elif real_attack_cnt == 3:
            brush = 72
        elif real_attack_cnt == 2 and is_accent:
            brush = 56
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
    prev_mel_pitch = 72
    for idx_m, ev in enumerate(sorted(enriched_melody, key=lambda e: e["start_tick"])):
        st = ev["start_tick"]
        mel_atoms = [p for p in ev["positions"] if not p.get("tied_hold")]
        cur_mel_pitch = (
            max(STANDARD_STRING_MIDI[int(p["string"])] + int(p["fret"]) for p in mel_atoms)
            if mel_atoms
            else prev_mel_pitch
        )
        if st - cursor >= 4:
            ceil_p = min(prev_mel_pitch, cur_mel_pitch)
            filled_events.extend(
                _generate_arpeggio_fill(cursor, st, shaped_chords, step_ticks=2, ceiling_pitch=ceil_p)
            )
        filled_events.append(ev)
        cursor = st + ev["dur_ticks"]
        prev_mel_pitch = cur_mel_pitch

    if win_end - cursor >= 4:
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
    *,
    min_ticks: int = 2,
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
        for ch in _bar_chords(chords, b_start, b_end):
            overlap = min(b_end, ch["end_tick"]) - max(b_start, ch["start_tick"])
            if overlap >= min_ticks:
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

    def arrange(self, score: dict, *, arrangement_mode: str | None = None) -> dict:
        guitar_cfg = load_config()["guitar"]
        meta = score["meta"]
        mode = str(meta.get("mode", "LEAD"))

        base_ticks_per_beat = 4
        beats_per_bar = int(meta["time_signature"][0])
        ticks_per_bar = beats_per_bar * base_ticks_per_beat

        groove_info = meta.get("accompaniment_groove") or {}
        groove_style = str(groove_info.get("recommended_style", "default"))
        follow_flag = bool(guitar_cfg.get("follow_accompaniment", True))
        raw_arr_mode = str(arrangement_mode or guitar_cfg.get("arrangement_mode", "")).strip().lower()
        if raw_arr_mode in ("singable", "follow", "pattern"):
            arr_mode = raw_arr_mode
        else:
            arr_mode = "follow" if follow_flag else "pattern"
        follow = (arr_mode == "follow" and follow_flag) or mode == "ORIGINAL"
        attacks = groove_info.get("attacks", []) if follow else []

        if mode in ("LEAD", "ARRANGE"):
            user_subdiv = int(guitar_cfg.get("lead_subdivision", 2))
        else:
            user_subdiv = int(guitar_cfg.get("original_subdivision", 4))

        raw_notes = score["tracks"][0]["notes"] if score.get("tracks") else []
        low = min(guitar_cfg.get("tuning_midi", [40]))
        bass_headroom = []
        if follow:
            if mode == "ORIGINAL":
                bass_headroom = [n["pitch"] - low for n in raw_notes if n["pitch"] >= low]
            else:
                bass_headroom = [
                    min(h["pitches"]) - low for h in attacks
                    if h["pitches"] and h.get("source", groove_info.get("primary_source")) == "guitar"
                ]
        capo_info = choose_capo(
            key_root=int(meta.get("key_root", 0)),
            key_mode=str(meta.get("key_mode", "major")),
            max_capo=int(guitar_cfg.get("max_capo", 7)),
            chords=score.get("chords") or None,
            bass_headroom=bass_headroom,
            prefer_stable=arr_mode == "singable" and mode in ("LEAD", "ARRANGE"),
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

        triplet_beats = set()
        if mode == "ORIGINAL" and raw_notes and follow:
            layout, _ = _build_bar_specs(
                beats, downbeats, bar_beat_starts_meta, beats_per_bar, base_ticks_per_beat,
                int((len(beats) + pickup_shift_beats) * base_ticks_per_beat),
            )
            for i in _triplet_bars(raw_notes, layout, pickup_shift_beats, bool(meta.get("triplet_feel"))):
                triplet_beats.update(range(layout[i]["start_tick"] // 4, layout[i]["end_tick"] // 4))
            if triplet_beats:
                base_ticks_per_beat = 12
                ticks_per_bar = beats_per_bar * base_ticks_per_beat
        grid_step = max(1, 4 // max(1, user_subdiv)) * (base_ticks_per_beat // 4)
        legato_gap_ticks = int(round(float(guitar_cfg.get("legato_max_gap_beats", 1.0)) * base_ticks_per_beat))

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
            regular = 1 if (mode in ("LEAD", "ARRANGE") and n.get("note_role") == "inst") else grid_step
            step = base_ticks_per_beat // 3 if int(shifted_beat) in triplet_beats else regular
            st = max(0, round(shifted_beat * base_ticks_per_beat / step) * step)
            # Quantization may move a late pickup onto a beat with a different
            # subdivision. The minimum duration belongs to that destination.
            min_dur = base_ticks_per_beat // 3 if st // base_ticks_per_beat in triplet_beats else regular
            end_beat = shifted_beat + float(n["dur_beats"])
            end_step = base_ticks_per_beat // 3 if int(end_beat) in triplet_beats else regular
            dt = max(min_dur, round(end_beat * base_ticks_per_beat / end_step) * end_step - st)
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
                elif (gap_to_next - raw_dur) <= legato_gap_ticks and not bucket[0].get("pluck", {}).get("detached"):
                    raw_dur = gap_to_next
            if raw_dur > ticks_per_bar * 2:
                raw_dur = ticks_per_bar * 2 - st % base_ticks_per_beat
            chord_groups.append({"start_tick": st, "dur_ticks": raw_dur, "notes": bucket})

        pure_melody_events = assign_fingerings_dp(
            chord_groups,
            guitar_cfg,
            prefer_high_strings=(mode in ("LEAD", "ARRANGE")),
            annotate_articulations=True,
            ticks_per_beat=base_ticks_per_beat,
        )

        # 前奏/间奏引子指法：放宽至 0~7 品舒适中低把位，保留前奏真实音高起伏不再强压到 A4 以下
        low_pos_intro_groups = []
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
            if (mode in ("LEAD", "ARRANGE") and low_pos_intro_groups)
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
        last_attack = max((
            round((h["onset_beat"] + pickup_shift_beats) * base_ticks_per_beat)
            for h in attacks if h["pitches"] or h.get("dead")
        ), default=-1)

        # 构建精确的小节网格（包含任何曲中 2/4 呼吸过渡小节）
        prelim_max_tick = max(ticks_per_bar, max_event_tick, max_chord_tick, last_attack + 1)
        bar_specs, _ = _build_bar_specs(
            beats=beats,
            downbeats=downbeats,
            bar_beat_starts_meta=bar_beat_starts_meta,
            default_beats_per_bar=beats_per_bar,
            base_ticks_per_beat=base_ticks_per_beat,
            min_required_ticks=prelim_max_tick,
        )

        # An audio file can have several seconds of digital silence after
        # the last chord. Keep a genuine pickup or outro hit, even if quiet.
        while len(bar_specs) > 1 and bar_specs[-1]["start_tick"] >= prelim_max_tick:
            bar_specs.pop()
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
                and last_attack < last_bar
                and (not pure_melody_events or pure_melody_events[-1]["start_tick"] < last_bar)
            ):
                shaped_chords[-1]["end_tick"] = max_chord_tick = last_bar
            if (
                last_bar > 0
                and 0 < max_event_tick - last_bar <= base_ticks_per_beat // 2
                and max_chord_tick <= last_bar
                and pure_melody_events
                and pure_melody_events[-1]["start_tick"] < last_bar
            ):
                pure_melody_events[-1]["dur_ticks"] = last_bar - pure_melody_events[-1]["start_tick"]
                max_event_tick = last_bar
            if max(max_event_tick, max_chord_tick, last_attack + 1) <= last_bar:
                bar_specs.pop()

        num_bars = len(bar_specs)
        total_end_tick = bar_specs[-1]["end_tick"]
        _mark_tempo_changes(bar_specs, beats, pickup_shift_beats, base_ticks_per_beat, float(meta.get("bpm", 96)))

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
            if mode in ("LEAD", "ARRANGE")
            else ["ORIGINAL"] * num_bars
        )

        modulation = meta.get("modulation")
        mod_bar_idx: int | None = None
        mod_semis = 0
        if isinstance(modulation, dict) and modulation.get("semitones"):
            mod_tick = int(round((float(modulation["start_beat"]) + pickup_shift_beats) * base_ticks_per_beat))
            mod_bar_idx = _bar_index_for_tick(bar_specs, mod_tick)
            mod_semis = int(modulation["semitones"])

        bpm_val = float(meta.get("bpm", 80.0))
        tier = _tempo_tier(bpm_val)
        accompaniment_bars = {}
        silent_bars: set[int] = set()
        patterns = picking = None
        phrases = []
        pickup_tick = 0
        singing = mode in ("LEAD", "ARRANGE") and bool(shaped_chords)
        if singing and arr_mode == "singable":
            macro = _infer_macro_arrangement(
                groove_info, sections, bar_specs, pickup_shift_beats, meta.get("beat_energy"),
                groove_style, bpm_val, mod_bar_idx,
            )
            groove_style = macro["groove_style"]
            silent_bars = macro["silent_bars"]
            patterns, picking, phrases = macro["patterns"], macro["picking"], macro["phrases"]
            if patterns:
                pickup_tick = round(pickup_shift_beats * 4)
                shaped_chords = _singable_chords(shaped_chords, bar_specs, silent_bars, pickup_tick)

        bar_chords = build_bar_chord_chart(
            shaped_chords, num_bars, ticks_per_bar, sections=sections, bar_specs=bar_specs,
            min_ticks=1 if patterns else 2,
        )
        chord_diagrams = build_chord_diagrams_metadata(shaped_chords)
        for idx in silent_bars:
            bar_chords[idx].update(pattern_cn="留白休止", silent=True)
        if patterns and mod_bar_idx is not None:
            bar_chords[mod_bar_idx]["section_start"] = True

        if singing:
            max_span_val = int(guitar_cfg.get("max_hand_span", 4))
            scale = 1
            if arr_mode == "follow" and follow_flag:
                accompaniment_bars, scale = _accompaniment_bars(
                    groove_info, shaped_chords, bar_specs, pickup_shift_beats, capo, guitar_cfg,
                    bool(meta.get("triplet_feel")), meta.get("beat_energy"),
                )
                for idx in accompaniment_bars:
                    bar_chords[idx]["pattern_cn"] = "跟随原曲伴奏"
            practice_args = dict(
                shaped_chords=shaped_chords,
                sections=sections,
                intro_hook_events=intro_hook_events,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                bpm=bpm_val,
                pickup_tick=pickup_tick,
                silent_bars=silent_bars,
                max_span=max_span_val,
                bar_specs=bar_specs,
                groove_style=groove_style,
                modulation_bar=mod_bar_idx,
                modulation_semitones=mod_semis,
            )
            sing_strum_events, markers_main = build_singing_practice_track(
                **practice_args, source_indices=set(accompaniment_bars), patterns=patterns, chart=bar_chords,
            )
            sing_finger_events, markers_finger = build_singing_practice_track(
                **practice_args, allow_strum=False, patterns=picking,
            )
            solo_chord_melody_events = enrich_melody_with_chord_tones(
                pure_melody_events,
                shaped_chords,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                max_span=max_span_val,
                total_end_tick=total_end_tick,
            )
            if scale > 1:
                # The legacy patterns and melody are authored on a 16th grid.
                # Convert them once, before merging the measured bars.
                base_ticks_per_beat *= scale
                ticks_per_bar *= scale
                for item in itertools.chain(
                    sing_strum_events, sing_finger_events, solo_chord_melody_events, bar_specs, shaped_chords
                ):
                    for key in ("start_tick", "end_tick", "dur_ticks"):
                        if key in item:
                            item[key] *= scale
            for measured in accompaniment_bars.values():
                sing_strum_events.extend(measured)
            sing_strum_events.sort(key=lambda e: e["start_tick"])
            track_name = "吉他弹唱谱 (前奏 + 主歌分解 + 副歌扫弦)"
            if accompaniment_bars:
                track_name = "跟随原曲伴奏 (吉他弹唱谱)"
            elif patterns and any(
                (section == "VERSE" and pattern.kind == "strum") or (section == "CHORUS" and pattern.kind == "pick")
                for section, pattern in zip(sections, patterns)
            ):
                track_name = "吉他弹唱谱 (按乐句编配)"
            arranged_tracks = [
                {
                    "name": track_name,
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
            "arrangement_mode": arr_mode,
            "verse_pattern": verse_tip,
            "chorus_pattern": chorus_tip,
        }
        if patterns:
            practice_guide["phrases"] = phrases
            if groove_info.get("strum_detector"):
                practice_guide["strum_detector"] = groove_info["strum_detector"]
            for section, key in (("VERSE", "verse_pattern"), ("CHORUS", "chorus_pattern")):
                tips = dict.fromkeys(
                    _pattern_tip(pattern) for i, pattern in enumerate(patterns)
                    if sections[i] == section and i not in silent_bars and pattern.kind != "fill"
                )
                practice_guide[key] = SECTION_LABELS_CN[section][0] + " · " + " / ".join(tips) if tips else ""
        if silent_bars:
            practice_guide["silent_bars"] = len(silent_bars)
        if accompaniment_bars:
            practice_guide.update(
                source_bars=len(accompaniment_bars),
                verse_pattern=f"弹唱主轨有 {len(accompaniment_bars)} 个小节跟随原曲伴奏。按谱中的休止和重音练习，注意反拍起音。",
                chorus_pattern="想先练换和弦，可以切换到纯分解弹唱谱。",
            )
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
                "ticks_per_beat": base_ticks_per_beat,
                "pickup_ticks": round(pickup_shift_beats * base_ticks_per_beat),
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
        }
