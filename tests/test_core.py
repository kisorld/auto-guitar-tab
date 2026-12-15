"""核心算法单元测试：验证变调夹计算、八度折叠、Viterbi 指法约束、时值拆分与和弦平滑。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from arrangers.guitar import (
    GuitarArranger,
    assign_fingerings_dp,
    choose_capo,
    fold_pitch_to_guitar,
    transpose_chord_name,
)
from exporters.alphatex import decompose_ticks, export_alphatex
from stages.amt.harmony import decode_chords_viterbi, estimate_key_from_chroma
from utils_io import load_config


def test_capo_selection_eb_and_e_major() -> None:
    # Eb major (root=3) -> 夹 3 品弹 C 调指法
    info = choose_capo(key_root=3, key_mode="major", max_capo=7)
    assert info["capo"] == 3
    assert info["shape_key"] == "C"
    assert transpose_chord_name(3, "maj", capo=3) == "C"
    assert transpose_chord_name(0, "min", capo=3) == "Am"

    # E major (root=4, 如《我怀念的》) -> 夹 4 品弹 C 调指法
    info_e = choose_capo(key_root=4, key_mode="major", max_capo=7)
    assert info_e["capo"] == 4
    assert info_e["shape_key"] == "C"

    # Ab major (root=8, 如《遇见》) -> 夹 1 品弹 G 调指法
    info_ab = choose_capo(key_root=8, key_mode="major", max_capo=7)
    assert info_ab["capo"] == 1
    assert info_ab["shape_key"] == "G"


def test_pitch_folding_into_guitar_range() -> None:
    # 超高音与超低音都能安全折叠进 [40, 76]
    notes = [
        {"pitch": 28, "onset_s": 0.0, "offset_s": 0.5, "velocity": 0.8},
        {"pitch": 91, "onset_s": 0.5, "offset_s": 1.0, "velocity": 0.8},
    ]
    folded = fold_pitch_to_guitar(notes, capo=0, mode="ARRANGE", min_midi=40, max_midi=76)
    for n in folded:
        assert 40 <= n["rel_pitch"] <= 76


def test_fingering_dp_constraints() -> None:
    guitar_cfg = load_config()["guitar"]
    # C 和弦同时发声 (C3=48, E3=52, G3=55, C4=60, E4=64)
    chord_groups = [
        {
            "start_tick": 0,
            "dur_ticks": 4,
            "notes": [
                {"rel_pitch": 48, "velocity": 0.8},
                {"rel_pitch": 52, "velocity": 0.8},
                {"rel_pitch": 55, "velocity": 0.8},
                {"rel_pitch": 60, "velocity": 0.8},
                {"rel_pitch": 64, "velocity": 0.8},
            ],
        },
        {
            "start_tick": 4,
            "dur_ticks": 4,
            "notes": [{"rel_pitch": 62, "velocity": 0.7}, {"rel_pitch": 67, "velocity": 0.7}],
        },
    ]
    events = assign_fingerings_dp(chord_groups, guitar_cfg)
    assert len(events) == 2
    for ev in events:
        strings = [p["string"] for p in ev["positions"]]
        assert len(strings) == len(set(strings)), "同一根弦不能分配多个同时发声的音"
        fretted = [p["fret"] for p in ev["positions"] if p["fret"] > 0]
        if len(fretted) >= 2:
            assert max(fretted) - min(fretted) <= guitar_cfg["max_hand_span"]


def test_duration_decomposition_and_alphatex_bars() -> None:
    for ticks in range(1, 17):
        parts = decompose_ticks(ticks)
        assert sum(p[0] for p in parts) == ticks

    fake_score = {
        "meta": {
            "title": "单元测试曲",
            "bpm": 100.0,
            "time_signature": [4, 4],
            "key": "Eb major",
            "key_root": 3,
            "key_mode": "major",
            "beats": [i * 0.6 for i in range(17)],
            "downbeats": [0.0, 2.4, 4.8, 7.2, 9.6],
            "mode": "ARRANGE",
            "tab_source": "vocals",
        },
        "chords": [
            {"start_beat": 0, "end_beat": 4, "root": 3, "quality": "maj", "name": "Eb"},
            {"start_beat": 4, "end_beat": 8, "root": 0, "quality": "min", "name": "Cm"},
        ],
        "tracks": [
            {
                "role": "melody",
                "source": "vocals",
                "notes": [
                    {"pitch": 63, "onset_s": 0.0, "offset_s": 0.6, "velocity": 0.8, "onset_beat": 0.0, "dur_beats": 1.0},
                    {"pitch": 67, "onset_s": 0.6, "offset_s": 2.7, "velocity": 0.8, "onset_beat": 1.0, "dur_beats": 3.5},
                ],
            }
        ],
    }
    arranged = GuitarArranger().arrange(fake_score)
    atex = export_alphatex(arranged)
    assert "\\capo 3" in atex
    assert 'ch "C"' in atex
    assert 'ch "Am"' in atex
    assert "-." in atex  # 跨小节连音线
    assert len(arranged["tracks"]) == 3
    # 验证指弹合奏轨在强拍真的叠加了和弦根音/内音（多弦同时发声，不再只有单音）
    multi_string_events = [e for e in arranged["tracks"][0]["events"] if len(e["positions"]) >= 2]
    assert len(multi_string_events) >= 1
    for ev in multi_string_events:
        fretted = [p["fret"] for p in ev["positions"] if p["fret"] > 0]
        if len(fretted) >= 2:
            assert max(fretted) - min(fretted) <= 4


def test_key_and_viterbi_chord_smoothing() -> None:
    # 构造 C 大调 8 拍色度特征 (前 4 拍 C 和弦 C-E-G，后 4 拍 Am 和弦 A-C-E)
    beat_chroma = np.zeros((12, 8), dtype=float)
    for b in range(4):
        beat_chroma[[0, 4, 7], b] = [1.0, 0.8, 0.9]
    for b in range(4, 8):
        beat_chroma[[9, 0, 4], b] = [1.0, 0.8, 0.9]
    # 第 2 拍混入轻微噪声不应打断 C 和弦
    beat_chroma[2, 1] = 0.4

    key_info = estimate_key_from_chroma(np.sum(beat_chroma, axis=1))
    assert key_info["name"] in ("C major", "A minor")

    chords = decode_chords_viterbi(
        beat_chroma=beat_chroma,
        beat_energy=np.ones(8),
        key_info=key_info,
        change_penalty=2.0,
    )
    names = [c["name"] for c in chords]
    assert names == ["C", "Am"]


def test_singing_practice_arrangement_sections_and_strumming() -> None:
    """验证 16 小节歌曲在弹唱模式下自动划分前奏/主歌分解/副歌扫弦，并导出顶部和弦图与上下扫弦标记。"""
    beats = [i * 0.5 for i in range(16 * 4 + 1)]
    downbeats = [i * 2.0 for i in range(17)]
    # 前 2 小节前奏 (inst)，第 3~10 小节低能量主歌 (vocal)，第 11~15 小节高能量高音区副歌 (vocal)，第 16 小节收尾
    beat_energy = [0.35] * (10 * 4) + [0.95] * (6 * 4)
    notes = [
        {"pitch": 64, "onset_s": 0.0, "offset_s": 0.5, "velocity": 0.7, "onset_beat": 0.0, "dur_beats": 1.0, "note_role": "inst"},
    ]
    for b in range(2, 10):
        notes.append(
            {
                "pitch": 60,
                "onset_s": b * 2.0,
                "offset_s": b * 2.0 + 1.0,
                "velocity": 0.7,
                "onset_beat": float(b * 4),
                "dur_beats": 2.0,
                "note_role": "vocal",
            }
        )
    for b in range(10, 15):
        notes.append(
            {
                "pitch": 72,
                "onset_s": b * 2.0,
                "offset_s": b * 2.0 + 1.0,
                "velocity": 0.9,
                "onset_beat": float(b * 4),
                "dur_beats": 2.0,
                "note_role": "vocal",
            }
        )

    prog = [("C", 0, "maj"), ("Am", 9, "min"), ("F", 5, "maj"), ("G", 7, "maj")]
    chords = []
    for b in range(16):
        nm, rt, ql = prog[b % 4]
        chords.append({"start_beat": b * 4, "end_beat": (b + 1) * 4, "root": rt, "quality": ql, "name": nm})

    score = {
        "meta": {
            "title": "弹唱编排测试",
            "bpm": 96.0,
            "time_signature": [4, 4],
            "key": "C major",
            "key_root": 0,
            "key_mode": "major",
            "beats": beats,
            "downbeats": downbeats,
            "mode": "LEAD",
            "tab_source": "vocals+guitar_intro",
            "beat_energy": beat_energy,
        },
        "chords": chords,
        "tracks": [{"role": "melody", "source": "vocals+guitar_intro", "notes": notes}],
    }
    arranged = GuitarArranger().arrange(score)
    assert arranged["tracks"][0]["kind"] == "sing_practice"
    assert arranged["tracks"][1]["kind"] == "sing_fingerstyle"
    assert arranged["tracks"][2]["kind"] == "solo_reference"

    # 主歌小节左手全部保持在开放低把位 (0~3品)，绝不像独奏谱那样乱跳到 8~12 品
    verse_bars = [b["bar"] - 1 for b in arranged["bar_chords"] if b["section"] == "VERSE"]
    assert len(verse_bars) >= 4
    for ev in arranged["tracks"][0]["events"]:
        b_idx = ev["start_tick"] // 16
        if b_idx in verse_bars:
            for p in ev["positions"]:
                assert p["fret"] <= 4, f"主歌弹唱分解把位过高: {p}"

    atex = export_alphatex(arranged)
    assert '\\chord "C" 0 1 0 2 3 "x"' in atex
    assert '\\section "主歌"' in atex
    assert '\\section "副歌" "民谣扫弦"' in atex
    assert "bu " in atex and "bd " in atex


def test_chord_driven_capo_recovers_from_fifth_key_confusion() -> None:
    """验证即使上游调号发生属调五度误判(B major -> F# major)，基于真实和弦集横按率也能锁定 Capo 4 (G调) 而非满屏横按的 Capo 6。"""
    # B major 典型卡农走向: B(11) - F#(6) - G#m(8) - D#m(3) - E(4) - C#m(1) - F#(6)
    b_major_chords = [
        {"start_beat": 0, "end_beat": 4, "root": 11, "quality": "maj", "name": "B"},
        {"start_beat": 4, "end_beat": 8, "root": 6, "quality": "maj", "bass": 10, "name": "F#/Bb"},
        {"start_beat": 8, "end_beat": 12, "root": 8, "quality": "min", "name": "Abm"},
        {"start_beat": 12, "end_beat": 16, "root": 3, "quality": "min", "name": "Ebm"},
        {"start_beat": 16, "end_beat": 20, "root": 4, "quality": "maj", "name": "E"},
        {"start_beat": 20, "end_beat": 24, "root": 1, "quality": "min", "name": "C#m"},
        {"start_beat": 24, "end_beat": 28, "root": 6, "quality": "maj", "name": "F#"},
    ]
    plan = choose_capo(key_root=6, key_mode="major", max_capo=7, chords=b_major_chords)
    assert plan["capo"] == 4
    assert plan["shape_key"] == "G"
    assert plan["original_key"] == "B major"
    assert transpose_chord_name(6, "maj", capo=4, bass=10) == "D/F#"


def test_slash_bass_healing_and_dynamic_2_4_transition_bar() -> None:
    """验证 C -> G/B -> Am 不会被 B 低音误判成 Bm，且曲中 2/4 过渡小节能正确导出 \\ts 2 4 与 \\ts 4 4。"""
    beat_chroma = np.zeros((12, 12), dtype=float)
    beat_bass = np.zeros((12, 12), dtype=float)
    # 0..4 拍 C (C-E-G, bass C)
    beat_chroma[[0, 4, 7], 0:4] = [[1.0], [0.85], [0.9]]
    beat_bass[0, 0:4] = 1.0
    # 4..6 拍 G/B (G-B-D, bass B=11，仅 2 拍 2/4 过渡或顺阶经过)
    beat_chroma[[7, 11, 2], 4:6] = [[0.85], [0.95], [0.85]]
    beat_bass[11, 4:6] = 1.0
    # 6..10 拍 Am (A-C-E, bass A=9)
    beat_chroma[[9, 0, 4], 6:10] = [[1.0], [0.85], [0.9]]
    beat_bass[9, 6:10] = 1.0
    # 10..12 拍 F (F-A-C, bass F=5)
    beat_chroma[[5, 9, 0], 10:12] = [[1.0], [0.85], [0.9]]
    beat_bass[5, 10:12] = 1.0

    chords = decode_chords_viterbi(
        beat_chroma=beat_chroma,
        beat_energy=np.ones(12),
        key_info={"root": 0, "mode": "major", "name": "C major"},
        beat_bass_chroma=beat_bass,
        bar_beat_starts=[0, 4, 6, 10],
        enable_rich_chords=True,
    )
    names = [c["name"] for c in chords]
    assert "G/B" in names and "Bm" not in names

    # 验证含 2/4 过渡小节 + 完整前奏多音 Riff + 切音律动在导出 alphaTex 时拍长严丝合缝
    beats = [i * 0.5 for i in range(15)]
    downbeats = [0.0, 2.0, 3.0, 5.0]  # Bar 1: 4/4, Bar 2: 2/4 (2拍), Bar 3: 4/4
    intro_notes = [
        {"pitch": 64, "onset_s": 0.0, "offset_s": 0.5, "velocity": 0.8, "onset_beat": 0.0, "dur_beats": 1.0, "note_role": "inst"},
        {"pitch": 67, "onset_s": 0.5, "offset_s": 1.0, "velocity": 0.8, "onset_beat": 1.0, "dur_beats": 1.0, "note_role": "inst"},
        {"pitch": 69, "onset_s": 1.0, "offset_s": 2.0, "velocity": 0.8, "onset_beat": 2.0, "dur_beats": 2.0, "note_role": "inst"},
        {"pitch": 60, "onset_s": 3.0, "offset_s": 4.0, "velocity": 0.8, "onset_beat": 6.0, "dur_beats": 2.0, "note_role": "vocal"},
    ]
    score = {
        "meta": {
            "title": "变拍与前奏Riff测试",
            "bpm": 92.0,
            "time_signature": [4, 4],
            "key": "C major",
            "key_root": 0,
            "key_mode": "major",
            "beats": beats,
            "downbeats": downbeats,
            "bar_beat_starts": [0, 4, 6, 10],
            "accompaniment_groove": {"recommended_style": "percussive_chill"},
            "mode": "LEAD",
            "tab_source": "vocals+guitar_intro",
        },
        "chords": [
            {"start_beat": 0, "end_beat": 4, "root": 0, "quality": "maj", "name": "C"},
            {"start_beat": 4, "end_beat": 6, "root": 7, "quality": "maj", "bass": 11, "name": "G/B"},
            {"start_beat": 6, "end_beat": 10, "root": 9, "quality": "min", "name": "Am"},
        ],
        "tracks": [{"role": "melody", "source": "vocals+guitar_intro", "notes": intro_notes}],
    }
    arranged = GuitarArranger().arrange(score)
    atex = export_alphatex(arranged)
    assert "\\ts 2 4" in atex and "\\ts 4 4" in atex
    assert 'ch "G/B"' in atex
    assert "x.2" in atex and "x.3" in atex  # 拍弦切音符号


