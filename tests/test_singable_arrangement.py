"""Tests for macro-level singable guitar accompaniment arrangement."""

from arrangers.guitar import GuitarArranger, _infer_macro_arrangement
from exporters.alphatex import export_alphatex
from utils_io import load_config


def _hit(beat: float, *pitches: int, length: float = 0.5, strength: float = 0.7, **flags) -> dict:
    return {
        "onset_beat": beat,
        "end_beat": beat + length,
        "strength": strength,
        "pitches": list(pitches) if pitches else [48, 55, 64],
        "source": "guitar",
        **flags,
    }


def _make_score(attacks: list[dict], *, bpm: float = 84.0, bars: int = 4, beat_energy=None, style: str = "default"):
    beats = [i * (60.0 / bpm) for i in range(bars * 4 + 1)]
    meta = {
        "title": "Singable Test",
        "mode": "LEAD",
        "bpm": bpm,
        "time_signature": [4, 4],
        "key_root": 0,
        "key_mode": "major",
        "beats": beats,
        "downbeats": beats[::4],
        "bar_beat_starts": list(range(0, bars * 4 + 1, 4)),
        "accompaniment_groove": {
            "primary_source": "guitar",
            "recommended_style": style,
            "attacks": attacks,
        },
    }
    if beat_energy is not None:
        meta["beat_energy"] = beat_energy
    chords = [
        {"name": "C", "root": 0, "quality": "maj", "start_beat": 0.0, "end_beat": 4.0},
        {"name": "G", "root": 7, "quality": "maj", "start_beat": 4.0, "end_beat": 8.0},
        {"name": "Am", "root": 9, "quality": "min", "start_beat": 8.0, "end_beat": 12.0},
        {"name": "F", "root": 5, "quality": "maj", "start_beat": 12.0, "end_beat": 16.0},
    ][:bars]
    return {"meta": meta, "chords": chords, "tracks": [{"notes": []}]}


def test_singable_mode_does_not_copy_raw_attacks_note_for_note():
    # Lots of irregular syncopated 16th hits that would make a literal transcription chaotic
    chaotic_attacks = [
        _hit(0.25, 48, 52, 55),
        _hit(1.75, 50, 57, 62),
        _hit(2.5, 48, 60),
        _hit(3.25, 52, 59, 64),
        _hit(4.75, 43, 55),
        _hit(5.5, 47, 50, 59),
        _hit(6.25, 43, 50),
        _hit(7.75, 55, 59, 62),
    ]
    arranged = GuitarArranger().arrange(_make_score(chaotic_attacks))
    guide = arranged["meta"]["practice_guide"]
    assert guide["arrangement_mode"] == "singable"
    assert "source_bars" not in guide
    assert arranged["tracks"][0]["name"] == "吉他弹唱谱 (前奏 + 主歌分解 + 副歌扫弦)"
    # Must remain valid alphaTex
    atex = export_alphatex(arranged)
    assert "\\track" in atex


def test_infer_macro_arrangement_detects_percussive_and_palm_mute():
    specs = [{"bar_idx": i, "start_tick": i * 16, "end_tick": (i + 1) * 16} for i in range(4)]
    perc_hits = [_hit(0.0, 48), _hit(1.0, dead=True), _hit(2.0, 48), _hit(3.0, dead=True)]
    res_perc = _infer_macro_arrangement({"attacks": perc_hits}, ["VERSE"] * 4, specs, 0.0, None, "default", 90.0)
    assert res_perc["groove_style"] == "percussive_chill"

    pm_hits = [_hit(i * 0.5, 48, palm_mute=True) for i in range(6)]
    res_pm = _infer_macro_arrangement({"attacks": pm_hits}, ["VERSE"] * 4, specs, 0.0, None, "default", 110.0)
    assert res_pm["groove_style"] == "palm_mute_drive"


def test_singable_mode_respects_silent_rest_bars():
    beat_energy = [0.6, 0.5, 0.5, 0.4, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.4, 0.4, 0.5, 0.5, 0.5, 0.4]
    arranged = GuitarArranger().arrange(_make_score([], beat_energy=beat_energy))
    guide = arranged["meta"]["practice_guide"]
    assert guide.get("silent_bars") == 1
    # Bar 2 (index 1, ticks 16..32) must have no guitar events so the song can breathe
    bar2_events = [e for e in arranged["events"] if 16 <= e["start_tick"] < 32]
    assert bar2_events == []
    assert arranged["bar_chords"][1]["pattern_cn"] == "留白休止"


def test_follow_mode_still_available_via_config(monkeypatch):
    cfg = load_config()
    cfg["guitar"] = {**cfg["guitar"], "arrangement_mode": "follow", "follow_accompaniment": True}
    monkeypatch.setattr("arrangers.guitar.load_config", lambda: cfg)
    attacks = [_hit(0.0, 48, 55, 64), _hit(1.0, 48, 55, 64), _hit(2.0, 48, 55, 64), _hit(3.0, 48, 55, 64)]
    arranged = GuitarArranger().arrange(_make_score(attacks, bars=1))
    assert arranged["meta"]["practice_guide"]["arrangement_mode"] == "follow"
    assert arranged["meta"]["practice_guide"].get("source_bars") == 1


def test_quiet_verse_bar_stays_continuous_without_spurious_rest():
    # Soft acoustic/piano bar (0.015) should NOT be dropped as silence; only dead silence (0.0) rests
    beat_energy = [0.5, 0.4, 0.4, 0.4, 0.015, 0.012, 0.010, 0.011, 0.0, 0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 0.4]
    arranged = GuitarArranger().arrange(_make_score([], beat_energy=beat_energy))
    assert arranged["meta"]["practice_guide"].get("silent_bars") == 1
    bar2_events = [e for e in arranged["events"] if 16 <= e["start_tick"] < 32]
    bar3_events = [e for e in arranged["events"] if 32 <= e["start_tick"] < 48]
    assert len(bar2_events) > 0
    assert bar3_events == []


def test_missing_chord_gaps_are_filled_for_continuous_accompaniment():
    score = _make_score([], bars=4)
    # Leave a half-beat gap inside bar 1 and omit bar 2's chord completely
    score["chords"] = [
        {"name": "C", "root": 0, "quality": "maj", "start_beat": 0.0, "end_beat": 1.5},
        {"name": "G", "root": 7, "quality": "maj", "start_beat": 2.0, "end_beat": 4.0},
        {"name": "Am", "root": 9, "quality": "min", "start_beat": 8.0, "end_beat": 12.0},
        {"name": "F", "root": 5, "quality": "maj", "start_beat": 12.0, "end_beat": 16.0},
    ]
    arranged = GuitarArranger().arrange(score)
    evs = sorted(arranged["events"], key=lambda e: e["start_tick"])
    # Check every consecutive event pair has zero rest gap
    for cur, nxt in zip(evs, evs[1:]):
        assert cur["start_tick"] + cur["dur_ticks"] >= nxt["start_tick"]
    # Bar 2 (ticks 16..32) must still have continuous accompaniment carried forward from G
    assert any(16 <= e["start_tick"] < 32 for e in evs)


def test_intro_riff_bar_has_no_leading_or_short_internal_rests():
    from arrangers.guitar import _render_intro_riff_bar

    hooks = [
        {"start_tick": 4, "dur_ticks": 2, "positions": [{"string": 1, "fret": 0}]},
        {"start_tick": 8, "dur_ticks": 2, "positions": [{"string": 2, "fret": 1}]},
        {"start_tick": 12, "dur_ticks": 2, "positions": [{"string": 1, "fret": 3}]},
    ]
    riff = _render_intro_riff_bar(0, 16, [(0, 16, "C")], hooks)
    assert riff[0]["start_tick"] == 0
    for cur, nxt in zip(riff, riff[1:]):
        assert cur["start_tick"] + cur["dur_ticks"] >= nxt["start_tick"]
    assert riff[-1]["start_tick"] + riff[-1]["dur_ticks"] == 16

