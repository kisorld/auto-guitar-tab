"""Tests for macro-level singable guitar accompaniment arrangement."""

import pytest

from arrangers.guitar import (
    BUILD_UP,
    ENTRY_CUE,
    PITCH_NAMES,
    SINGABLE_TEMPLATES,
    STANDARD_STRING_MIDI,
    GuitarArranger,
    _infer_macro_arrangement,
    _render_pattern,
    choose_capo,
    count_hand_shifts,
    get_chord_voicing,
    transpose_chord_name,
)
from exporters.alphatex import export_alphatex
from scripts.evaluate_guitarset import evaluate_singable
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


def _make_score(
    attacks: list[dict], *, bpm: float = 84.0, bars: int = 4, beat_energy=None, style: str = "default",
    meter: int = 4,
):
    beats = [i * (60.0 / bpm) for i in range(bars * meter + 1)]
    meta = {
        "title": "Singable Test",
        "mode": "LEAD",
        "bpm": bpm,
        "time_signature": [meter, 4],
        "key_root": 0,
        "key_mode": "major",
        "beats": beats,
        "downbeats": beats[::meter],
        "bar_beat_starts": list(range(0, bars * meter + 1, meter)),
        "accompaniment_groove": {
            "primary_source": "guitar",
            "recommended_style": style,
            "attacks": attacks,
        },
    }
    if beat_energy is not None:
        meta["beat_energy"] = beat_energy
    progression = [("C", 0, "maj"), ("G", 7, "maj"), ("Am", 9, "min"), ("F", 5, "maj")]
    chords = []
    for b in range(bars):
        name, root, quality = progression[b % 4]
        chords.append({"name": name, "root": root, "quality": quality,
                       "start_beat": b * meter, "end_beat": (b + 1) * meter})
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


def _rhythm(tab, bar, track=0):
    spec = tab["meta"]["bar_specs"][bar]
    return [
        (e["start_tick"] - spec["start_tick"], "x" if e["positions"][0].get("dead") else e.get("brush_type"))
        for e in tab["tracks"][track]["events"] if spec["start_tick"] <= e["start_tick"] < spec["end_tick"]
    ]


def test_four_bar_observations_lock_across_noisy_verse_and_open_up_at_chorus():
    # Two very different four-bar windows of the same verse, then a chorus
    # with the same BPM but a clearly syncopated strum.
    hits = [_hit(b * 4 + t, 48, length=0.5) for b in range(8) for t in (
        range(4) if b < 4 else [i / 2 for i in range(8)]
    )]
    hits += [_hit(b * 4 + t) for b in range(8, 16) for t in (0, 1, 1.5, 2.5, 3, 3.5)]
    score = _make_score(hits, bpm=118, bars=16, beat_energy=[0.18, 0.3, 0.25, 0.2] * 8 + [0.9] * 32)
    score["tracks"][0]["notes"] = [
        {"pitch": 60 if b < 8 else 72, "onset_beat": b * 4, "dur_beats": 1, "note_role": "vocal"}
        for b in range(16)
    ]
    tab = GuitarArranger().arrange(score)
    guide = tab["meta"]["practice_guide"]
    phrases = guide["phrases"]
    assert [(p["start_bar"], p["end_bar"]) for p in phrases] == [(1, 4), (5, 8), (9, 12), (13, 16)]
    assert [p["density"] for p in phrases[:2]] == [1, 2]
    assert [p["rest_ratio"] for p in phrases[:2]] == [0.5, 0]
    assert [p["voicing_intensity"] for p in phrases] == [1, 1, 3, 3]
    assert phrases[0]["pattern"] == phrases[1]["pattern"]
    assert all(_rhythm(tab, i) == _rhythm(tab, 0) for i in range(1, 7))
    assert tab["bar_chords"][7]["pattern_id"] == "build"
    assert all(_rhythm(tab, i) == _rhythm(tab, 8) for i in range(9, 16))
    assert _rhythm(tab, 8) == [(0, "bd"), (4, "bd"), (6, "bu"), (10, "bu"), (12, "bd"), (14, "bu")]
    assert "↓↑" in guide["chorus_pattern"]
    assert all(e.get("brush_type") is None for e in tab["tracks"][1]["events"])
    assert all(e["start_tick"] + e["dur_ticks"] == n["start_tick"]
               for e, n in zip(tab["events"], tab["events"][1:]))
    assert evaluate_singable(tab)["pattern_reuse_rate"] == 1


@pytest.mark.parametrize(("meter", "ticks", "name"), [
    (4, (0, 8), "half"),
    (4, (0, 4, 6, 10, 12, 14), "folk"),
    (4, (0, 4, 6, 8, 12, 14), "straight"),
    (4, (0, 4, 6, 7, 8, 12, 14, 15), "sixteenths"),
    (3, (0, 4, 6, 8, 10), "waltz_strum"),
    (3, (0, 2, 4, 6, 8, 10), "waltz_eighth"),
])
def test_unpitched_spectral_votes_beat_tempo_prior_and_ignore_isolated_noise(meter, ticks, name):
    score = _make_score([], bars=8, bpm=96, meter=meter)
    strums = [
        {"onset_beat": b * meter + t / 4 + (-1) ** b * 0.04, "strength": 0.32 if t % 2 else 0.9,
         "brightness": 0.18}
        for b in range(8) for t in ticks
    ]
    strums.append({"onset_beat": 0.25, "strength": 1.0, "direction": "bu"})
    score["meta"]["accompaniment_groove"].update(strums=strums, strum_detector="rules")
    tab = GuitarArranger().arrange(score)
    assert {b["pattern_id"] for b in tab["bar_chords"]} == {name}
    assert all(tuple(t for t, _ in _rhythm(tab, b)) == ticks for b in range(8))
    assert all(brush == ("bu" if (t % 2 if name == "sixteenths" else t % 4) else "bd")
               for t, brush in _rhythm(tab, 0))


def test_percussive_hits_are_not_exported_as_brush_strokes():
    hits = [_hit(b * 4 + t, dead=t in (1, 3)) for b in range(4) for t in (0, 1, 1.5, 2.5, 3, 3.5)]
    tab = GuitarArranger().arrange(_make_score(hits, bpm=112))
    assert _rhythm(tab, 0) == [(0, "bd"), (4, "x"), (6, "bu"), (10, "bu"), (12, "x"), (14, "bu")]
    assert "x.2" in export_alphatex(tab)
    assert "✕" in tab["meta"]["practice_guide"]["verse_pattern"]


def test_repeated_strums_in_an_instrumental_intro_are_not_mistaken_for_a_riff():
    hits = [_hit(b * 4 + t) for b in range(16) for t in (0, 1, 1.5, 2.5, 3, 3.5)]
    score = _make_score(hits, bars=16)
    score["meta"]["tab_source"] = "guitar"
    score["tracks"][0]["notes"] = [
        {"pitch": pitch, "onset_beat": hit["onset_beat"], "dur_beats": 0.25, "note_role": "inst"}
        for hit in hits for pitch in hit["pitches"]
    ]
    tab = GuitarArranger().arrange(score)
    assert tab["bar_chords"][0]["section"] == "INTRO"
    assert {b["pattern_id"] for b in tab["bar_chords"][:-1]} == {"folk"}
    assert all(_rhythm(tab, b) == _rhythm(tab, 4) for b in range(4))
    assert tab["bar_chords"][-1]["pattern_id"] == "ending"


def test_choruses_are_decided_independently_of_each_other():
    specs = [{"bar_idx": i, "start_tick": i * 16, "end_tick": (i + 1) * 16} for i in range(12)]
    sections = ["CHORUS"] * 4 + ["VERSE"] * 4 + ["CHORUS"] * 4
    hits = [_hit(t, 48, strength=0.25) for t in range(32)]
    hits += [_hit(t / 2) for t in range(64, 96)]
    plan = _infer_macro_arrangement({"attacks": hits}, sections, specs, 0, None, "default", 96)
    assert all(p.kind == "pick" for p in plan["patterns"][:4])
    assert {p.name for p in plan["patterns"][8:]} == {"eighth"}


def test_modulation_unlocks_mid_phrase_and_weak_outlier_does_not_reverse_strokes():
    hits = [
        _hit(b * 4 + t, direction="bu" if b == 1 and t == 0 else None)
        for b in range(8)
        for t in ((0, 1, 1.5, 2.5, 3, 3.5) if b < 5 else (0, 1, 2, 3))
    ]
    score = _make_score(hits, bars=8)
    score["meta"]["modulation"] = {"start_beat": 20, "semitones": 2}
    tab = GuitarArranger().arrange(score)
    assert [p["start_bar"] for p in tab["meta"]["practice_guide"]["phrases"]] == [1, 5, 6]
    assert [b["pattern_id"] for b in tab["bar_chords"]] == ["folk"] * 5 + ["quarter"] * 3
    assert all(_rhythm(tab, b)[0] == (0, "bd") for b in range(8))


def test_mid_bar_slash_chord_does_not_restart_the_strumming_hand():
    hits = [_hit(b * 4 + t) for b in range(4) for t in (0, 1, 1.5, 2.5, 3, 3.5)]
    score = _make_score(hits)
    score["chords"][0]["end_beat"] = 2
    score["chords"].insert(1, {"name": "G/B", "root": 7, "quality": "maj", "bass": 11,
                               "start_beat": 2, "end_beat": 4})
    tab = GuitarArranger().arrange(score)
    assert [item for item in _rhythm(tab, 0) if item[1]] == _rhythm(tab, 1)
    anchor = next(e for e in tab["events"] if e["start_tick"] == 8)
    assert [(p["string"], p["fret"]) for p in anchor["positions"]] == [(5, 2)]
    for event in tab["events"]:
        chord = next(c for c in tab["chords"] if c["start_tick"] <= event["start_tick"] < c["end_tick"])
        assert event["start_tick"] + event["dur_ticks"] <= chord["end_tick"]
        _, grip = get_chord_voicing(chord["name"])
        assert all(grip[p["string"]] == p["fret"] for p in event["positions"])


def test_every_template_covers_its_meter_and_uses_only_the_selected_grip():
    for pattern in (*SINGABLE_TEMPLATES, *BUILD_UP.values(), *ENTRY_CUE.values()):
        assert pattern.steps[0] == 0 and pattern.density > 0 and pattern.voicing_intensity >= 1
        end = 8 + len(pattern.grid)
        for name in ("C", "G/B", "D/F#", "Bm7b5", "E", "F"):
            events = _render_pattern(pattern, 8, [(8, end, name)])
            assert events[0]["start_tick"] == 8
            assert [e["start_tick"] + e["dur_ticks"] for e in events] == [
                e["start_tick"] for e in events[1:]
            ] + [end]
            _, grip = get_chord_voicing(name)
            for e in events:
                assert e["positions"] and len({p["string"] for p in e["positions"]}) == len(e["positions"])
                assert all(p.get("dead") or grip[p["string"]] == p["fret"] for p in e["positions"])


def test_hand_position_is_stable_through_open_strings_and_nearby_frets():
    assert count_hand_shifts([[3, 0], [1], [2, 4], [0]]) == 0
    assert count_hand_shifts([[2, 3], [5], [0], [9], [0, 1]]) == 2


def test_stability_cost_avoids_repeated_hand_shifts_for_a_chromatic_progression():
    roots = (0, 1, 2, 10)
    score = _make_score([])
    for chord, root in zip(score["chords"], roots):
        chord.update(name=PITCH_NAMES[root], root=root, quality="maj")
    default = choose_capo(0, "major", chords=score["chords"])["capo"]
    grips = [get_chord_voicing(transpose_chord_name(root, "maj", default))[1] for root in roots]
    assert count_hand_shifts(grip.values() for grip in grips) == 2
    tab = GuitarArranger().arrange(score)
    assert tab["meta"]["capo"] == 0
    assert evaluate_singable(tab)["hand_shifts_per_bar"] == 0


@pytest.mark.parametrize("change", [3.75, 4.25])
def test_one_sixteenth_either_side_of_a_barline_is_never_dropped(change):
    score = _make_score([])
    score["chords"][0]["end_beat"] = score["chords"][1]["start_beat"] = change
    tab = GuitarArranger().arrange(score)
    assert tab["bar_chords"][int(change // 4)]["display"] == "C G"
    for track in tab["tracks"][:2]:
        events = track["events"]
        assert any(e["start_tick"] == change * 4 for e in events)
        assert [e["start_tick"] + e["dur_ticks"] for e in events] == [
            e["start_tick"] for e in events[1:]
        ] + [64]
    assert evaluate_singable(tab)["unintended_rest_ratio"] == 0


def test_chord_tones_and_bass_survive_revoicing_in_all_keys():
    for root, name in enumerate(PITCH_NAMES):
        for suffix, intervals in (("m7b5", {0, 3, 6, 10}), ("sus4", {0, 5, 7}), ("sus2", {0, 2, 7})):
            bass, shape = get_chord_voicing(name + suffix)
            assert (STANDARD_STRING_MIDI[bass] + shape[bass]) % 12 == root
            assert {(STANDARD_STRING_MIDI[s] + f - root) % 12 for s, f in shape.items()} == intervals
            frets = [f for f in shape.values() if f]
            assert max(frets) - min(frets) <= 4
    bass, shape = get_chord_voicing("F/G")
    assert (STANDARD_STRING_MIDI[bass] + shape[bass]) % 12 == 7
    assert {(STANDARD_STRING_MIDI[s] + f) % 12 for s, f in shape.items()} == {0, 5, 7, 9}


def test_all_upstrokes_require_consistent_direction_evidence_across_the_section():
    score = _make_score([_hit(t, direction="bu") for t in range(16)])
    tab = GuitarArranger().arrange(score)
    assert all(direction == "bu" for _, direction in _rhythm(tab, 0))
    assert "四分上扫" in tab["meta"]["practice_guide"]["verse_pattern"]


def test_upstroke_votes_can_be_weaker_on_some_beats_but_cannot_contradict_them():
    hits = [_hit(t, direction="bu" if t % 4 < 2 else None) for t in range(32)]
    score = _make_score(hits, bars=8)
    groove = score["meta"]["accompaniment_groove"]
    groove["strums"] = [
        {"onset_beat": t, "strength": 0.7, "centroid_delta": -0.05} for t in range(32)
    ]
    assert {stroke for _, stroke in _rhythm(GuitarArranger().arrange(score), 0)} == {"bu"}
    for hit in hits[3::4]:
        hit["direction"] = "bd"
    assert _rhythm(GuitarArranger().arrange(score), 0)[-1] == (12, "bd")


def test_pattern_override_is_independent_of_recorded_strums():
    score = _make_score([_hit(t) for t in range(16)])
    pattern = GuitarArranger().arrange(score, arrangement_mode="pattern")
    guide = pattern["meta"]["practice_guide"]
    assert guide["arrangement_mode"] == "pattern" and "phrases" not in guide and "source_bars" not in guide
    assert all(brush is None for _, brush in _rhythm(pattern, 0))


def test_metrics_use_rendered_rhythm_and_duration_not_template_labels():
    tab = GuitarArranger().arrange(_make_score([]))
    assert evaluate_singable(tab) == {
        "pattern_reuse_rate": 1, "unintended_rest_ratio": 0,
        "common_chord_ratio": 1, "hand_shifts_per_bar": 0,
    }
    # One changed rhythm with the same label, a two-tick hole, and a
    # high-position detour. A chord lasting half a bar gets half the weight.
    tab["events"][8]["brush_type"] = "bu"
    tab["events"][8]["positions"] = [{"string": 2, "fret": 9}]
    tab["events"][0]["dur_ticks"] -= 1
    tab["events"][1]["dur_ticks"] -= 1
    tab["chords"][0]["start_tick"] = 8
    tab["chords"].insert(0, {"name": "Abm", "start_tick": 0, "end_tick": 8})
    assert evaluate_singable(tab) == {
        "pattern_reuse_rate": 1 / 3, "unintended_rest_ratio": 2 / 64,
        "common_chord_ratio": 7 / 8, "hand_shifts_per_bar": 0.5,
    }


def test_pickup_and_silent_bars_are_intentional_but_an_empty_sounding_bar_counts():
    score = _make_score([], beat_energy=[0.5] * 2 + [0.0] * 4 + [0.5] * 10)
    score["meta"]["bar_beat_starts"] = [2, 6, 10, 14]
    score["chords"] = [{**score["chords"][0], "end_beat": 14}]
    tab = GuitarArranger().arrange(score)
    assert tab["meta"]["pickup_ticks"] == 8
    assert tab["events"][0]["start_tick"] == 8
    assert not _rhythm(tab, 1) and tab["bar_chords"][1]["silent"]
    assert evaluate_singable(tab)["unintended_rest_ratio"] == 0
    tab["tracks"][0]["events"] = [e for e in tab["events"] if e["start_tick"] < 48]
    assert evaluate_singable(tab)["unintended_rest_ratio"] == 16 / 40
    assert evaluate_singable(tab)["pattern_reuse_rate"] is None
    tab["tracks"][0]["events"][-1]["dur_ticks"] += 16
    assert evaluate_singable(tab)["unintended_rest_ratio"] == 0

