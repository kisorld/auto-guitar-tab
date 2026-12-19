"""Regression tests for measured accompaniment and its exported rhythm."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generate_test_songs import generate_folk_strumming

from arrangers.guitar import (
    STANDARD_STRING_MIDI,
    GuitarArranger,
    _accompaniment_bars,
    choose_capo,
    enrich_melody_with_chord_tones,
)
from exporters.alphatex import export_alphatex
from scripts.evaluate_guitarset import _f1, _reference, _strum_reference, evaluate
from stages.amt import accompaniment, select_track
from stages.amt.accompaniment import (
    _attacked_pitches,
    _backing_pulses,
    combine_pulses,
    extract_attacks,
    restore_plucked_notes,
)
from stages.amt.build_score import build_score_json
from stages.amt.harmony import decode_chords_viterbi
from stages.amt.transcribe import _extract_skyline_melody
from stages.sep.beats import _beats_with_librosa, _stable_pulse
from utils_io import load_config, read_wav_safe, save_json

ROOT = Path(__file__).resolve().parents[1]


def _hit(start, *pitches, length=0.25, strength=0.7, **kw):
    return dict(onset_beat=start, end_beat=start + length, pitches=list(pitches), strength=strength, **kw)


def _frames():
    return {"time": np.arange(200) / 100, "note": np.zeros((200, 88)), "onset": np.zeros((200, 88))}


def _score(hits):
    return {
        "meta": {
            "title": "伴奏节奏测试", "mode": "LEAD", "time_signature": [4, 4], "bpm": 100,
            "key_root": 0, "key_mode": "major", "tab_source": "vocals",
            "beats": [i * 0.6 for i in range(9)], "downbeats": [0.0, 2.4, 4.8],
            "accompaniment_groove": {"primary_source": "guitar", "attacks": hits},
        },
        "chords": [
            {"start_beat": 0, "end_beat": 4, "root": 0, "quality": "maj", "name": "C"},
            {"start_beat": 4, "end_beat": 8, "root": 9, "quality": "min", "name": "Am"},
        ],
        "tracks": [{"notes": [{"pitch": 64, "onset_beat": 1.0, "dur_beats": 1.0, "velocity": 0.7}]}],
    }


def _check_playback(tab, folder):
    path = folder / "score.atex"
    tex = export_alphatex(tab, path)
    if shutil.which("node"):
        data = folder / "arranged_guitar.json"
        save_json(data, tab)
        subprocess.run([
            "node", ROOT / "tests/check_playback.cjs", path,
            str(tab["meta"]["num_bars"]), ROOT / "web/soundfonts", data,
        ], check=True, timeout=60)
    return tex


def test_strummed_notes_are_scored_once_and_pitch_is_not_assumed():
    notes = [{"time": t, "value": n} for t, n in [(0, 48), (0.045, 55), (0.08, 60)]]
    reference = _reference([{"namespace": "note_midi", "data": notes}])
    assert reference == [(0, {48, 55}), (0.08, {60})]
    assert _f1(reference, [(0, {48, 55}), (0.08, {61})]) == (1, 2 / 3)
    assert _f1(reference, [(0.04, {48, 55})]) == (2 / 3, 4 / 5)


def test_direction_f1_requires_both_a_brush_at_the_right_time_and_the_right_direction(tmp_path):
    score = _score([_hit(t, 48, 55, 64) for t in range(8)])
    tab = GuitarArranger().arrange(score, arrangement_mode="singable")
    labels = tmp_path / "recording.strums"
    labels.write_text("".join(f"{t * 0.6}\tD\tC-major\n" for t in range(8)), encoding="utf-8")
    reference = _strum_reference(labels)
    tab["tracks"][0]["events"][0]["brush_type"] = "bu"
    result = evaluate([], score, tab, strums=reference)
    assert result["strum_onset_f1"] == result["onset_f1"] == 1
    assert result["strum_direction_f1"] == 7 / 8
    tab["tracks"][0]["events"][1]["brush_type"] = None
    result = evaluate([], score, tab, strums=reference)
    assert result["onset_f1"] == 1
    assert result["strum_onset_f1"] == 14 / 15 and result["strum_direction_f1"] == 12 / 15


def test_attack_evidence_separates_partials_from_new_strings():
    f = _frames()
    f["note"][:, 59 - 21] = 0.95  # already ringing
    for pitch, amp in ((45, 0.92), (57, 0.56)):
        f["onset"][50, pitch - 21] = amp
        f["note"][50:75, pitch - 21] = amp
    assert _attacked_pitches(f, 0.5)[0] == [45]
    f["note"][50:75, 57 - 21] = 0.9
    f["onset"][52, 57 - 21] = 0.9
    assert set(_attacked_pitches(f, 0.5)[0]) == {45, 57}
    f["note"][56:75, 64 - 21] = 0.86  # last string of a slow brush
    f["onset"][56, 64 - 21] = 0.9
    f["note"][58:75, 67 - 21] = 0.9  # a separate pick
    f["onset"][58, 67 - 21] = 0.9
    pitches, _, direction = _attacked_pitches(f, 0.5)
    assert set(pitches) == {45, 57, 64} and direction == "bd"


def _brush_audio():
    sr = 22050
    t = np.arange(round(sr * 0.18)) / sr
    y = np.zeros(2 * sr, dtype=np.float32)
    frequencies = [120, 260, 460, 660, 980]
    for index, start in enumerate([0.10, 0.60, 1.10, 1.60]):
        for j, freq in enumerate(frequencies if index % 2 == 0 else frequencies[::-1]):
            offset = round((start + j * 0.012) * sr)
            y[offset:offset + len(t)] += 0.22 * np.sin(2 * np.pi * freq * t) * np.exp(-8 * t)
    return y, sr


def test_spectral_brushes_survive_without_basic_pitch_and_follow_local_beats(tmp_path):
    y, sr = _brush_audio()
    groove = {}
    assert extract_attacks(y, sr, _frames(), "guitar", strumming=groove) == []
    assert groove["strum_detector"] == "rules"
    hits = groove["strums"]
    assert [h["onset_s"] for h in hits] == pytest.approx([0.1, 0.6, 1.1, 1.6], abs=0.025)
    assert [h["centroid_delta"] > 0 for h in hits] == [True, False, True, False]
    score = build_score_json(
        "brushes", {"beats": [0, 0.5, 1.5, 2], "downbeats": [0], "bpm": 96,
                    "time_signature": [4, 4], "duration_s": 2},
        {"mode": "LEAD", "tab_source": "vocals", "harmony_source": "guitar", "accompaniment_groove": groove},
        [], {"key": {"name": "C", "root": 0, "mode": "major"}, "chords": []}, tmp_path / "score.json",
    )
    mapped = score["meta"]["accompaniment_groove"]["strums"]
    assert [h["onset_beat"] for h in mapped] == pytest.approx([0.2, 1.1, 1.6, 2.2], abs=0.04)
    assert "onset_beat" not in hits[0]


def test_optional_strum_model_reuses_log_mel_and_falls_back_on_bad_output(monkeypatch, caplog):
    y, sr = _brush_audio()
    calls = []

    class Session:
        name = "features"

        def get_inputs(self):
            return [self]

        def run(self, outputs, inputs):
            mel = inputs[self.name]
            calls.append(mel.shape)
            assert mel.shape[0] == 1 and mel.shape[2] == 96 and mel.dtype == np.float32
            result = np.zeros((1, mel.shape[1], 2))
            result[0, 16, 0], result[0, 66, 1] = 0.8, 0.9
            return [result if len(calls) == 1 else result[:, :, :1]]

    monkeypatch.setattr(accompaniment, "_strum_session", lambda path: Session())
    groove = {}
    extract_attacks(y, sr, _frames(), "guitar", strumming=groove)
    assert not calls
    rules = groove["strums"]
    extract_attacks(y, sr, _frames(), "guitar", strumming=groove, strum_model="example.onnx")
    assert groove["strum_detector"] == "onnx"
    assert [h["direction"] for h in groove["strums"]] == ["bd", "bu"]
    assert [h["onset_s"] for h in groove["strums"]] == pytest.approx([0.1, 0.6], abs=0.01)
    extract_attacks(y, sr, _frames(), "guitar", strumming=groove, strum_model="example.onnx")
    assert groove == {"strums": rules, "strum_detector": "rules"}
    assert "改用频谱规则" in caplog.text


def test_follow_brush_weighs_beat_and_centroid_without_adding_or_retiming_notes():
    score = _score([_hit(t, 48, 55, 64) for t in (0, 0.5, 1, 1.5)])
    score["meta"]["accompaniment_groove"]["strums"] = [
        {"onset_beat": t, "strength": 0.9, "centroid_delta": delta}
        for t, delta in ((0, -0.03), (0.5, 0.03), (1, -0.3), (1.5, 0.3), (3.5, -0.3))
    ]
    tab = GuitarArranger().arrange(score, arrangement_mode="follow")
    measured = [e for e in tab["events"] if e["start_tick"] < 16]
    assert [(e["start_tick"], e["brush_type"]) for e in measured] == [(0, "bd"), (2, "bu"), (4, "bu"), (6, "bd")]


def test_pluck_detector_preserves_repeats_accents_and_releases():
    sr = 22050
    f = _frames()
    y = np.zeros(2 * sr, dtype=np.float32)
    assert not extract_attacks(y, sr, f, "guitar")
    for index, amp in ((0, 0.9), (50, 0.25), (125, 0.6)):
        i = int(index * sr / 100)
        t = np.arange(round(sr * 0.24)) / sr
        y[i:i + len(t)] = amp * np.sin(220 * 2 * np.pi * t) * np.exp(-6 * t)
        f["onset"][index, 57 - 21] = 0.9
        f["note"][index:index + 24, 57 - 21] = 0.88
    hits = extract_attacks(y, sr, f, "guitar")
    assert [a["onset_s"] for a in hits] == pytest.approx([0, 0.5, 1.25], abs=0.025)
    assert hits[0]["strength"] > hits[2]["strength"] > hits[1]["strength"]
    assert hits[1]["offset_s"] < 0.85
    notes = [
        dict(pitch=57, onset_s=0, offset_s=1.5, velocity=0.6),
        dict(pitch=59, onset_s=0.9, offset_s=1.15, velocity=0.7),
    ]
    restored = restore_plucked_notes(notes, hits, 4)
    assert [n["pitch"] for n in restored] == [57, 57, 59, 57]
    assert restored[0]["offset_s"] <= restored[1]["onset_s"]
    assert notes[0]["offset_s"] == 1.5


def test_releasing_top_string_does_not_retrigger_bass():
    notes = [
        dict(pitch=48, onset_s=0, offset_s=2.2, velocity=0.6),
        dict(pitch=64, onset_s=1, offset_s=2, velocity=0.7),
    ]
    assert [s["pitch"] for s in _extract_skyline_melody(notes, 0.1)] == [48, 64]


def test_local_source_changes_do_not_mix_vocals_or_repeat_inference(monkeypatch, tmp_path):
    def wave(levels):
        return np.repeat(np.array(levels, dtype=np.float32), 10)

    waves = {
        "guitar": wave([1, 0.1, 1, 0.01, 0.01, 0, 0, 0]),
        "piano": wave([0.9, 1, 1, 1, 1, 0, 0, 0]),
        "bass": wave([1] * 8),
        "vocals": wave([1] * 8),
        "other": wave([0, 0, 0, 0, 0, 1, 1, 0.001]),
    }
    calls = []

    def predict(path, cfg):
        calls.append(path.stem)
        return [], {}

    monkeypatch.setattr(select_track, "predict_instrument", predict)
    monkeypatch.setattr(select_track, "extract_attacks", lambda *args: [dict(onset_s=i + 0.25) for i in range(8)])
    cache = {}
    groove = select_track._measure_accompaniment(waves, 10, tmp_path, {}, cache)
    assert calls == list(cache) == ["guitar", "piano", "other"]
    assert [h["source"] for h in groove["attacks"]] == ["guitar"] * 3 + ["piano"] * 2 + ["other"] * 2


def test_capo_retains_the_actual_tonic_and_recurring_low_e():
    chords = [
        dict(start_beat=4 * i, end_beat=4 * i + 4, root=root, quality="maj")
        for i, root in enumerate((4, 9, 4, 11, 9, 4))
    ]
    assert choose_capo(4, "major", chords=chords)["original_key"] == "E major"
    plan = choose_capo(4, "major", chords=chords, bass_headroom=[0, 7, 12, 16] * 8)
    assert plan["capo"] == 0 and plan["shape_key"] == "E"


def _force_follow(monkeypatch):
    config = load_config()
    config["guitar"] = {**config["guitar"], "arrangement_mode": "follow", "follow_accompaniment": True}
    monkeypatch.setattr("arrangers.guitar.load_config", lambda: config)


def test_secondary_stem_needs_repeated_transients_and_cannot_replace_guitar(monkeypatch):
    _force_follow(monkeypatch)
    times = np.arange(801) / 100
    flux = np.zeros_like(times)
    rms = np.ones_like(times) * 0.1
    beats = np.arange(0, 8.1, 0.5)
    flux[50] = 1
    assert not _backing_pulses(times, flux, rms, beats, "piano")
    flux[::50] = 1
    pulses = _backing_pulses(times, flux, rms, beats, "piano")
    assert [p["onset_beat"] for p in pulses] == list(range(16))
    score = _score([_hit(1, 61)])
    score["meta"]["accompaniment_groove"]["pulses"] = pulses
    events = GuitarArranger().arrange(score)["events"]
    assert [e["start_tick"] for e in events] == list(range(0, 32, 4))
    p = events[1]["positions"][0]
    assert STANDARD_STRING_MIDI[p["string"]] + p["fret"] == 61


def test_quiet_pulses_require_independent_nearby_evidence():
    def pulse(beat, source, quiet=False):
        return _hit(beat, source=source, pulse=True, quiet=quiet)

    quiet = [pulse(beat, "piano", True) for beat in (0.5, 1.5, 6.5)]
    assert not combine_pulses(quiet)
    assert combine_pulses(quiet + [pulse(1, "guitar")]) == [pulse(1, "guitar")]
    same = [pulse(0, "piano"), pulse(1, "piano")]
    assert combine_pulses(quiet + same) == same
    backing = [pulse(0, "other"), pulse(0, "guitar"), pulse(1, "guitar")]
    assert [p["onset_beat"] for p in combine_pulses(quiet + backing)] == [0, 0.5, 1, 1.5]


def test_chord_transition_does_not_pull_first_strum_into_silence():
    chroma = np.zeros((12, 12))
    chroma[[0, 4, 7], 4:] = 1
    chords = decode_chords_viterbi(
        chroma, np.array([0.0001] * 4 + [1.0] * 8), {"root": 0, "mode": "major", "name": "C major"},
        first_bar_beat_idx=1, bar_beat_starts=[1, 5, 9],
    )
    assert chords[0]["start_beat"] == 4


def test_local_beat_intervals_and_pickup(tmp_path):
    attack = dict(onset_s=0.875, offset_s=1.25, pitches=[48], strength=0.8)
    info = {"mode": "LEAD", "tab_source": "vocals", "harmony_source": "accompaniment_mix",
            "accompaniment_groove": {"primary_source": "guitar", "attacks": [attack]}}
    score = build_score_json(
        "pickup", {"beats": [0, 0.5, 1.25, 2], "downbeats": [1.25], "bpm": 96,
                   "time_signature": [4, 4], "duration_s": 2},
        info, [], {"key": {"name": "C", "root": 0, "mode": "major"}, "chords": []}, tmp_path / "score.json",
    )
    groove = score["meta"]["accompaniment_groove"]
    assert groove["attacks"][0]["onset_beat"] == 1.5
    assert "onset_beat" not in attack
    specs = [dict(bar_idx=0, start_tick=0, end_tick=16)]
    chord = [dict(start_tick=8, end_tick=16, name="C")]
    bars, scale = _accompaniment_bars(groove, chord, specs, 2, 0, load_config()["guitar"], False)
    assert scale == 1 and [e["start_tick"] for e in bars[0]] == [14]


def test_guitar_keeps_inversion_syncopation_mutes_and_rests(monkeypatch):
    _force_follow(monkeypatch)
    hits = [
        _hit(0, 52, 60, 67, strength=0.88, direction="bu"), _hit(0.1, 48, strength=0.2),
        _hit(0.75, 55, strength=0.32), _hit(1.5, dead=True),
        _hit(3.25, 57, 60, palm_mute=True), _hit(4.5, 45, length=1.5),
    ]
    arranged = GuitarArranger().arrange(_score(hits))
    assert arranged["meta"]["practice_guide"]["source_bars"] == 2
    main, finger, solo = arranged["tracks"]
    events = main["events"]
    assert [e["start_tick"] for e in events] == [0, 3, 6, 13, 18]
    assert [e["dur_ticks"] for e in events] == [1, 1, 1, 1, 6]
    assert events[0]["brush_type"] == "bu"
    assert events[0]["dynamics"] == "f" and events[1]["dynamics"] == "p"
    assert all(p["dead"] for p in events[2]["positions"])
    assert all(p["palm_mute"] for p in events[3]["positions"])
    assert set(STANDARD_STRING_MIDI[p["string"]] + p["fret"] for p in events[0]["positions"]) == {52, 60, 67}
    assert all(ev.get("brush_type") not in {"bu", "bd"} for ev in finger["events"])
    assert solo["events"]


def test_missing_or_unreliable_attacks_retain_the_practice_pattern():
    baseline = GuitarArranger().arrange(_score([]))
    unclear = GuitarArranger().arrange(_score([_hit(0.5), _hit(3.5)]))
    assert unclear["events"] == baseline["events"]
    assert "source_bars" not in unclear["meta"]["practice_guide"]
    groove = {"primary_source": "guitar", "attacks": [_hit(1.25, 55)]}
    assert _accompaniment_bars(groove, [], [], 0, 0, {"follow_accompaniment": False}, False) == ({}, 1)


def test_disabling_follow_ignores_saved_attack_metadata(monkeypatch):
    config = load_config()
    config["guitar"] = {**config["guitar"], "follow_accompaniment": False}
    monkeypatch.setattr("arrangers.guitar.load_config", lambda: config)
    baseline = GuitarArranger().arrange(_score([]))
    saved = GuitarArranger().arrange(_score([_hit(0.75, 40), _hit(8.25, 40)]))
    assert saved["events"] == baseline["events"]
    assert saved["meta"]["bar_specs"] == baseline["meta"]["bar_specs"]
    assert "source_bars" not in saved["meta"]["practice_guide"]


def test_sustained_chord_and_silent_bar_do_not_trigger_a_new_pattern(monkeypatch):
    _force_follow(monkeypatch)
    score = _score([_hit(0, 48, 55, 64, length=8)])
    score["chords"] = [{**score["chords"][0], "end_beat": 8}]
    tab = GuitarArranger().arrange(score)
    assert [(e["start_tick"], e["dur_ticks"]) for e in tab["events"]] == [(0, 32)]
    assert "-." in export_alphatex(tab)
    score = _score([_hit(0, 48, length=1)])
    score["meta"]["beat_energy"] = [1, 0.2, 0.1, 0.05, 0, 0, 0, 0]
    assert len(GuitarArranger().arrange(score)["events"]) == 1


def test_trailing_silence_is_trimmed_but_quiet_outro_is_kept(monkeypatch):
    _force_follow(monkeypatch)
    score = _score([_hit(0, 48), _hit(4, 45)])
    score["meta"].update(beats=[i * 0.6 for i in range(25)], bar_beat_starts=list(range(0, 25, 4)))
    assert GuitarArranger().arrange(score)["meta"]["num_bars"] == 2
    score["meta"]["accompaniment_groove"]["attacks"].append(_hit(9, 52, strength=0.24))
    result = GuitarArranger().arrange(score)
    assert result["meta"]["num_bars"] == 3
    assert result["events"][-1]["start_tick"] == 36


def test_bass_tie_cannot_jump_over_a_rest():
    melody = [
        {"start_tick": t, "dur_ticks": 2, "positions": [{"string": 1, "fret": 0}]}
        for t in (0, 2, 6)
    ]
    events = enrich_melody_with_chord_tones(melody, [dict(name="C", start_tick=0, end_tick=16)], 1, 16)
    assert any(p.get("tied_hold") for p in events[1]["positions"])
    assert len(events[2]["positions"]) == 1


def test_keyboard_register_and_guitar_passing_note_in_short_bars():
    hits = [_hit(0, 74, source="piano"), _hit(1.5, 52, source="piano"), _hit(2.5, 61, source="guitar")]
    specs = [dict(bar_idx=0, start_tick=0, end_tick=8), dict(bar_idx=1, start_tick=8, end_tick=20)]
    chords = [dict(start_tick=0, end_tick=20, name="C/E")]
    groove = {"primary_source": "piano", "attacks": hits}
    bars, _ = _accompaniment_bars(groove, chords, specs, 0, 0, load_config()["guitar"], False)
    assert [len(e["positions"]) for e in bars[0]] == [2, 1]
    assert bars[0][0]["positions"][-1]["string"] == 6
    pos = bars[1][0]["positions"][0]
    assert STANDARD_STRING_MIDI[pos["string"]] + pos["fret"] == 61


def test_keyboard_dyad_keeps_interval_on_two_strings_after_capo():
    hits = [_hit(0, 78, 74, source="piano"), _hit(1.5, 57, 66, source="piano")]
    bars, _ = _accompaniment_bars(
        {"attacks": hits}, [dict(start_tick=0, end_tick=16, name="C")],
        [dict(bar_idx=0, start_tick=0, end_tick=16)], 0, 2, load_config()["guitar"], False,
    )
    for event, expected in zip(bars[0], [[62, 66], [57, 66]], strict=True):
        assert "brush_type" not in event
        assert len({p["string"] for p in event["positions"]}) == 2
        assert sorted(STANDARD_STRING_MIDI[p["string"]] + p["fret"] + 2 for p in event["positions"]) == expected


def test_triplets_straight_sixteenths_and_rests_play_in_time(tmp_path, monkeypatch):
    _force_follow(monkeypatch)
    hits = [
        _hit(0, 48, length=1/3), _hit(2/3, 55, length=1/3), _hit(1 + 1/3, 60, length=1/3),
        _hit(1 + 2/3, 64, length=1/3), _hit(4, 45), _hit(4.25, 52), _hit(6.75, 57),
    ]
    arranged = GuitarArranger().arrange(_score(hits))
    assert arranged["meta"]["ticks_per_beat"] == 12
    assert [e["start_tick"] for e in arranged["events"]] == [0, 8, 16, 20, 48, 51, 81]
    assert arranged["chords"][1]["start_tick"] == 48
    tex = _check_playback(arranged, tmp_path)
    assert "tu 3" in tex


def test_original_mode_uses_triplets_without_filling_deliberate_rests():
    score = _score([])
    score["meta"].update(mode="ORIGINAL", tab_source="guitar")
    score["tracks"][0]["notes"] = [
        dict(pitch=60, onset_beat=onset, dur_beats=duration, pluck={"detached": True}, velocity=0.75)
        for onset, duration in ((0, 1/3), (2/3, 1/3), (1 + 1/3, 1/3), (3.94, 0.125), (4.5, 0.25))
    ]
    arr = GuitarArranger().arrange(score)
    assert [(e["start_tick"], e["dur_ticks"]) for e in arr["events"]] == [(0, 4), (8, 4), (16, 4), (48, 3), (54, 3)]
    assert "tu 3" in export_alphatex(arr)


def test_pulse_follows_stable_recording_and_rejects_tempo_change():
    fps = 100
    envelope = np.zeros(40 * fps)
    times = np.arange(0, 40, 60 / 107 / 2)
    envelope[np.round(times * fps).astype(int)] = np.where(np.arange(len(times)) % 2, 0.7, 1.0)
    stable = _stable_pulse(envelope, fps, 1, 108.0, starts_active=True)
    assert stable and 60 / stable[0] == pytest.approx(107, abs=0.2)
    assert stable[1] == 0.0
    envelope[20 * fps:] = 0
    envelope[20 * fps::40] = 1.0
    assert _stable_pulse(envelope, fps, 1, 108.0, starts_active=True) is None


def test_mic_click_before_strumming_does_not_pull_the_pulse_to_zero(tmp_path):
    y, sr = read_wav_safe(generate_folk_strumming(tmp_path), target_sr=22050, mono=True)
    samples = np.pad(y, (round(0.45 * sr), 0))
    samples[30] = 0.2 * np.max(y)
    beats, _, _ = _beats_with_librosa(samples, sr)
    assert beats[:4] == pytest.approx(0.45 + np.arange(4) * 60 / 96, abs=0.035)


@pytest.mark.parametrize(("bpm", "division", "prior", "accents"), [
    (96, 4, 128, [1, .5, 0, .8, .1, .4, .6, .4, .7, 0, .9, .25, .6, .3, .95, .6]),
    (72, 3, 108, [1, .5, .1, 1, .6, .4, .8, .75, .8, .6, .5, .7]),
    (180, 3, 90, [.95, 0, .3, .8, 0, .1, .9, 0, .6, 1, 0, .2]),
    (84, 1, 84, [1, 0, 0, .8]),
])
def test_pulse_disambiguates_repeating_accents(bpm, division, prior, accents):
    fps = 100
    envelope = np.zeros(32 * fps)
    times = np.arange(0, 32 - 1 / fps, 60 / bpm / division)
    envelope[np.rint(times * fps).astype(int)] = np.resize(accents, len(times))
    pulse = _stable_pulse(envelope, fps, 1, prior, starts_active=True)
    assert pulse and 60 / pulse[0] == pytest.approx(bpm, abs=0.2)
    assert pulse[2] == (division == 3)


def test_playback_retains_fractional_bpm_and_sustained_changes(tmp_path):
    score = _score([_hit(i, 48) for i in range(32)])
    score["chords"] = [{**score["chords"][0], "end_beat": 32}]
    beats = np.r_[0, np.cumsum([60 / 89.5] * 16 + [60 / 110] * 16)]
    score["meta"].update(bpm=100, beats=beats.tolist(), downbeats=beats[::4].tolist())
    arr = GuitarArranger().arrange(score)
    bars = arr["meta"]["bar_specs"]
    assert [(i, bar["tempo"]) for i, bar in enumerate(bars) if "tempo" in bar] == [(0, 89.5), (4, 110)]
    tex = _check_playback(arr, tmp_path)
    assert tex.count(r"\tempo") == 2
    assert r"\tempo 89.5" in tex and r"\tempo 110" in tex
    # Ordinary frame jitter must not produce dozens of tempo marks.
    steady = np.arange(33) * 60 / 93.5 + 0.015 * np.sin(np.arange(33))
    score["meta"].update(bpm=93.5, beats=steady.tolist(), downbeats=steady[::4].tolist())
    arr = GuitarArranger().arrange(score)
    assert not any("tempo" in b for b in arr["meta"]["bar_specs"])
    assert r"\tempo 93.5" in export_alphatex(arr)
