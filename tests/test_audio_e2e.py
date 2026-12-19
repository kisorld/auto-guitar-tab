"""Opt-in real CPU tests. No network calls or private recordings are needed."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from generate_test_songs import (
    generate_all,
    generate_folk_strumming,
    generate_loose_arpeggio,
    generate_syncopated,
)

from arrangers.guitar import STANDARD_STRING_MIDI
from pipeline import run_pipeline
from scripts.evaluate_guitarset import evaluate_singable
from stages.sep.model import prepare_model
from utils_io import ensure_ffmpeg_in_path, load_json, save_json
from web.examples import example_audio

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.audio,
    pytest.mark.skipif(os.getenv("AGT_TEST_AUDIO") != "1", reason="set AGT_TEST_AUDIO=1 for real CPU tests"),
]


def test_real_transcription_separation_export_and_cache(tmp_path):
    prepare_model(download=False)
    solo, song = generate_all(tmp_path / "中文 录音")
    sample = tmp_path / "山间晨光.wav"
    sample.write_bytes(example_audio())
    jobs = tmp_path / "曲谱"
    cache = tmp_path / "缓存"
    for index, (audio, skip, tempo, key, capo) in enumerate(
        [
            (solo, True, 120, "C major", 0),
            (song, False, 120, "Eb major", 3),
            (sample, True, 88, "C major", 0),
        ]
    ):
        progress = []
        params = dict(audio_path=audio, jobs_root=jobs, cache_root=cache, skip_separation=skip)
        result = run_pipeline(
            **params, job_id=f"song_{index}", progress_cb=lambda pct, msg: progress.append(pct)
        )
        assert progress == sorted(progress) and progress[-1] == 100
        if skip:
            assert load_json(jobs / f"song_{index}" / "beats.json")["backend"] == "regular_pulses"
        else:
            assert any(15 < value < 58 for value in progress)
        assert not (jobs / f"song_{index}" / ".separation-progress.json").exists()
        assert result["mode"] == ("ORIGINAL" if skip else "LEAD")
        assert not result["cache_hit"] and result["note_count"] > 0
        assert result["original_key"] == key and result["capo"] == capo
        assert result["bpm"] == pytest.approx(tempo, abs=0.5)
        assert result["num_bars"] == 4
        if skip:
            arranged = load_json(jobs / f"song_{index}" / "arranged_guitar.json")
            assert [e["start_tick"] for e in arranged["events"]] == list(range(0, 64, 2))
            assert all(len(e["positions"]) == 1 for e in arranged["events"])
        assert [bar["display"] for bar in result["bar_chords"]] == ["C", "Am", "F", "G"]
        assert Path(result["files"]["viewer_html"]).stat().st_size > 1_000_000
        assert str(tmp_path) not in str(load_json(Path(result["files"]["score_json"])))
        if shutil.which("node"):
            subprocess.run(
                [
                    "node",
                    ROOT / "tests/check_playback.cjs",
                    result["files"]["alphatex"],
                    "4",
                    ROOT / "web/soundfonts",
                    jobs / f"song_{index}" / "arranged_guitar.json",
                ],
                check=True,
                timeout=60,
            )
        again = run_pipeline(**params, job_id=f"repeat_{index}", create_viewer=False)
        assert again["cache_hit"] and again["bar_chords"] == result["bar_chords"]
        assert "viewer_html" not in again["files"]
        if skip:
            lead = run_pipeline(
                **params, job_id=f"lead_{index}", prefer_mode="lead", arrangement_mode="follow", create_viewer=False,
            )
            assert lead["cache_hit"] and lead["practice_guide"]["source_bars"] == 4
            practice = load_json(jobs / f"lead_{index}" / "arranged_guitar.json")
            assert practice["meta"]["num_bars"] == 4
            assert [e["start_tick"] for e in practice["events"]] == list(range(0, 64, 2))
            assert all(len(e["positions"]) == 1 for e in practice["events"])
            # Check sounding pitches, independent of the chosen string.
            for tab in (arranged, practice):
                pitches = [
                    STANDARD_STRING_MIDI[p["string"]] + p["fret"] + tab["meta"]["capo"]
                    for ev in tab["events"] for p in ev["positions"]
                ]
                assert pitches[::8] == [48, 45, 41, 43]
                if index == 0:
                    assert pitches[:8] == [48, 55, 60, 64, 60, 55, 60, 64]
                else:
                    assert pitches[:8] == [48, 55, 60, 55, 64, 55, 60, 55]
        if skip and index == 0:
            # A stale beat grid must not invalidate the much more expensive stems.
            folder = cache / result["fingerprint"]
            beat_file = folder / "beats.json"
            old = load_json(beat_file)
            old.pop("grid_version")
            old["bpm"] = 60
            save_json(beat_file, old)
            stem = folder / "stems" / "guitar.wav"
            modified = stem.stat().st_mtime_ns
            refreshed = run_pipeline(**params, job_id="refreshed", create_viewer=False)
            assert not refreshed["cache_hit"] and refreshed["bpm"] == 120
            assert stem.stat().st_mtime_ns == modified
            # Missing stem, intact manifest. This must rebuild rather than reusing a bad cache.
            stem.unlink()
            rebuilt = run_pipeline(**params, job_id="rebuilt", create_viewer=False)
            assert not rebuilt["cache_hit"] and stem.is_file()


def test_singable_strumming_from_audio_to_playable_tab(tmp_path):
    result = run_pipeline(
        generate_folk_strumming(tmp_path), job_id="folk", prefer_mode="lead", arrangement_mode="singable",
        skip_separation=True, jobs_root=tmp_path, cache_root=tmp_path / "cache", create_viewer=False,
    )
    guide = result["practice_guide"]
    assert guide["strum_detector"] == "rules"
    assert [p["pattern"] for p in guide["phrases"]] == ["folk", "folk"]
    assert [bar["display"] for bar in result["bar_chords"]] == ["C", "Am", "F", "G"] * 2
    path = tmp_path / "folk/arranged_guitar.json"
    tab = load_json(path)
    strokes = [(0, "bd"), (4, "bd"), (6, "bu"), (10, "bu"), (12, "bd"), (14, "bu")]
    assert [(e["start_tick"], e["brush_type"]) for e in tab["events"]] == [
        (16 * bar + t, direction) for bar in range(8) for t, direction in strokes
    ]
    assert evaluate_singable(tab)["unintended_rest_ratio"] == 0
    if shutil.which("node"):
        subprocess.run(
            ["node", ROOT / "tests/check_playback.cjs", result["files"]["alphatex"], "8", ROOT / "web/soundfonts", path],
            check=True, timeout=60,
        )


def test_syncopated_accompaniment_has_no_false_pickup_or_release(tmp_path):
    result = run_pipeline(
        generate_syncopated(tmp_path), job_id="sync", prefer_mode="lead", arrangement_mode="follow", skip_separation=True,
        jobs_root=tmp_path, cache_root=tmp_path / "cache", create_viewer=False,
    )
    assert result["bpm"] == pytest.approx(96, abs=0.5)
    assert [b["display"] for b in result["bar_chords"]] == ["C", "Am", "F", "G"]
    events = load_json(tmp_path / "sync/arranged_guitar.json")["events"]
    expected = [16 * i + st for i in range(3) for st in (0, 3, 6, 8, 11, 14)]
    assert [e["start_tick"] for e in events] == expected + [48, 51, 54, 56]
    assert len(events[-1]["positions"]) >= 3 and events[-1]["brush_type"] == "bd"
    assert events[0]["dur_ticks"] < 3 and len(events[2]["positions"]) == 2


def test_loose_arpeggio_with_silent_lead_and_tail(tmp_path):
    wav = generate_loose_arpeggio(tmp_path / "中文 录音")
    mp3 = wav.with_suffix(".mp3")
    subprocess.run(
        [ensure_ffmpeg_in_path(), "-v", "error", "-i", wav, "-c:a", "libmp3lame", "-b:a", "160k", mp3],
        check=True,
        timeout=30,
    )
    result = run_pipeline(
        mp3,
        job_id="loose",
        prefer_mode="guitar",
        skip_separation=True,
        jobs_root=tmp_path,
        cache_root=tmp_path / "cache",
    )
    grid = load_json(tmp_path / "loose" / "beats.json")
    assert grid["backend"] == "regular_pulses" and 0.25 < grid["beats"][0] < 0.4
    assert result["bpm"] == pytest.approx(90, abs=1)
    assert result["num_bars"] == 4 and result["note_count"] >= 24
    assert result["original_key"] == "D major" and result["capo"] == 2
    assert [bar["display"] for bar in result["bar_chords"]] == ["C", "G", "Am", "F"]
