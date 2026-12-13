"""Opt-in real CPU tests. No network calls or private recordings are needed."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from generate_test_songs import generate_all, generate_loose_arpeggio

from pipeline import run_pipeline
from stages.sep.model import prepare_model
from utils_io import ensure_ffmpeg_in_path, load_json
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
                ],
                check=True,
                timeout=60,
            )
        again = run_pipeline(**params, job_id=f"repeat_{index}", create_viewer=False)
        assert again["cache_hit"] and again["bar_chords"] == result["bar_chords"]
        assert "viewer_html" not in again["files"]
        if skip and index == 0:
            # Missing stem, intact manifest. This must rebuild rather than reusing a bad cache.
            stem = cache / result["fingerprint"] / "stems" / "guitar.wav"
            stem.unlink()
            rebuilt = run_pipeline(**params, job_id="rebuilt", create_viewer=False)
            assert not rebuilt["cache_hit"] and stem.is_file()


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
