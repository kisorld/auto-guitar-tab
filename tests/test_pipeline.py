"""Small real decoder tests and deterministic checks of the CPU pipeline."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from exporters.viewer import viewer_html
from pipeline import PipelineCancelled, _read_cache, _run_stages, _valid_beats, _valid_stems, run_pipeline
from stages.amt.harmony import _active_beat_count, decode_chords_viterbi
from stages.amt.preprocess import preprocess_audio
from stages.sep.beats import _regular_beat_grid, try_regular_beats
from stages.sep.model import FILENAME, prepare_model
from utils_io import AudioInputError, ensure_ffmpeg_in_path, load_json, save_json
from web.examples import example, example_audio


def clicks(times, sr=8000, ends=0.4):
    samples = np.zeros(round((times[-1] + ends) * sr), dtype=np.float32)
    for start in times:
        pos = round(start * sr)
        samples[pos : pos + 200] = 0.75
    return samples


@pytest.mark.parametrize("bpm", [60, 88, 120, 144])
def test_steady_pulses_do_not_add_or_lose_half_beats(bpm):
    times = np.arange(16) * 60 / bpm
    beats, strong = _regular_beat_grid(clicks(times, ends=0.2), 8000)
    assert np.allclose(beats, times, atol=0.01)
    assert np.allclose(strong, times[::4], atol=0.01)


def test_regular_tracker_rejects_silence_and_variable_tempo():
    assert _regular_beat_grid(np.zeros(80000), 8000) is None
    irregular = np.cumsum([0] + [0.4, 0.68, 0.39, 0.57] * 4)
    assert _regular_beat_grid(clicks(irregular), 8000) is None
    assert _regular_beat_grid(clicks(irregular), 8000, solo=True) is None


def test_solo_grid_starts_after_silence_and_respects_softer_intros(tmp_path):
    times = 1.45 + np.arange(16) * 0.5 + np.tile([0.01, -0.02, 0.02, -0.01], 4)
    audio = clicks(times, ends=3)
    path = tmp_path / "beats.json"
    assert try_regular_beats(audio, 8000, path)
    grid = load_json(path)
    assert grid["beats"][0] == grid["downbeats"][0] == pytest.approx(1.45, abs=0.04)
    assert grid["bpm"] == pytest.approx(120, abs=0.5)
    audio[1200:1600] = 0.12
    assert _regular_beat_grid(audio, 8000, solo=True) is None


def test_trailing_decay_and_soft_final_attack_are_distinct():
    frames = np.arange(0, 81, 20)
    rms = np.zeros(80)
    rms[:40] = 1.0
    rms[38:48] = np.linspace(0.5, 0.08, 10)
    assert _active_beat_count(rms, frames, 0.025) == 2
    rms[38:48] = [0.01, 0.01, 0.04, 0.08, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05]
    assert _active_beat_count(rms, frames, 0.025) == 3


def test_normalized_chroma_does_not_invent_chords_in_silence():
    chroma = np.zeros((12, 12))
    chroma[[0, 4, 7], :4] = 1
    chroma[[1, 5, 8], 4:8] = 1
    chroma[[5, 9, 0], 8:] = 1
    energy = np.repeat([1, 0.00001, 0.3], 4)
    chords = decode_chords_viterbi(chroma, energy, {"root": 0, "mode": "major"})
    assert [(c["name"], c["start_beat"], c["end_beat"]) for c in chords] == [("C", 0, 4), ("F", 8, 12)]


@pytest.mark.parametrize("extension", ["wav", "mp3", "flac", "m4a"])
def test_real_web_decoding_with_unicode_names(tmp_path, extension):
    wav = tmp_path / "原始 录音.wav"
    wav.write_bytes(example_audio())
    source = tmp_path / f"试听 ①.{extension}"
    subprocess.run(
        [ensure_ffmpeg_in_path(), "-v", "error", "-i", str(wav), "-t", "2", str(source)], check=True
    )
    output = preprocess_audio(source, tmp_path / "曲谱", duration_limit=3)
    assert output["sample_rate"] == 44100
    assert output["duration_s"] == pytest.approx(2, abs=0.05)
    assert sf.info(output["input_wav"]).channels == 2


def test_input_limits_and_cache_identity(tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(example_audio())
    with pytest.raises(AudioInputError, match="超过"):
        preprocess_audio(src, tmp_path / "full", duration_limit=2)
    preview = preprocess_audio(src, tmp_path / "preview", preview_seconds=2, duration_limit=2)
    assert preview["duration_s"] == 2
    again = preprocess_audio(src, tmp_path / "again", preview_seconds=2, duration_limit=2)
    skipped = preprocess_audio(src, tmp_path / "skip", preview_seconds=2, skip_separation=True)
    assert again["fingerprint"] == preview["fingerprint"] != skipped["fingerprint"]
    sf.write(src, np.zeros(4000), 8000)
    with pytest.raises(AudioInputError, match="过短"):
        preprocess_audio(src, tmp_path / "short")
    sf.write(src, np.zeros(16000), 8000)
    with pytest.raises(AudioInputError, match="没有检测到声音"):
        preprocess_audio(src, tmp_path / "silent")
    src.write_bytes(b"RIFF0000WAVEbad")
    with pytest.raises(AudioInputError, match="无法解码"):
        preprocess_audio(src, tmp_path / "broken", duration_limit=2)


def test_preview_is_clamped_to_web_limit(tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(example_audio())

    def stop_after_preprocessing(_key):
        raise PipelineCancelled

    with pytest.raises(PipelineCancelled):
        run_pipeline(
            src,
            "preview",
            preview=True,
            jobs_root=tmp_path,
            cache_cb=stop_after_preprocessing,
            duration_limit=2,
        )
    assert sf.info(tmp_path / "preview" / "input.wav").duration == 2


def test_atomic_json_and_broken_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    save_json(path, {"beats": [0, 1]})
    with pytest.raises(ValueError):
        save_json(path, {"beats": [float("nan")]})
    assert _read_cache(path) == {"beats": [0, 1]}
    assert list(tmp_path.iterdir()) == [path]
    for corrupt in ("", "{", "[]", "null"):
        path.write_text(corrupt)
        assert _read_cache(path) == {}


def test_cache_checks_audio_contents_and_beat_grid(tmp_path):
    manifest = tmp_path / "stems_meta.json"
    save_json(manifest, {"mode": "bypass_separation"})
    path = tmp_path / "guitar.wav"
    path.write_bytes(b"RIFF")
    assert not _valid_stems(tmp_path, "demo", True, 1, 8000)
    sf.write(path, np.zeros(8000), 8000)
    assert _valid_stems(tmp_path, "demo", True, 1, 8000)
    assert not _valid_stems(tmp_path, "demo", True, 2, 8000)
    save_json(manifest, {"model": "demo", "stems": None})
    assert not _valid_stems(tmp_path, "demo", False, 1, 8000)
    meta = {"beats": [0, 0.5, 1], "bpm": 120, "time_signature": [4, 4], "duration_s": 1, "downbeats": [0]}
    assert _valid_beats(meta, 1)
    for field, bad_value in (
        ("beats", [0, 0]),
        ("downbeats", ["bad"]),
        ("bpm", float("nan")),
        ("duration_s", 60),
        ("time_signature", [4, 0]),
    ):
        assert not _valid_beats({**meta, field: bad_value}, 1)


def test_invalid_model_rejected_before_loading(tmp_path):
    target = tmp_path / FILENAME
    target.write_bytes(b"partial")
    with pytest.raises(ValueError, match="校验失败"):
        prepare_model(tmp_path, download=False)
    assert target.read_bytes() == b"partial"
    assert not list(tmp_path.glob("*.yaml"))


def test_cancel_stops_both_stage_processes(tmp_path):
    def cancel():
        raise PipelineCancelled

    command = [sys.executable, "-c", "import time; time.sleep(20)"]
    before = time.monotonic()
    with pytest.raises(PipelineCancelled):
        _run_stages([("a", command), ("b", command)], cancel)
    assert time.monotonic() - before < 10


def test_cli_title_and_alphatex_are_escaped_in_standalone_viewer():
    demo = example("morning")
    text = "</script><script>window.bad=1</script>"
    page = viewer_html(demo["alphatex"] + text, {**demo["summary"], "title": text})
    assert text not in page and "&lt;/script&gt;" in page and r"\u003c/script\u003e" in page
    assert "Mozilla Public License" in page and "SIL OPEN FONT LICENSE" in page.upper()
    assert '<script src="' not in page and '<link rel="stylesheet"' not in page


def test_cli_rejects_unsafe_or_invalid_options(tmp_path):
    with pytest.raises(ValueError, match="编号"):
        run_pipeline(Path("missing.wav"), job_id="../other", jobs_root=tmp_path)
    for seconds in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="时长"):
            run_pipeline(Path("unused.wav"), preview=True, preview_seconds=seconds, jobs_root=tmp_path)
