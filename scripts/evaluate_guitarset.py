"""Offline evaluation on extracted GuitarSet *_comp_mic.wav and *_comp.jams pairs.

    python scripts/evaluate_guitarset.py PATH_TO_GUITARSET --mode lead

Only the microphone WAV goes to the pipeline. No dataset or model is downloaded.
Scores are macro-averages across recordings, not a percentage of the song reproduced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arrangers.guitar import STANDARD_STRING_MIDI

Attack = tuple[float, set[int]]


def _reference(annotations: list[dict]) -> list[Attack]:
    # Treat strings struck within a 70 ms brush as one attack. Anchor the
    # window at its first string to avoid merging a series of fast picks.
    notes = sorted(
        (note["time"], round(note["value"]))
        for ann in annotations if ann["namespace"] == "note_midi" for note in ann["data"]
    )
    groups: list[Attack] = []
    for when, pitch in notes:
        if not groups or when - groups[-1][0] > 0.070:
            groups.append((when, set()))
        groups[-1][1].add(pitch)
    return groups


def _f1(reference: list[Attack], estimate: list[Attack]) -> tuple[float, float]:
    """One-to-one chronological matching within 75 ms, with and without exact MIDI pitch."""
    i = j = matches = pitches = 0
    while i < len(reference) and j < len(estimate):
        t, expected = reference[i]
        u, played = estimate[j]
        if t < u - 0.075:
            i += 1
        elif u < t - 0.075:
            j += 1
        else:
            matches += 1
            pitches += len(expected & played)
            i += 1
            j += 1
    count = sum(len(notes) for _, notes in reference + estimate)
    return 2 * matches / max(1, len(reference) + len(estimate)), 2 * pitches / max(1, count)


def evaluate(annotations: list[dict], score: dict, tab: dict) -> dict:
    meta = score["meta"]
    info = tab["meta"]
    beats = np.array(meta["beats"])
    first = meta.get("bar_beat_starts") or [int(np.argmin(abs(beats - meta["downbeats"][0])))]
    pickup = -first[0] % meta["time_signature"][0]
    unit = info.get("ticks_per_beat", 4)
    # Account for the leading rest printed before a pickup. Keep the
    # pipeline's own beat origin and tempo, without fitting to the labels.
    tempo = info["bpm"] if "ticks_per_beat" in info else round(info["bpm"])
    bars = info["bar_specs"]
    timeline = [0.0]
    stamps = [0]
    for bar in bars:
        tempo = bar.get("tempo", tempo)
        stamps.append(bar["end_tick"])
        timeline.append(timeline[-1] + bar["dur_ticks"] * 60 / (tempo * unit))
    origin = beats[0] - np.interp(pickup * unit, stamps, timeline)
    grid, playback = [], []
    indices = np.arange(len(beats))
    for event in tab["tracks"][0]["events"]:
        positions = [p for p in event["positions"] if not p.get("tied_hold")]
        if not positions:
            continue
        pitches = {
            STANDARD_STRING_MIDI[p["string"]] + p["fret"] + info["capo"]
            for p in positions if not p.get("dead")
        }
        tick = event["start_tick"]
        beat = tick / unit - pickup
        when = np.interp(beat, indices, beats)
        if beat < 0:
            when = beats[0] + beat * (beats[1] - beats[0])
        elif beat > indices[-1]:
            when = beats[-1] + (beat - indices[-1]) * (beats[-1] - beats[-2])
        grid.append((when, pitches))
        playback.append((origin + np.interp(tick, stamps, timeline), pitches))
    reference = _reference(annotations)
    onset, note = _f1(reference, grid)
    return {"onset_f1": onset, "note_f1": note, "playback_onset_f1": _f1(reference, playback)[0]}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing the extracted audio and annotations")
    parser.add_argument("--mode", choices=["lead", "guitar"], default="lead")
    parser.add_argument("--csv", type=Path, help="Optional per-recording report")
    args = parser.parse_args()
    wavs = sorted(args.dataset.rglob("*_comp_mic.wav"))
    labels = {p.stem: p for p in args.dataset.rglob("*_comp.jams")}
    if not wavs or any(p.stem.removesuffix("_mic") not in labels for p in wavs):
        parser.error("Expected GuitarSet microphone WAVs and their matching JAMS annotations")
    from pipeline import run_pipeline

    rows = []
    for wav in wavs:
        name = wav.stem.removesuffix("_mic")
        with TemporaryDirectory(prefix="agt-eval-") as tmp:
            job = Path(tmp) / "clip"
            run_pipeline(
                wav, job_id=job.name, jobs_root=job.parent, cache_root=job.parent / "cache",
                prefer_mode=args.mode, skip_separation=True, create_viewer=False,
            )
            metrics = evaluate(
                _load(labels[name])["annotations"], _load(job / "score.json"), _load(job / "arranged_guitar.json"),
            )
        genre = name.split("_")[1].split("-")[0].rstrip("0123456789")
        rows.append({"name": name, "genre": genre, **metrics})
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            report = csv.DictWriter(handle, fieldnames=list(rows[0]))
            report.writeheader()
            report.writerows(rows)
    print("group   clips   onset_f1   note_f1   playback_onset_f1")
    for genre in [*sorted({r["genre"] for r in rows}), "all"]:
        group = [r for r in rows if genre == "all" or r["genre"] == genre]
        averages = [np.mean([r[k] for r in group]) for k in ("onset_f1", "note_f1", "playback_onset_f1")]
        print(f"{genre:7} {len(group):5}", *(f"{avg:9.3f}" for avg in averages))


if __name__ == "__main__":
    main()
