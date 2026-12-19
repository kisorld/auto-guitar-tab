"""Offline evaluation of a saved guitar arrangement or recordings with annotations.

    python scripts/evaluate_guitarset.py PATH_TO_GUITARSET --mode lead --arrangement-mode singable
    python scripts/evaluate_guitarset.py --arranged jobs/EXAMPLE/arranged_guitar.json
    python scripts/evaluate_guitarset.py --strums PATH_TO_KLANGIO_GST --arrangement-mode singable

Only the microphone WAV goes to the pipeline. No dataset or model is downloaded.
Scores are macro-averages across recordings, not a percentage of the song reproduced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arrangers.guitar import COMMON_SINGLE_BARRES, EASY_OPEN_CHORDS, STANDARD_STRING_MIDI, count_hand_shifts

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
    """One-to-one chronological matching within 75 ms, with and without exact labels."""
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


def evaluate_singable(tab: dict, pickup_ticks: int | None = None) -> dict[str, float | None]:
    """Measure the printed accompaniment. Undefined ratios are omitted from macro-averages."""
    info = tab["meta"]
    bars = info["bar_specs"]
    if pickup_ticks is None:
        pickup_ticks = info.get("pickup_ticks", 0)
    starts = [bar["start_tick"] for bar in bars]
    active = np.zeros(bars[-1]["end_tick"], dtype=bool)
    covered = np.zeros_like(active)
    rhythms = [[] for _ in bars]
    grips = [[] for _ in bars]
    for event in tab["tracks"][0]["events"]:
        start = event["start_tick"]
        if start < 0 or start >= len(active) or not event["positions"]:
            continue
        # Union of sounding spans counts a held chord across a barline once.
        covered[start:start + event["dur_ticks"]] = True
        positions = [p for p in event["positions"] if not p.get("tied_hold")]
        if not positions or start < pickup_ticks:
            continue
        b = bisect_right(starts, start) - 1
        stroke = event.get("brush_type") or "pick"
        if all(p.get("dead") for p in positions):
            stroke = "x"
        elif any(p.get("palm_mute") for p in positions):
            stroke = "pm"
        rhythms[b].append((start - starts[b], stroke))
        grips[b].append([p["fret"] for p in positions if not p.get("dead")])

    previous = None
    pairs = repeats = shifts = n_bars = 0
    run = []
    for i, (bar, label) in enumerate(zip(bars, tab["bar_chords"], strict=True)):
        section = label["section"]
        if section not in ("VERSE", "CHORUS") or label.get("silent") or label.get("pattern_cn") == "留白休止":
            shifts += count_hand_shifts(run)
            run = []
            previous = None
            continue
        start, end = bar["start_tick"], bar["end_tick"]
        active[max(start, pickup_ticks):end] = True
        run.extend(grips[i])
        n_bars += 1
        if start < pickup_ticks or label.get("pattern_kind") == "fill" or not rhythms[i]:
            previous = None
            continue
        key = (section, end - start)
        if previous and previous[0] == key and not label.get("section_start"):
            pairs += 1
            repeats += previous[1] == rhythms[i]
        previous = (key, rhythms[i])
    shifts += count_hand_shifts(run)
    chord_ticks = common = 0
    for chord in tab["chords"]:
        ticks = int(active[chord["start_tick"]:chord["end_tick"]].sum())
        chord_ticks += ticks
        if chord["name"] in EASY_OPEN_CHORDS or chord["name"] in COMMON_SINGLE_BARRES:
            common += ticks
    length = int(active.sum())
    return {
        "pattern_reuse_rate": repeats / pairs if pairs else None,
        "unintended_rest_ratio": int((active & ~covered).sum()) / length if length else None,
        "common_chord_ratio": common / chord_ticks if chord_ticks else None,
        "hand_shifts_per_bar": shifts / n_bars if n_bars else None,
    }


def _strum_reference(path: Path) -> list[Attack]:
    # D and U are mutually exclusive labels. Ignore the annotated chord.
    directions = {"D": 0, "U": 1}
    reference = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            when, direction, *_ = line.split()
            reference.append((float(when), {directions[direction]}))
    return reference


def evaluate(annotations: list[dict], score: dict, tab: dict, *, strums: list[Attack] | None = None) -> dict:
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
    grid, playback, brushes = [], [], []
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
        if event.get("brush_type") in ("bd", "bu"):
            brushes.append((when, {int(event["brush_type"] == "bu")}))
    if strums is not None:
        timing, direction = _f1(strums, brushes)
        metrics = {"onset_f1": _f1(strums, grid)[0], "strum_onset_f1": timing, "strum_direction_f1": direction}
    else:
        reference = _reference(annotations)
        onset, note = _f1(reference, grid)
        metrics = {"onset_f1": onset, "note_f1": note, "playback_onset_f1": _f1(reference, playback)[0]}
    if info.get("practice_guide", {}).get("arrangement_mode") == "singable":
        metrics.update(evaluate_singable(tab, int(pickup * unit)))
    return metrics


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        report = csv.DictWriter(handle, fieldnames=list(rows[0]))
        report.writeheader()
        report.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("dataset", type=Path, nargs="?", help="Directory with extracted audio and annotations")
    source.add_argument("--arranged", type=Path, help="Measure a saved singable arranged_guitar.json without JAMS")
    source.add_argument("--strums", type=Path, help="Directory with Klangio *_phone.wav and *.strums pairs")
    parser.add_argument("--mode", choices=["lead", "guitar"], default="lead")
    parser.add_argument("--arrangement-mode", choices=["singable", "follow", "pattern"])
    parser.add_argument("--csv", type=Path, help="Optional per-recording report")
    args = parser.parse_args()
    if args.arranged:
        tab = _load(args.arranged)
        if tab["meta"].get("practice_guide", {}).get("arrangement_mode") != "singable":
            parser.error("--arranged expects a singable accompaniment")
        metrics = evaluate_singable(tab)
        if args.csv:
            _write_csv(args.csv, [{"name": args.arranged.name, **metrics}])
        print(json.dumps(metrics, indent=2))
        return
    folder = args.strums or args.dataset
    suffix = "_phone" if args.strums else "_mic"
    wavs = sorted(folder.rglob("*_phone.wav" if args.strums else "*_comp_mic.wav"))
    labels = {p.stem: p for p in folder.rglob("*.strums" if args.strums else "*_comp.jams")}
    if not wavs or any(p.stem.removesuffix(suffix) not in labels for p in wavs):
        parser.error("Expected *_phone.wav and .strums pairs" if args.strums else
                     "Expected GuitarSet microphone WAVs and their matching JAMS annotations")
    from pipeline import run_pipeline

    rows = []
    for wav in wavs:
        name = wav.stem.removesuffix(suffix)
        with TemporaryDirectory(prefix="agt-eval-") as tmp:
            job = Path(tmp) / "clip"
            run_pipeline(
                wav, job_id=job.name, jobs_root=job.parent, cache_root=job.parent / "cache",
                prefer_mode=args.mode, skip_separation=True, create_viewer=False,
                arrangement_mode=args.arrangement_mode,
            )
            metrics = evaluate(
                [] if args.strums else _load(labels[name])["annotations"],
                _load(job / "score.json"), _load(job / "arranged_guitar.json"),
                strums=_strum_reference(labels[name]) if args.strums else None,
            )
        genre = "strums" if args.strums else name.split("_")[1].split("-")[0].rstrip("0123456789")
        rows.append({"name": name, "genre": genre, **metrics})
    if args.csv:
        _write_csv(args.csv, rows)
    keys = [key for key in rows[0] if key not in ("name", "genre")]
    print("group   clips", *(f"{key:>10}" for key in keys))
    genres = [] if args.strums else sorted({r["genre"] for r in rows})
    for genre in [*genres, "all"]:
        group = [r for r in rows if genre == "all" or r["genre"] == genre]
        cells = []
        for key in keys:
            values = [r[key] for r in group if r[key] is not None]
            value = f"{np.mean(values):.3f}" if values else "n/a"
            cells.append(value.rjust(max(10, len(key))))
        print(f"{genre:7} {len(group):5}", *cells)


if __name__ == "__main__":
    main()
