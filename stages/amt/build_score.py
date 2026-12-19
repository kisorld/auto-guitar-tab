"""S6 统一中间层构建模块：生成乐器无关的标准 Score JSON。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import save_json


def build_score_json(
    title: str,
    beats_info: dict,
    selection_info: dict,
    notes: list[dict],
    harmony_info: dict,
    out_path: Path,
) -> dict:
    """将节拍、音符、调性与和弦整合为统一的 Score JSON 中间表示。"""
    beats = np.asarray(beats_info["beats"], dtype=float)
    beat_indices = np.arange(len(beats), dtype=float)

    mapped_notes = []
    for n in notes:
        onset_b = float(np.interp(n["onset_s"], beats, beat_indices))
        offset_b = float(np.interp(n["offset_s"], beats, beat_indices))
        dur_b = max(0.125, offset_b - onset_b)
        mapped_notes.append(
            {
                "pitch": int(n["pitch"]),
                "onset_s": round(float(n["onset_s"]), 4),
                "offset_s": round(float(n["offset_s"]), 4),
                "velocity": round(float(n["velocity"]), 4),
                "onset_beat": round(onset_b, 4),
                "dur_beats": round(dur_b, 4),
                **({"pluck": n["pluck"]} if "pluck" in n else {}),
                "note_role": str(n.get("note_role", "vocal" if "vocals" in str(selection_info.get("tab_source", "")) else "inst")),
            }
        )

    groove = dict(selection_info.get("accompaniment_groove") or {})
    if groove.get("strums"):
        # Unpitched transients have no note duration. Keep these independent
        # of Basic Pitch, including quiet upstrokes that it missed entirely.
        hits = [h for h in groove["strums"] if beats[0] - 0.075 <= h["onset_s"] < beats[-1]]
        starts = np.interp([h["onset_s"] for h in hits], beats, beat_indices)
        groove["strums"] = [
            {**hit, "onset_beat": round(float(start), 4)} for hit, start in zip(hits, starts)
        ]
    if groove.get("attacks"):
        # Use the local beat intervals, not the song's average BPM. Keep
        # sub-beat precision until the arranger knows the pickup and meter.
        mapped = []
        for hit in groove["attacks"]:
            start, end = np.interp([hit["onset_s"], hit["offset_s"]], beats, beat_indices)
            if end > start:
                mapped.append({**hit, "onset_beat": round(float(start), 4), "end_beat": round(float(end), 4)})
        groove["attacks"] = mapped

    role = "guitar" if selection_info["mode"] == "ORIGINAL" else "melody"
    score = {
        "meta": {
            "title": title,
            "bpm": beats_info["bpm"],
            "time_signature": beats_info["time_signature"],
            "duration_s": beats_info["duration_s"],
            "key": harmony_info["key"]["name"],
            "key_root": harmony_info["key"]["root"],
            "key_mode": harmony_info["key"]["mode"],
            "beats": beats_info["beats"],
            "downbeats": harmony_info.get("refined_downbeats") or beats_info["downbeats"],
            "bar_beat_starts": harmony_info.get("bar_beat_starts", []),
            "triplet_feel": bool(beats_info.get("triplet_feel", False)),
            "modulation": harmony_info.get("modulation"),
            "accompaniment_groove": groove,
            "mode": selection_info["mode"],
            "tab_source": selection_info["tab_source"],
            "harmony_source": selection_info["harmony_source"],
            "beat_backend": beats_info.get("backend", "unknown"),
            "beat_energy": harmony_info.get("beat_energy", []),
        },
        "chords": harmony_info["chords"],
        "tracks": [
            {
                "role": role,
                "source": selection_info["tab_source"],
                "notes": mapped_notes,
            }
        ],
    }
    save_json(out_path, score)
    return score
