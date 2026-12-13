"""Three original short exercises, playable without a model download or an upload."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO

EXAMPLES = {
    "morning": {"title": "山间晨光", "bpm": 88, "key": "C", "type": "分解和弦", "cover": "forest"},
    "tide": {"title": "海风来信", "bpm": 104, "key": "G", "type": "指弹独奏", "cover": "sea"},
    "sunset": {"title": "落日公路", "bpm": 120, "key": "D", "type": "节奏扫弦", "cover": "sun"},
}
# Concert chord roots and a four-beat melody in each bar.
EXERCISES = {
    "morning": [
        ("C", (60, 64, 67, 64)),
        ("Am", (60, 64, 69, 67)),
        ("F", (65, 64, 60, 57)),
        ("G", (59, 62, 67, 65)),
        ("Em", (64, 62, 59, 55)),
        ("Am", (57, 60, 64, 69)),
        ("G", (67, 65, 62, 59)),
        ("C", (60, 64, 67, 60)),
    ],
    "tide": [
        ("G", (67, 71, 69, 67)),
        ("D", (66, 62, 64, 66)),
        ("Em", (67, 64, 59, 62)),
        ("C", (64, 60, 62, 64)),
        ("G", (67, 71, 74, 71)),
        ("Am", (72, 69, 67, 64)),
        ("D", (66, 69, 62, 66)),
        ("G", (67, 62, 59, 67)),
    ],
    "sunset": [
        ("D", (62, 66, 69, 66)),
        ("A", (64, 61, 64, 69)),
        ("Bm", (71, 69, 66, 62)),
        ("G", (67, 64, 62, 59)),
        ("D", (66, 69, 74, 71)),
        ("G", (71, 69, 67, 64)),
        ("A", (64, 69, 73, 71)),
        ("D", (69, 66, 64, 62)),
    ],
}


@lru_cache(maxsize=len(EXAMPLES))
def example(slug: str) -> dict:
    from arrangers.guitar import (
        CHORD_VOICINGS,
        PITCH_NAMES,
        STANDARD_STRING_MIDI,
        GuitarArranger,
        build_bar_chord_chart,
        build_singing_practice_track,
    )
    from exporters.alphatex import export_alphatex
    from pipeline import _format_chord_grid_text

    info = EXAMPLES[slug]
    solo = slug == "tide"
    period = 60 / info["bpm"]
    progression = EXERCISES[slug]
    beats = [i * period for i in range(len(progression) * 4 + 1)]
    chords, notes = [], []
    for bar, (name, pitches) in enumerate(progression):
        root = PITCH_NAMES.index(name.rstrip("m"))
        chords.append(
            {
                "name": name,
                "start_beat": bar * 4,
                "end_beat": bar * 4 + 4,
                "root": root,
                "quality": "min" if name.endswith("m") else "maj",
            }
        )
        bass_string, shape = CHORD_VOICINGS[name]
        bass = STANDARD_STRING_MIDI[bass_string] + shape[bass_string]
        for i, pitch in enumerate(pitches):
            start = bar * 4 + i
            for note in [pitch, bass] if solo and i % 2 == 0 else [pitch]:
                notes.append(
                    {
                        "pitch": note,
                        "onset_beat": start,
                        "dur_beats": 1.0,
                        "onset_s": beats[start],
                        "offset_s": beats[start + 1],
                        "velocity": 0.8,
                        "note_role": "inst",
                    }
                )
    score = {
        "meta": {
            "title": info["title"],
            "bpm": info["bpm"],
            "time_signature": [4, 4],
            "key_root": PITCH_NAMES.index(info["key"]),
            "key_mode": "major",
            "key": info["key"] + " major",
            "beats": beats,
            "downbeats": beats[::4],
            "mode": "ORIGINAL" if solo else "LEAD",
            "tab_source": "guitar",
            "duration_s": round(beats[-1], 2),
        },
        "chords": chords,
        "tracks": [{"role": "guitar" if solo else "melody", "source": "guitar", "notes": notes}],
    }
    arranged = GuitarArranger().arrange(score)
    if not solo:
        sections = ["VERSE"] * 4 + ["CHORUS" if slug == "sunset" else "VERSE"] * 4
        arranged["bar_chords"] = build_bar_chord_chart(arranged["chords"], len(progression), 16, sections)
        for index in (0, 1):
            events, markers = build_singing_practice_track(
                arranged["chords"],
                sections,
                [],
                len(progression),
                16,
                bpm=info["bpm"],
                allow_strum=index == 0,
            )
            arranged["tracks"][index].update(events=events, section_markers=markers)
        arranged["meta"]["practice_guide"] = {
            "verse_pattern": "先按稳每小节的根音，再依次拨响高音弦，保持换弦时音量均匀。",
            "chorus_pattern": "后四小节改用上下扫弦，手腕随节拍自然摆动。" if slug == "sunset" else "",
        }
    summary = {
        **arranged["meta"],
        "bar_chords": arranged["bar_chords"],
        "chord_diagrams": arranged["chord_diagrams"],
        "duration_s": score["meta"]["duration_s"],
        "note_count": len(notes),
        "chord_count": len(chords),
        "preview": False,
    }
    return {
        "summary": summary,
        "alphatex": export_alphatex(arranged),
        "score": score,
        "chords": _format_chord_grid_text(arranged),
    }


@lru_cache(maxsize=1)
def example_audio() -> bytes:
    """Synthesize the actual arpeggio recording used by '试用示例音频'."""
    import numpy as np
    import soundfile as sf

    from arrangers.guitar import CHORD_VOICINGS, STANDARD_STRING_MIDI

    sr = 22050
    step = 30 / EXAMPLES["morning"]["bpm"]
    bars = EXERCISES["morning"][:4]
    wave = np.zeros(round((len(bars) * 8 * step + 0.5) * sr))
    t = np.arange(sr) / sr
    for i, (name, _) in enumerate(bars):
        bass, shape = CHORD_VOICINGS[name]
        for j, string in enumerate((bass, 3, 2, 3, 1, 3, 2, 3)):
            pitch = STANDARD_STRING_MIDI[string] + shape[string]
            hz = 440 * 2 ** ((pitch - 69) / 12)
            tone = sum(np.sin(t * (2 * np.pi * hz * k)) / k**1.5 for k in range(1, 6))
            tone *= np.minimum(1, t * 180) * np.exp(-4.5 * t) * (0.42 if j == 0 else 0.32)
            start = round((i * 8 + j) * sr * step)
            part = wave[start : start + sr]
            part += tone[: len(part)]
    data = BytesIO()
    sf.write(data, wave, sr, format="WAV", subtype="PCM_16")
    return data.getvalue()
