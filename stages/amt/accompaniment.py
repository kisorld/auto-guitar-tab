"""Measure accompaniment attacks before reducing the instrumental part to a melody."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks


def _attack_envelopes(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """SuperFlux on a log-mel spectrum, with some silence to catch the first pluck.

    As in librosa's SuperFlux example, compare with a local maximum in the
    previous spectrum so vibrato is less likely to look like a new note.
    """
    hop = max(1, round(sr / 100))
    pad = 6
    padded = np.pad(y, (pad * hop, 0))
    mel = librosa.feature.melspectrogram(
        y=padded, sr=sr, n_fft=1024, hop_length=hop, fmin=70, fmax=min(8000, sr * 0.48),
        n_mels=96, power=1,
    )
    high = librosa.mel_frequencies(n_mels=len(mel), fmin=70, fmax=min(8000, sr * 0.48)) >= 2400
    brightness = mel[high].sum(axis=0) / (mel.sum(axis=0) + 1e-8)
    flux = librosa.onset.onset_strength(
        S=np.log1p(mel * (1000 / max(1e-8, float(mel.max())))),
        sr=sr, hop_length=hop, lag=2, max_size=3, center=False,
    )
    rms = librosa.feature.rms(y=padded, frame_length=3 * hop, hop_length=hop)[0]
    times = (np.arange(len(flux)) - pad) * (hop / sr)
    return times, flux, rms, brightness


def _attacked_pitches(frames: dict[str, np.ndarray], time_s: float) -> tuple[list[int], float, str | None]:
    """Rank new notes in one strum. Sustained strings have high note probability but little rise."""
    # The spectral attack is near the first string. Give the rest of the
    # brush stroke more time, while excluding the next distinct pluck.
    left, right = np.searchsorted(frames["time"], [time_s - 0.035, time_s + 0.070])
    if right <= left:
        return [], 0.0, None
    # Basic Pitch columns start at A0 (MIDI 21). Keep E2 through C6 for capo/keyboard parts.
    midi = np.arange(40, 85)
    pitches = slice(40 - 21, 85 - 21)
    notes = frames["note"][:, pitches]
    onsets = frames["onset"][left:right, pitches]
    level = notes[left:right].max(axis=0)
    onset = onsets.max(axis=0)
    before = notes[max(0, left - 3):left].mean(axis=0) if left >= 2 else 0.0
    rise = level - before
    score = 0.49 * onset + 0.37 * level + 0.28 * np.clip(rise, 0, 0.48)
    best = float(score.max())
    # A quieter repeat of a still-ringing string may have no rise at all.
    attacked = (rise >= 0.10) | (onset >= 0.68) | ((onset >= 0.54) & (level >= 0.60))
    new = (level >= 0.30) & attacked & (score >= max(0.50, 0.70 * best))
    order = [i for i in np.argsort(-score) if new[i]][:6]
    # A single pluck can light up several harmonics at once. Only suppress
    # weak partials of a dominant fundamental, keeping real octave doublings
    # and chords with independent voices.
    if len(order) > 1 and all(i - order[0] in (12, 19, 24, 28, 31, 36) for i in order[1:]):
        root = order[0]
        order = [root] + [
            i for i in order[1:]
            if score[i] >= 0.90 * best or (level[i] >= 0.75 * level[root] and rise[i] >= 0.22)
        ]
    direction = None
    if len(order) >= 3:
        # Only call a direction from the audio when bass and treble attacks
        # are distinguishable. Simultaneous pinches are common in fingerstyle.
        peaks = onsets.argmax(axis=0)
        delay = int(peaks[max(order)]) - int(peaks[min(order)])
        if abs(delay) >= 2:
            direction = "bd" if delay > 0 else "bu"
    return [int(midi[i]) for i in order], best, direction


def _backing_pulses(
    times: np.ndarray, flux: np.ndarray, rms: np.ndarray, beats: np.ndarray, source: str,
) -> list[dict]:
    """Find soft, recurring accompaniment behind a louder instrument.

    Demucs may split a quiet guitar between several instrument stems. Compare
    the transients on each half-beat with those *between* them over eight
    beats. A sustained pad or a single isolated peak is insufficient. These
    provide timing only. The arranger must supply a playable chord tone.
    """
    if len(beats) < 9:
        return []
    ticks = np.arange(0, len(beats) - 1, 0.5)
    grid = np.interp(ticks, np.arange(len(beats)), beats)
    between = np.interp(ticks + 0.25, np.arange(len(beats)), beats)
    at = np.clip(np.searchsorted(times, grid) - 2, 0, len(times) - 1)
    off = np.clip(np.searchsorted(times, between) - 2, 0, len(times) - 1)
    local = maximum_filter1d(flux, size=7)
    on = local[at]
    background = (local[off] + np.r_[local[off[0]], local[off[:-1]]]) * 0.5
    contrast = (on - background) / (on + background + 1e-6)
    # Compare downbeats and upbeats separately, so a quarter-note part
    # does not start producing extra eighths.
    rolling = uniform_filter1d(contrast.reshape(-1, 2), size=8, axis=0).ravel()
    reference = median_filter(on.reshape(-1, 2), size=(8, 1)).ravel()
    level = maximum_filter1d(rms, size=13)[at]
    loud = float(np.percentile(rms, 95))
    audible = level >= max(0.0001, 0.005 * loud)
    recurring = reference > max(1e-5, 0.02 * float(np.percentile(flux, 98)))
    supported = recurring & (rolling >= 0.12) & (contrast >= 0) & (on >= 0.40 * reference) & audible
    return [
        {
            "onset_beat": float(ticks[i]), "end_beat": float(ticks[i] + 0.5),
            "strength": round(0.38 + 0.16 * min(2.0, float(on[i] / (reference[i] + 1e-6))), 3),
            "source": source, "pitches": [], "pulse": True,
            "quiet": bool(level[i] < max(0.0003, 0.02 * loud)),
        }
        for i in np.flatnonzero(supported)
    ]


def combine_pulses(pulses: list[dict]) -> list[dict]:
    """A faint separated instrument needs independent rhythmic evidence nearby."""
    active: dict[float, set[str]] = {}
    for hit in pulses:
        if not hit["quiet"]:
            active.setdefault(hit["onset_beat"], set()).add(hit["source"])

    strongest: dict[float, dict] = {}
    for hit in pulses:
        beat = hit["onset_beat"]
        if hit["quiet"]:
            # Require two distinct attacks on other instruments within two
            # beats. Quiet estimates cannot confirm one another in silence.
            count = sum(
                bool(active.get(beat + i / 2, set()) - {hit["source"]})
                for i in range(-4, 5)
            )
            if count < 2:
                continue
        if beat not in strongest or hit["strength"] > strongest[beat]["strength"]:
            strongest[beat] = hit
    return [strongest[beat] for beat in sorted(strongest)]


def extract_attacks(
    y: np.ndarray, sr: int, frames: dict[str, np.ndarray], source: str,
    beats: np.ndarray | None = None, pulses: list[dict] | None = None,
) -> list[dict]:
    """Keep measured note attacks, their relative accents and audible releases, in seconds."""
    if len(y) < sr or np.max(np.abs(y)) < 1e-4:
        return []
    times, flux, rms, brightness = _attack_envelopes(y, sr)
    if beats is not None and pulses is not None:
        pulses.extend(_backing_pulses(times, flux, rms, beats, source))
    loud = max(1e-5, float(np.percentile(rms, 99.5)), 0.12 * float(rms.max()))
    strong = max(1e-5, float(np.percentile(flux, 98)), 0.10 * float(flux.max()))
    # Approx. 80 ms refractory period groups the strings of a brush stroke.
    threshold = np.maximum(0.045 * strong, 3.2 * median_filter(flux, size=101))
    peaks = find_peaks(flux, height=threshold, distance=8)[0]
    attacks: list[dict] = []
    indices = []
    for i in peaks:
        time_s = max(0.0, float(times[i]))
        level = float(rms[i:i + 7].max())
        if level < 0.05 * loud:
            continue
        pitches, confidence, direction = _attacked_pitches(frames, time_s)
        if confidence < 0.66 and (flux[i] < 0.11 * strong or level < 0.08 * loud):
            continue
        before = float(rms[max(0, i - 4):i].mean())
        # An abrupt note-off can produce stronger spectral flux than the
        # attack. Require a new amplitude rise if there is no pitch evidence.
        if (not pitches and level <= before * 1.12) or (confidence < 0.54 and level < before):
            continue
        if flux[i] > strong and level < before and confidence < 0.66:
            # A hard cut makes a broadband peak while the last pitch decays.
            continue
        strength = 0.76 * min(1.0, level / loud) + 0.15 * min(1.0, float(flux[i]) / strong)
        hit = {"onset_s": round(time_s, 4), "strength": round(strength, 3), "pitches": pitches}
        if direction:
            hit["direction"] = direction
        if source == "guitar" and not pitches and brightness[i:i + 5].max() > 0.45:
            hit["dead"] = True
        elif not pitches and confidence < 0.42:
            continue
        attacks.append(hit)
        indices.append(i)

    for hit, start, stop in zip(attacks, indices, indices[1:] + [len(times)]):
        peak = float(rms[start:min(stop, start + 7)].max())
        # A short, continuous drop makes a real rest. Otherwise let the
        # note ring up to the next attack, including across empty beats.
        quiet = rms[start:stop] < max(0.035 * loud, 0.15 * peak)
        releases = np.flatnonzero(quiet[4:-3] & quiet[5:-2] & quiet[6:-1] & quiet[7:])
        end = start + 4 + int(releases[0]) if len(releases) else stop
        hit["offset_s"] = round(float(times[end]) if end < len(times) else len(y) / sr, 4)
        if hit.get("dead") and end - start > 12:
            del hit["dead"]
        elif source == "guitar" and hit["pitches"] and len(releases) and end - start <= 11:
            hit["palm_mute"] = True
    # A clipped release can precede the next, much stronger pluck by
    # less than a model window. Remove only tiny echoes of that same pitch.
    return [
        a for j, a in enumerate(attacks)
        if not (
            j + 1 < len(attacks) and a["pitches"] and a["offset_s"] - a["onset_s"] <= 0.055
            and attacks[j + 1]["onset_s"] - a["onset_s"] < 0.12
            and attacks[j + 1]["pitches"] == a["pitches"]
            and attacks[j + 1]["strength"] > 1.4 * a["strength"]
        )
    ]


def restore_plucked_notes(notes: list[dict], attacks: list[dict], max_polyphony: int) -> list[dict]:
    """Restore re-attacks merged into one sustained note in the solo transcription.

    Keep Basic Pitch notes between transients, e.g. legato and slide targets.
    Match each note to at most one pluck, even during fast tremolo picking.
    """
    plucks = [a for a in attacks if a["pitches"]]
    if not plucks:
        return notes
    starts = np.array([a["onset_s"] for a in plucks])
    nearby: list[dict[int, dict]] = [{} for _ in plucks]
    result = []
    for note in notes:
        t = note["onset_s"]
        i = int(np.searchsorted(starts, t))
        if i and (i == len(starts) or t - starts[i - 1] < starts[i] - t):
            i -= 1
        if abs(starts[i] - t) <= 0.060:
            nearby[i][note["pitch"]] = note
        else:
            result.append(dict(note))

    for idx, (hit, matches) in enumerate(zip(plucks, nearby)):
        pitches = hit["pitches"]
        detached = idx + 1 < len(plucks) and hit["offset_s"] + 0.065 < starts[idx + 1]
        # Weak notes with no corresponding frame attack are often the
        # tail of a previous string or a harmonic of the current one.
        extra = [
            p for p, n in matches.items()
            if p not in pitches and n["velocity"] >= 0.42 and p - pitches[0] not in (12, 19, 24, 28, 31)
        ]
        for pitch in (pitches + extra)[:max_polyphony]:
            end = hit["offset_s"] if detached else matches.get(pitch, hit)["offset_s"]
            result.append({
                "pitch": pitch,
                "onset_s": hit["onset_s"],
                "offset_s": end if end > hit["onset_s"] else hit["offset_s"],
                "velocity": hit["strength"],
                "pluck": {
                    "detached": bool(detached),
                    "direction": hit.get("direction"),
                    "palm_mute": bool(hit.get("palm_mute")),
                },
            })
    result.sort(key=lambda n: (n["onset_s"], n["pitch"]))
    previous: dict[int, dict] = {}
    for note in result:
        last = previous.get(note["pitch"])
        if last and last["offset_s"] > note["onset_s"]:
            last["offset_s"] = note["onset_s"]
        previous[note["pitch"]] = note
    return result
