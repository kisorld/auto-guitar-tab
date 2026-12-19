"""Select repeatable accompaniment figures from four-bar listening windows."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import sqrt


@dataclass(frozen=True)
class Pattern:
    name: str
    label: str
    kind: str
    grid: str  # One character per sixteenth. Dashes let the last attack ring.
    style: str = "default"

    def __post_init__(self):
        object.__setattr__(self, "grid", self.grid.replace(" ", ""))

    @cached_property
    def steps(self) -> tuple[int, ...]:
        return tuple(i for i, action in enumerate(self.grid) if action != "-")

    @cached_property
    def density(self) -> float:
        return 4 * len(self.steps) / len(self.grid)

    @cached_property
    def voicing_intensity(self) -> float:
        # Nominal strings per attack, before adapting to a particular grip.
        strings = {"P": 2, "H": 3, "d": 3, "D": 5, "u": 3, "x": 3, "a": 5}
        return sum(strings.get(self.grid[t], 1) for t in self.steps) / len(self.steps)

    @cached_property
    def accents(self) -> tuple[float, ...]:
        # Return strokes are usually quieter. A binary mask systematically
        # drops the weak sixteenth at the end of a group of strokes.
        weights = [0.52 if t % 2 else (0.78 if t % 4 else 1.0) for t in self.steps]
        norm = sqrt(sum(w * w for w in weights))
        return tuple(w / norm for w in weights)


def direction_vote(direction: str | None, centroid_delta: float) -> float:
    """Positive for bass-to-treble, negative for treble-to-bass."""
    delay = {"bd": 1, "bu": -1}.get(direction, 0)
    motion = max(-1.0, min(1.0, 5 * centroid_delta))
    return delay + 0.8 * motion


def brush_direction(hit: dict, upstroke: bool, on_beat: bool) -> str:
    """Use the pendulum of the hand as a prior, strongest on accented beats."""
    weight = 0.35 + (0.35 * hit.get("strength", 0.5) if on_beat else 0)
    vote = direction_vote(hit.get("direction"), hit.get("centroid_delta", 0)) + (-weight if upstroke else weight)
    return "bd" if vote >= 0 else "bu"


@dataclass
class _Pulse:
    weight: float = 0
    voices: int = 0
    dead: bool = False
    muted: bool = False
    spectral: bool = False
    direction: str | None = None
    centroid_delta: float = 0


def _pulse_grid(groove: dict, pickup: float, end: int) -> tuple[dict[int, _Pulse], bytearray]:
    """Merge evidence once per grid position. Multiple strings/stems cannot vote twice."""
    grid: dict[int, _Pulse] = {}
    sounding = bytearray(end)
    for source in ("pulses", "attacks", "strums"):
        for hit in groove.get(source) or ():
            voices = len(hit.get("pitches", ()))
            if source == "attacks" and not (voices or hit.get("dead")):
                continue
            raw = (hit["onset_beat"] + pickup) * 4
            tick = round(raw)
            if not 0 <= tick < end:
                continue
            strength = max(0, min(1, hit.get("strength", 0.5)))
            if source == "strums":
                # SuperFlux also sees low-level resonances between strokes.
                # Suppress the floor but keep recurring softer return strokes.
                strength = max(0, strength - 0.14) * (1 + min(0.5, hit.get("brightness", 0)))
                if strength <= 0:
                    continue
            elif source == "pulses":
                strength *= 0.5
            pulse = grid.setdefault(tick, _Pulse())
            pulse.weight = max(pulse.weight, sqrt(strength) * (1 - 0.6 * abs(raw - tick)))
            pulse.voices = max(voices, pulse.voices)
            pulse.dead |= bool(hit.get("dead"))
            pulse.muted |= bool(hit.get("palm_mute"))
            if hit.get("direction"):
                pulse.direction = hit["direction"]
            if source == "strums":
                pulse.spectral = True
                pulse.centroid_delta = hit.get("centroid_delta", 0)
            if "end_beat" in hit:
                stop = min(end, max(tick + 1, round((hit["end_beat"] + pickup) * 4)))
                sounding[tick:stop] = b"\1" * (stop - tick)
    return grid, sounding


@dataclass
class Phrase:
    start: int
    stop: int
    section: str
    width: int
    locked: bool
    density: float = 0
    voicing_intensity: float = 0
    rest_ratio: float = 0
    strength: float = 0
    dead_ratio: float = 0
    mute_ratio: float = 0
    spectral_ratio: float = 0
    count: int = 0
    accents: list[float] = field(default_factory=list)
    directions: list[float] = field(default_factory=list)
    slaps: list[float] = field(default_factory=list)

    def match(self, pattern: Pattern) -> float:
        """Cosine similarity to an eighth/sixteenth mask, with stroke and mute votes."""
        norm = sqrt(sum(v * v for v in self.accents))
        if not norm:
            return 0
        score = 0.0
        for t, weight in zip(pattern.steps, pattern.accents):
            action = pattern.grid[t]
            value = self.accents[t]
            if action in "dDu":
                value += (0.06 if action != "u" else -0.06) * self.directions[t] - 0.4 * self.slaps[t]
            elif action == "x":
                value += 0.5 * self.slaps[t]
            score += weight * value
        return score / norm


def measure_phrases(
    groove: dict, sections: list[str], specs: list[dict], pickup: float, silent: set[int],
    modulation: int | None,
) -> list[Phrase]:
    if not specs:
        return []
    pulses, sounding = _pulse_grid(groove, pickup, specs[-1]["end_tick"])
    phrases = []
    start = 0
    while start < len(specs):
        width = specs[start]["end_tick"] - specs[start]["start_tick"]
        section = sections[start]
        stop = start + 1
        while (stop < len(specs) and stop - start < 4 and stop != modulation
               and sections[stop] == section and specs[stop]["end_tick"] - specs[stop]["start_tick"] == width):
            stop += 1
        locked = bool(phrases and start != modulation and phrases[-1].section == section
                      and phrases[-1].width == width)
        phrase = Phrase(start, stop, section, width, locked)
        phrase.accents = [0.0] * width
        phrase.directions = [0.0] * width
        phrase.slaps = [0.0] * width
        active = covered = 0
        hits = []
        for bar in range(start, stop):
            if bar in silent:
                continue
            base = specs[bar]["start_tick"]
            for tick in range(max(base, round(pickup * 4)), base + width):
                active += 1
                covered += sounding[tick]
                pulse = pulses.get(tick)
                if pulse is None:
                    continue
                t = tick - base
                phrase.accents[t] += pulse.weight
                phrase.directions[t] += pulse.weight * direction_vote(pulse.direction, pulse.centroid_delta)
                if pulse.dead:
                    phrase.slaps[t] += pulse.weight
                if pulse.voices or pulse.dead or pulse.weight >= 0.4:
                    hits.append(pulse)
        phrase.count = len(hits)
        if hits:
            voiced = [p.voices for p in hits if p.voices]
            phrase.density = 4 * len(hits) / active
            phrase.voicing_intensity = sum(voiced) / max(1, len(voiced))
            phrase.strength = sum(p.weight ** 2 for p in hits) / len(hits)
            phrase.dead_ratio = sum(p.dead for p in hits) / len(hits)
            phrase.mute_ratio = sum(p.muted for p in hits) / len(hits)
            phrase.spectral_ratio = sum(p.spectral for p in hits) / len(hits)
        if covered:
            phrase.rest_ratio = 1 - covered / active
        # Persistent low-level spectral noise lifts the entire mask. Remove
        # the common floor, bounded so even, continuous strokes survive.
        floor = min(min(phrase.accents), 0.3 * max(phrase.accents))
        if floor:
            for t, value in enumerate(phrase.accents):
                phrase.accents[t] -= floor
                phrase.directions[t] *= 1 - floor / value
                phrase.slaps[t] *= 1 - floor / value
        phrases.append(phrase)
        start = stop
    return phrases


def _cost(p: Phrase, pattern: Pattern, bpm: float, style: str) -> float:
    """Compare timing and chord thickness separately. Fall back to tempo with sparse evidence."""
    chorus = p.section == "CHORUS"
    reliable = p.count >= 3
    strum = chorus
    if reliable:
        if chorus:
            strum = not (p.density < 1.2 and p.strength < 0.48)
        else:
            # A solo recording may be strummed from the very first bar.
            # Sparse, sustained brushes need stronger evidence of polyphony.
            slow = p.density >= 0.45 and sum(p.accents[::4]) > 0.7 * sum(p.accents)
            spectral = p.spectral_ratio > 0.5 and (p.voicing_intensity == 0 or p.voicing_intensity >= 1.7)
            strum = (p.density >= 0.9 or slow) and (p.voicing_intensity >= 2.4 or spectral)
    if p.dead_ratio >= 0.15 and p.count * p.dead_ratio >= 2:
        style = "percussive_chill"
    elif p.mute_ratio >= 0.25 and p.count * p.mute_ratio >= 3:
        style = "palm_mute_drive"
    elif reliable and p.count >= 8 and style in ("percussive_chill", "palm_mute_drive"):
        style = "default"
    if style == "palm_mute_drive" and not chorus:
        strum = False

    cost = 0.0
    if pattern.kind == "strum":
        cost += 0 if strum else 3.5
        # Tempo is only a tie breaker once there is a recurring pattern.
        preferred = "drive" if bpm >= 106 else ("straight" if bpm >= 86 else "folk")
        if p.width == 12:
            preferred = "waltz_down" if bpm >= 106 else "waltz_strum"
        if pattern.name != preferred:
            cost += 0.015 if reliable else 0.55
        if reliable:
            cost += 4.0 * (1 - p.match(pattern))
            # A bed of low-level transients otherwise favours a very busy
            # mask even when the recorded hand plays only a few strokes.
            cost += 0.4 * max(0, pattern.density - p.density - 0.5)
        if pattern.style == "percussive_chill":
            cost += -1 if style == "percussive_chill" else 1
    else:
        cost += 3.5 if strum else 0
        target = 1.0 if bpm >= 106 else (1.5 if bpm >= 86 else 2.0)
        if reliable:
            target = min(2.75, max(0.7, p.density - 0.35 * p.rest_ratio))
        if p.section == "OUTRO" or style == "sustained_ballad":
            target = 1.0
        cost += abs(pattern.density - target)
        if pattern.style != "default":
            cost += -1.6 if pattern.style == style else 0.65
    if reliable and p.voicing_intensity:
        weight = 0.06 if pattern.kind == "strum" else 0.22
        cost += weight * abs(p.voicing_intensity - pattern.voicing_intensity)
    if bpm > 105 and any(t % 2 for t in pattern.steps):
        cost += 0.3
    return cost


def choose_patterns(
    phrases: list[Phrase], templates: tuple[Pattern, ...], bpm: float, style: str, *, finger_only: bool,
) -> list[Pattern]:
    """Viterbi over four-bar observations. Lock the figure until a real boundary."""
    costs: dict[Pattern, float] = {}
    parents = []
    for phrase in phrases:
        next_costs = {}
        back = {}
        for pattern in templates:
            if len(pattern.grid) != phrase.width or (finger_only and pattern.kind == "strum"):
                continue
            cost = _cost(phrase, pattern, bpm, style) * (phrase.stop - phrase.start) / 4
            if phrase.locked:
                back[pattern] = pattern
                cost += costs[pattern]
            elif costs:
                def transition(prev: Pattern) -> float:
                    return (costs[prev] + 0.18 * abs(prev.density - pattern.density)
                            + 0.08 * abs(prev.voicing_intensity - pattern.voicing_intensity))

                back[pattern] = min(costs, key=transition)
                cost += transition(back[pattern])
            next_costs[pattern] = cost
        costs = next_costs
        parents.append(back)
    if not costs:
        return []
    path = [min(costs, key=costs.get)]
    for back in reversed(parents[1:]):
        path.append(back[path[-1]])
    path.reverse()
    start = 0
    while start < len(path):
        stop = start + 1
        while stop < len(path) and phrases[stop].locked:
            stop += 1
        pattern = path[start]
        if pattern.kind == "strum":
            path[start:stop] = [_align_directions(pattern, phrases[start:stop])] * (stop - start)
        start = stop
    return path


def _align_directions(pattern: Pattern, run: list[Phrase]) -> Pattern:
    """Pool evidence over a locked section. Keep a playable return stroke at high speed."""
    grid = list(pattern.grid)
    support = [sum(p.accents[t] for p in run) for t in range(len(grid))]
    votes = [sum(p.directions[t] for p in run) for t in range(len(grid))]
    # Repeated, evenly spaced upstrokes are possible. Require agreement
    # across all beats before reversing the strong-beat prior for a section.
    if (pattern.name in ("quarter", "waltz_down", "half")
            and all(support[t] >= 2 and votes[t] < -0.1 * support[t] for t in pattern.steps)
            and sum(votes[t] for t in pattern.steps) < -0.28 * sum(support[t] for t in pattern.steps)):
        label = {"quarter": "四分上扫", "waltz_down": "三拍上扫", "half": "二分上扫"}[pattern.name]
        return replace(pattern, label=label, grid="".join("u" if c != "-" else c for c in grid))

    for t in pattern.steps:
        if support[t] < 1.4 or grid[t] == "x":
            continue
        threshold = 0.75 if t % 4 == 0 else 0.6
        if abs(votes[t]) <= threshold * support[t]:
            continue
        direction = "u" if votes[t] < 0 else "D"
        # Never require two adjacent sixteenths or three consecutive
        # eighths in the same direction just because of a bright transient.
        def same(offset: int) -> bool:
            return grid[(t + offset) % len(grid)].upper() == direction.upper()

        if same(-1) or same(1) or (same(-2) and same(2)):
            continue
        if direction.upper() != grid[t].upper():
            grid[t] = direction
    return replace(pattern, grid="".join(grid))
