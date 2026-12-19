"""Build two original guitar SoundFonts for the redistributable ZIP.

The only input is the synthesis algorithm below. No samples from external
libraries or the original studio recordings are used. SF2 layout follows
https://www.polyphone.io/doc/files/sf_specifications_v2.04.pdf .
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

RATE = 24000
GUIDE_RATE = 16000
ROOTS = range(36, 88, 3)
GUIDE_ROOTS = range(48, 88, 4)
FILES = {
    "steel": "studio_acoustic_steel_hd.sf2",
    "nylon": "studio_classical_nylon_hd.sf2",
}


def guide_flute(note: int) -> bytes:
    """Soft, sustained woodwind/flute tone for optional vocal guide melody playback."""
    rng = np.random.default_rng(9100 + note)
    f0 = 440 * 2 ** ((note - 69) / 12)
    length = 2.0
    t = np.arange(round(GUIDE_RATE * length)) / GUIDE_RATE
    vib = 1.0 + 0.0022 * np.sin(2 * np.pi * 5.2 * t)
    phase = 2 * np.pi * f0 * np.cumsum(vib) / GUIDE_RATE
    wave = (
        1.0 * np.sin(phase)
        + 0.24 * np.sin(2 * phase + 0.3)
        + 0.06 * np.sin(3 * phase + 0.7)
    )
    # Gentle breath attack and warm sustained decay
    breath = rng.normal(size=len(t)) * 0.018 * np.exp(-t * 14.0)
    env = (1.0 - np.exp(-t * 36.0)) * np.exp(-t * 0.62) * np.minimum(1.0, (length - t) / 0.12)
    wave = (wave + breath) * env
    peak = float(np.max(np.abs(wave))) or 1.0
    wave *= 0.22 / peak
    return (wave * 32767).round().astype("<i2").tobytes()


def pluck(note: int, steel: bool) -> bytes:
    """A plucked, slightly stiff string with a transient and body resonances."""
    rng = np.random.default_rng(6042 + note + 100 * int(steel))
    f0 = 440 * 2 ** ((note - 69) / 12)
    length = np.clip(4.2 - (note - 40) * 0.04, 2, 4.5)
    t = np.arange(round(RATE * length)) / RATE
    wave = np.zeros_like(t)
    position = 0.16 if steel else 0.225
    stiffness = 0.00007 if steel else 0.000021
    decay = (1.38 if steel else 1.72) * (f0 / 180) ** 0.23
    # Harmonic strengths depend on the point at which the string was picked.
    # Two weakly detuned polarizations make sustained notes beat gently.
    for k in range(1, 36):
        freq = f0 * k * np.sqrt(1 + stiffness * (k * k - 1))
        if freq > RATE * 0.43:
            break
        gain = np.sin(np.pi * k * position) / (k ** (1.1 if steel else 1.45))
        angle = 2 * np.pi * freq * t + rng.uniform(-0.5, 0.5)
        envelope = np.exp(-t * (decay + (k - 1) ** 1.2 * (0.39 if steel else 0.62)))
        wave += gain * envelope * (np.sin(angle) + 0.26 * np.sin(angle * 1.0017 + 0.9))

    for hz, gain, damping in ((101, 0.18, 19), (194, 0.1, 23), (384, 0.06, 35)):
        wave += gain * np.sin(2 * np.pi * t * hz) * np.exp(-damping * t)
    wave += rng.normal(size=len(t)) * (0.061 if steel else 0.027) * np.exp(-t * 98)
    wave *= (1 - np.exp(-t * (1100 if steel else 540))) * np.minimum(1, (length - t) / 0.08)
    # Leave headroom for stacked chords and the web player's master gain.
    wave *= 0.34 / np.abs(wave).max()
    return (wave * 32767).round().astype("<i2").tobytes()


def chunk(tag: bytes, data: bytes) -> bytes:
    return tag + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")


def group(kind: bytes, **tables: bytes) -> bytes:
    return chunk(b"LIST", kind + b"".join(chunk(key.encode(), value) for key, value in tables.items()))


def soundfont(kind: str) -> bytes:
    name = ("AGT " + kind.title()).encode()
    info = group(
        b"INFO",
        ifil=struct.pack("<HH", 2, 1),
        isng=b"EMU8000\0",
        INAM=name.ljust(20, b"\0"),
        ICOP=b"Auto Guitar Tab - MIT\0",
    )
    pcm = bytearray()
    samples, bags, generators = bytearray(), bytearray(), bytearray()
    sample_idx = 0

    # Instrument 0: Acoustic Guitar (steel or nylon)
    guitar_bag_start = 0
    for index, root in enumerate(ROOTS):
        start = len(pcm) // 2
        pcm.extend(pluck(root, kind == "steel"))
        end = len(pcm) // 2
        pcm.extend(bytes(46 * 2))
        samples.extend(
            struct.pack(
                "<20sIIIIIBbHH",
                (name + str(root).encode()).ljust(20, b"\0")[:20],
                start,
                end,
                start + 8,
                end - 8,
                RATE,
                root,
                0,
                0,
                1,
            )
        )
        low = 0 if index == 0 else root - 1
        high = 127 if index == len(ROOTS) - 1 else root + 1
        bags.extend(struct.pack("<HH", len(generators) // 4, 0))
        # keyRange, attackVolEnv, releaseVolEnv (timecents), terminal sampleID.
        generators.extend(struct.pack("<HBBHhHhHH", 43, low, high, 34, -12000, 38, -2300, 53, sample_idx))
        sample_idx += 1

    # Instrument 1: Soft Guide Flute (MIDI Program 73) for optional vocal melody guide
    guide_bag_start = len(bags) // 4
    guide_roots = list(GUIDE_ROOTS)
    for index, root in enumerate(guide_roots):
        start = len(pcm) // 2
        pcm.extend(guide_flute(root))
        end = len(pcm) // 2
        pcm.extend(bytes(46 * 2))
        samples.extend(
            struct.pack(
                "<20sIIIIIBbHH",
                (b"AGT Guide" + str(root).encode()).ljust(20, b"\0")[:20],
                start,
                end,
                start + 8,
                end - 8,
                GUIDE_RATE,
                root,
                0,
                0,
                1,
            )
        )
        low = 0 if index == 0 else root - 2
        high = 127 if index == len(guide_roots) - 1 else root + 1
        bags.extend(struct.pack("<HH", len(generators) // 4, 0))
        generators.extend(struct.pack("<HBBHhHhHH", 43, low, high, 34, -8500, 38, -2800, 53, sample_idx))
        sample_idx += 1

    total_bags = len(bags) // 4
    bags.extend(struct.pack("<HH", len(generators) // 4, 0))
    generators.extend(bytes(4))
    samples.extend(b"EOS".ljust(46, b"\0"))

    # Presets: acoustic guitar programs (0, 24, 25 -> inst 0) + guide flute (73 -> inst 1)
    preset_defs = [(name, 0, 0), (name, 24, 0), (name, 25, 0), (b"AGT Guide Flute", 73, 1)]
    phdr = b"".join(
        struct.pack("<20sHHHIII", p_name.ljust(20, b"\0")[:20], preset, 0, i, 0, 0, 0)
        for i, (p_name, preset, _) in enumerate(preset_defs)
    )
    phdr += struct.pack("<20sHHHIII", b"EOP".ljust(20, b"\0"), 0, 0, len(preset_defs), 0, 0, 0)
    pgen = b"".join(struct.pack("<HH", 41, inst_id) for _, _, inst_id in preset_defs) + bytes(4)
    inst = (
        struct.pack("<20sH", name.ljust(20, b"\0")[:20], guitar_bag_start)
        + struct.pack("<20sH", b"AGT Guide Flute".ljust(20, b"\0"), guide_bag_start)
        + struct.pack("<20sH", b"EOI".ljust(20, b"\0"), total_bags)
    )
    tables = group(
        b"pdta",
        phdr=phdr,
        pbag=b"".join(struct.pack("<HH", i, 0) for i in range(len(preset_defs) + 1)),
        pmod=bytes(10),
        pgen=pgen,
        inst=inst,
        ibag=bytes(bags),
        imod=bytes(10),
        igen=bytes(generators),
        shdr=bytes(samples),
    )
    return chunk(b"RIFF", b"sfbk" + info + group(b"sdta", smpl=bytes(pcm)) + tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Empty output directory")
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=True)
    for sound, filename in FILES.items():
        with (root / filename).open("xb") as out:
            out.write(soundfont(sound))
