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
ROOTS = range(36, 88, 3)
FILES = {
    "steel": "studio_acoustic_steel_hd.sf2",
    "nylon": "studio_classical_nylon_hd.sf2",
}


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
    for index, root in enumerate(ROOTS):
        start = len(pcm) // 2
        pcm.extend(pluck(root, kind == "steel"))
        end = len(pcm) // 2
        pcm.extend(bytes(46 * 2))
        samples.extend(
            struct.pack(
                "<20sIIIIIBbHH",
                name + str(root).encode(),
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
        generators.extend(struct.pack("<HBBHhHhHH", 43, low, high, 34, -12000, 38, -2300, 53, index))
    bags.extend(struct.pack("<HH", len(generators) // 4, 0))
    generators.extend(bytes(4))
    samples.extend(b"EOS".ljust(46, b"\0"))

    # Accept the two standard acoustic guitar MIDI programs plus program zero.
    presets = [0, 24, 25]
    phdr = b"".join(
        struct.pack("<20sHHHIII", name, preset, 0, i, 0, 0, 0) for i, preset in enumerate(presets)
    )
    phdr += struct.pack("<20sHHHIII", b"EOP", 0, 0, len(presets), 0, 0, 0)
    tables = group(
        b"pdta",
        phdr=phdr,
        pbag=b"".join(struct.pack("<HH", i, 0) for i in range(len(presets) + 1)),
        pmod=bytes(10),
        pgen=struct.pack("<HH", 41, 0) * len(presets) + bytes(4),
        inst=struct.pack("<20sH20sH", name, 0, b"EOI", len(ROOTS)),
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
