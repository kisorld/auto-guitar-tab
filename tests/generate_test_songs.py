"""生成用于端到端验证的合成测试音频（含中文文件名测试、拨弦泛音吉他曲、无吉他高音旋律曲）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_io import write_wav_safe


def _pluck_tone(freq: float, dur_s: float, sr: int = 44100, amp: float = 0.25) -> np.ndarray:
    t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False)
    env = np.minimum(1.0, t / 0.008) * np.exp(-2.8 * t)
    sig = np.zeros_like(t)
    for k, weight in [(1, 1.0), (2, 0.55), (3, 0.30), (4, 0.15), (5, 0.08)]:
        if freq * k < sr * 0.45:
            sig += weight * np.sin(2 * np.pi * freq * k * t)
    return (amp * env * sig).astype(np.float32)


def _vocal_lead_tone(freq: float, dur_s: float, sr: int = 44100, amp: float = 0.28) -> np.ndarray:
    t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False)
    # 带轻微颤音的持续旋律音色（模拟无吉他歌曲中的人声/合成器主旋律）
    vibrato = 1.0 + 0.004 * np.sin(2 * np.pi * 5.2 * t)
    phase = 2 * np.pi * freq * np.cumsum(vibrato) / sr
    attack = np.minimum(1.0, t / 0.03)
    release = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.04))
    env = attack * release
    sig = 1.0 * np.sin(phase) + 0.45 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
    return (amp * env * sig).astype(np.float32)


def midi_to_hz(midi_pitch: int) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def generate_loose_arpeggio(out_dir: Path) -> Path:
    """Four bars near 90 BPM with uneven attacks, a short lead-in and a silent tail."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    signal = np.zeros(14 * sr, dtype=np.float32)
    onset = 0.34
    rng = np.random.default_rng(25)
    for chord in (
        [50, 57, 62, 66, 62, 57, 62, 66],  # D
        [45, 52, 57, 61, 57, 52, 57, 61],  # A
        [47, 54, 59, 62, 59, 54, 59, 62],  # Bm
        [43, 50, 55, 59, 55, 50, 55, 59],  # G
    ):
        for pitch in chord:
            start = round(sr * (onset + rng.normal(0, 0.018)))
            note = _pluck_tone(midi_to_hz(pitch), 0.51, sr)
            signal[start : start + len(note)] += note
            onset += rng.choice([0.315, 0.32, 0.33, 0.36, 0.34])
    wav = out_dir / "轻弹 分解和弦.wav"
    write_wav_safe(wav, signal, sr)
    return wav


def generate_syncopated(out_dir: Path) -> Path:
    """Four bars at 96 BPM, with offbeat dyads, gaps and a rolled final chord."""
    sr = 44100
    beat = 60 / 96
    y = np.zeros(round(sr * 16 * beat) + sr // 10)
    grips = [[48, 52, 55, 60, 64], [45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [43, 50, 55, 59, 67]]
    pattern = [(0, [0]), (0.75, [2]), (1.5, [3, 4]), (2, [1]), (2.75, [3]), (3.5, [2])]
    for bar, chord in enumerate(grips):
        for i, (offset, strings) in enumerate(pattern):
            if bar == 3 and offset >= 2:
                break
            for j, string in enumerate(strings):
                start = round((beat * (4 * bar + offset) + j * 0.008) * sr)
                amp = [0.4, 0.24, 0.24, 0.35, 0.26, 0.23][i]
                note = _pluck_tone(midi_to_hz(chord[string]), beat * (0.36 if i in (1, 2) else 0.49), sr, amp)
                y[start:start + len(note)] += note
    for j, pitch in enumerate(grips[-1]):
        start = round((beat * 14 + j * 0.012) * sr)
        note = _pluck_tone(midi_to_hz(pitch), beat * 1.95, sr, 0.21)
        y[start:start + len(note)] += note
    wav = out_dir / "切分伴奏.wav"
    write_wav_safe(wav, y / np.max(np.abs(y)) * 0.8, sr)
    return wav


def generate_folk_strumming(out_dir: Path) -> Path:
    """Eight bars with the same down/down-up/up-down-up figure across chord changes."""
    sr = 44100
    beat = 60 / 96
    y = np.zeros(round(sr * 32 * beat))
    grips = [[48, 52, 55, 60, 64], [45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [43, 50, 55, 59, 67]]
    for bar, chord in enumerate(grips * 2):
        for offset in (0, 1, 1.5, 2.5, 3, 3.5):
            down = offset == int(offset)
            for j, pitch in enumerate(chord if down else chord[::-1]):
                start = round((beat * (4 * bar + offset) + j * 0.009) * sr)
                note = _pluck_tone(midi_to_hz(pitch), 0.25, sr, 0.21 if down else 0.16)
                y[start:start + len(note)] += note
    wav = out_dir / "民谣扫弦.wav"
    write_wav_safe(wav, y / np.max(np.abs(y)) * 0.8, sr)
    return wav


def generate_all(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    bpm = 120.0
    beat_s = 60.0 / bpm  # 0.5s
    total_beats = 16     # 4 小节 (8 秒)
    total_len = int((total_beats + 1) * beat_s * sr)

    # 1. 木吉他分解和弦测试曲 (C - Am - F - G, 120 BPM)
    guitar_mix = np.zeros(total_len, dtype=np.float32)
    patterns = [
        [48, 55, 60, 64, 60, 55, 60, 64],  # C
        [45, 52, 57, 60, 57, 52, 57, 60],  # Am
        [41, 48, 53, 57, 53, 48, 53, 57],  # F
        [43, 50, 55, 59, 55, 50, 55, 59],  # G
    ]
    step_s = beat_s / 2.0  # 八分音符
    idx = 0
    for bar_notes in patterns:
        for pitch in bar_notes:
            st = int(idx * step_s * sr)
            tone = _pluck_tone(midi_to_hz(pitch), dur_s=step_s * 1.6, sr=sr, amp=0.30)
            end = min(total_len, st + len(tone))
            guitar_mix[st:end] += tone[: end - st]
            idx += 1

    p1 = out_dir / "测试_木吉他分解和弦.wav"
    write_wav_safe(p1, np.stack([guitar_mix, guitar_mix], axis=0), sr)

    # 2. 无吉他 Eb 大调高音旋律 + 和弦垫音测试曲（验证无吉他改编 + Capo 3 推导 + 高音折叠）
    noguitar_mix = np.zeros(total_len, dtype=np.float32)
    eb_chords = [
        (0, 4, [51, 55, 58]),   # Eb
        (4, 8, [48, 51, 55]),   # Cm
        (8, 12, [44, 48, 51]),  # Ab
        (12, 16, [46, 50, 53]), # Bb
    ]
    for b0, b1, chord_pitches in eb_chords:
        st = int(b0 * beat_s * sr)
        dur = (b1 - b0) * beat_s
        for cp in chord_pitches:
            pad = _vocal_lead_tone(midi_to_hz(cp), dur_s=dur, sr=sr, amp=0.11)
            end = min(total_len, st + len(pad))
            noguitar_mix[st:end] += pad[: end - st]

    # 高八度旋律 (Eb5 ~ Bb5, MIDI 75..82，超出舒适区以验证自动八度平移/折叠)
    melody = [
        (0, 1, 75), (1, 2, 77), (2, 4, 79),
        (4, 5, 80), (5, 6, 79), (6, 8, 75),
        (8, 10, 77), (10, 12, 75),
        (12, 14, 74), (14, 16, 75),
    ]
    for b0, b1, mp in melody:
        st = int(b0 * beat_s * sr)
        tone = _vocal_lead_tone(midi_to_hz(mp), dur_s=(b1 - b0) * beat_s * 0.92, sr=sr, amp=0.28)
        end = min(total_len, st + len(tone))
        noguitar_mix[st:end] += tone[: end - st]

    p2 = out_dir / "测试_无吉他高音旋律Eb调.wav"
    write_wav_safe(p2, np.stack([noguitar_mix, noguitar_mix], axis=0), sr)
    return p1, p2


if __name__ == "__main__":
    g_path, ng_path = generate_all(PROJECT_ROOT / "tests" / "songs")
    print("已生成测试音频:", g_path, ng_path)
