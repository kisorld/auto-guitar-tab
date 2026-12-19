"""总调度流水线：串联 S0~S8，支持分离缓存隔离、S1/S2 并行、弹唱/原版模式选择、和弦总览与独立看谱网页生成。"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arrangers.guitar import GuitarArranger
from exporters.alphatex import export_alphatex
from exporters.viewer import write_viewer
from stages.amt.build_score import build_score_json
from stages.amt.harmony import analyze_harmony
from stages.amt.preprocess import preprocess_audio
from stages.amt.select_track import select_and_transcribe
from stages.sep import BEAT_GRID_VERSION
from utils_io import AudioInputError, load_config, load_json, read_wav_safe, save_json, write_wav_safe

ProgressCallback = Callable[[int, str], None]


def _get_sep_python() -> Path:
    sep_py = PROJECT_ROOT / ".venv-sep" / "Scripts" / "python.exe"
    if sep_py.exists():
        return sep_py
    posix_py = PROJECT_ROOT / ".venv-sep" / "bin" / "python"
    return posix_py if posix_py.exists() else Path(sys.executable)


def _format_chord_grid_text(arranged: dict) -> str:
    """生成带段落划分、常用和弦按法与右手弹唱节奏型口诀的纯文本弹唱谱。"""
    meta = arranged["meta"]
    capo = meta["capo"]
    capo_line = (
        f"Capo {capo} 品 (按 {meta['shape_key']} 调指法)"
        if capo > 0
        else f"免变调夹 (按 {meta['shape_key']} 调指法)"
    )
    diags = arranged.get("chord_diagrams", [])
    grips_line = "  ".join(f"{d['name']}({d['grip_text']})" for d in diags) if diags else "标准开放和弦"
    p_guide = meta.get("practice_guide", {})
    mode = "吉他独奏谱" if meta["mode"] == "ORIGINAL" else "吉他弹唱练习谱"
    header = [
        f"曲名: {meta['title']}  [{mode}]",
        f"原调: {meta['original_key']}  |  弹奏指法: {capo_line}  |  速度: {meta['bpm']} BPM ({meta['time_signature'][0]}/{meta['time_signature'][1]})",
        f"本曲和弦按法 (6->1弦): {grips_line}",
    ]
    patterns = list(dict.fromkeys(p_guide[k] for k in ("verse_pattern", "chorus_pattern") if p_guide.get(k)))
    if patterns:
        header.append("右手练习建议: " + "  |  ".join(patterns))
    header.append("-" * 72)
    bars = arranged.get("bar_chords", [])
    rows: list[str] = []
    cur_sec_bars: list[dict] = []
    cur_sec_title = ""

    def flush_section() -> None:
        if not cur_sec_bars:
            return
        if cur_sec_title:
            rows.append(f"\n【{cur_sec_title}】")
        for i in range(0, len(cur_sec_bars), 4):
            chunk = cur_sec_bars[i : i + 4]
            cells = [f"[{b['bar']:02d}] {b['display']:<10}" for b in chunk]
            rows.append("| " + " | ".join(cells) + " |")

    for b in bars:
        if b.get("section_start") and cur_sec_bars:
            flush_section()
            cur_sec_bars = []
        if not cur_sec_bars:
            sec_cn = b.get("section_cn", "")
            pat_cn = b.get("pattern_cn", "")
            cur_sec_title = f"{sec_cn} · {pat_cn}" if (sec_cn and pat_cn) else sec_cn
        cur_sec_bars.append(b)
    flush_section()
    return "\n".join(header + rows) + "\n"


class PipelineCancelled(Exception):
    """Cooperative stop at stage boundaries or while waiting on child processes."""


def _run_stages(commands: list[tuple[str, list[str]]], check_cancel: Callable[[], None]) -> None:
    """Keep S1 and S2 parallel without blocking on either child's stdout."""
    with ExitStack() as stack:
        children = []
        try:
            for name, command in commands:
                log = stack.enter_context(tempfile.TemporaryFile())
                proc = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"}
                )
                children.append((name, proc, log))
            deadline = time.monotonic() + 3600
            while children:
                check_cancel()
                if time.monotonic() > deadline:
                    raise TimeoutError("音源分离或节拍分析超时")
                for item in children.copy():
                    name, proc, log = item
                    if proc.poll() is None:
                        continue
                    log.seek(max(0, log.tell() - 8192))
                    tail = log.read().decode("utf-8", errors="replace").strip()
                    if proc.returncode:
                        raise RuntimeError(f"{name} 执行失败 ({proc.returncode}): {tail}")
                    print(tail, flush=True)
                    children.remove(item)
                if children:
                    time.sleep(0.3)
        finally:
            for _, proc, _ in children:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def _read_cache(path: Path) -> dict:
    try:
        data = load_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _valid_stems(directory: Path, model: str, skip: bool, duration: float, sr: int) -> bool:
    import soundfile as sf

    meta = _read_cache(directory / "stems_meta.json")
    if skip:
        if meta.get("mode") != "bypass_separation":
            return False
        names = ("guitar",)
    else:
        stems = meta.get("stems")
        if (
            meta.get("model") != model
            or not isinstance(stems, dict)
            or not {"vocals", "guitar"} <= stems.keys()
        ):
            return False
        names = tuple(stems)
    for name in names:
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            return False
        path = directory / f"{name}.wav"
        if path.is_symlink() or not path.is_file():
            return False
        try:
            info = sf.info(path)
        except (OSError, RuntimeError, ValueError):
            return False
        if info.samplerate != sr or info.channels != 1 or abs(info.duration - duration) > 0.05:
            return False
    return True


def _valid_beats(meta: dict, duration: float) -> bool:
    def number(value):
        return isinstance(value, (int, float)) and math.isfinite(value)

    bpm, seconds, signature = (meta.get(key) for key in ("bpm", "duration_s", "time_signature"))
    if not number(bpm) or bpm <= 0 or not number(seconds) or abs(seconds - duration) > 0.05:
        return False
    if (
        not isinstance(signature, list)
        or len(signature) != 2
        or not all(type(n) is int and n > 0 for n in signature)
    ):
        return False
    for key, minimum in (("beats", 2), ("downbeats", 1)):
        grid = meta.get(key)
        if not isinstance(grid, list) or len(grid) < minimum or not all(map(number, grid)):
            return False
        if any(a >= b for a, b in zip(grid, grid[1:])):
            return False
    return True


def run_pipeline(
    audio_path: Path,
    job_id: str | None = None,
    preview: bool = False,
    preview_seconds: float | None = None,
    skip_separation: bool = False,
    prefer_mode: str = "auto",
    title: str | None = None,
    progress_cb: ProgressCallback | None = None,
    *,
    jobs_root: Path | None = None,
    cache_root: Path | None = None,
    duration_limit: int | None = None,
    create_viewer: bool = True,
    cancel_cb: Callable[[], bool] | None = None,
    cache_cb: Callable[[str], None] | None = None,
    arrangement_mode: str | None = None,
) -> dict:
    """运行完整吉他扒谱流程并返回结果摘要。"""
    t_start = time.perf_counter()
    cfg = load_config()

    def check_cancel() -> None:
        if cancel_cb and cancel_cb():
            raise PipelineCancelled

    def report(pct: int, msg: str) -> None:
        check_cancel()
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb is not None:
            progress_cb(pct, msg)

    if job_id is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{stamp}_{uuid.uuid4().hex[:6]}"

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", job_id):
        raise ValueError("无效的任务编号")
    job_dir = (jobs_root or PROJECT_ROOT / "jobs") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    max_sec = None
    if preview:
        max_sec = (
            float(cfg["preview"].get("default_seconds", 60.0)) if preview_seconds is None else preview_seconds
        )
        if not 0 < max_sec < float("inf"):
            raise ValueError("预览时长必须为正数")
        if duration_limit is not None:
            max_sec = min(max_sec, duration_limit)

    report(5, "正在读取音频，检查本机缓存…")
    prep = preprocess_audio(
        audio_path,
        job_dir,
        preview_seconds=max_sec,
        skip_separation=skip_separation,
        duration_limit=duration_limit,
    )
    fingerprint = prep["fingerprint"]
    input_wav = Path(prep["input_wav"])
    song_title = title or Path(audio_path).stem

    if cache_cb:
        cache_cb(fingerprint)
    cache_dir = (cache_root or PROJECT_ROOT / "cache") / fingerprint
    cached_stems_dir = cache_dir / "stems"
    cached_beats_json = cache_dir / "beats.json"

    stems_meta_file = cached_stems_dir / "stems_meta.json"
    analysis_sr = int(cfg["cpu"].get("analysis_sr", 22050))
    stems_ready = _valid_stems(
        cached_stems_dir, cfg["cpu"]["demucs_model"], skip_separation, prep["duration_s"], analysis_sr
    )
    cached_beats = _read_cache(cached_beats_json)
    beats_ready = cached_beats.get("grid_version") == BEAT_GRID_VERSION and _valid_beats(
        cached_beats, prep["duration_s"]
    )
    cache_hit = bool(stems_ready and beats_ready)

    sep_py = _get_sep_python()
    sep_script = PROJECT_ROOT / "stages" / "sep" / "separate.py"
    beats_script = PROJECT_ROOT / "stages" / "sep" / "beats.py"
    cpu_threads = int(cfg["cpu"].get("torch_threads", 8))

    if skip_separation and not cache_hit:
        report(10, "正在准备吉他独奏音轨…")
        cached_stems_dir.mkdir(parents=True, exist_ok=True)
        guitar_wav = cached_stems_dir / "guitar.wav"
        y_mono, sr_a = read_wav_safe(guitar_wav if stems_ready else input_wav, target_sr=analysis_sr, mono=True)
        if not stems_ready:
            write_wav_safe(guitar_wav, y_mono, sr_a)
            save_json(stems_meta_file, {"mode": "bypass_separation"})
            stems_ready = True
        if not beats_ready:
            from stages.sep.beats import try_regular_beats

            beats_ready = try_regular_beats(y_mono, sr_a, cached_beats_json)
        del y_mono

    cache_dir.mkdir(parents=True, exist_ok=True)
    commands = []
    if cache_hit:
        report(55, "已找到相同录音，正在复用音轨与节拍。")
    else:
        progress_file = job_dir / ".separation-progress.json"
        if not stems_ready:
            progress_file.unlink(missing_ok=True)
            report(12, "正在分离人声和乐器音轨，首次使用需要加载模型…")
            commands.append(
                (
                    "音源分离",
                    [
                        str(sep_py),
                        str(sep_script),
                        "--input",
                        str(input_wav),
                        "--out-dir",
                        str(cached_stems_dir),
                        "--threads",
                        str(cpu_threads),
                        "--progress-file",
                        str(progress_file),
                    ],
                )
            )
        if not beats_ready:
            report(15, "正在分离音轨并分析节拍…" if not stems_ready else "正在分析节拍与强拍…")
            commands.append(
                (
                    "节拍分析",
                    [
                        str(sep_py),
                        str(beats_script),
                        "--input",
                        str(input_wav),
                        "--out",
                        str(cached_beats_json),
                        "--threads",
                        "2",
                    ],
                )
            )
        last_progress = 15

        def monitor():
            nonlocal last_progress
            check_cancel()
            if stems_ready:
                return
            percent = _read_cache(progress_file).get("percent")
            if isinstance(percent, int) and 0 <= percent <= 100:
                overall = 15 + int(38 * percent / 100)
                if overall > last_progress:
                    report(overall, "正在分离人声、吉他和伴奏…" if percent < 100 else "正在保存分离音轨…")
                    last_progress = overall

        if commands:
            try:
                _run_stages(commands, monitor)
                monitor()
            finally:
                progress_file.unlink(missing_ok=True)
        report(58, "音轨与节拍分析完成。")

    beats_info = load_json(cached_beats_json)
    save_json(job_dir / "beats.json", beats_info)

    effective_mode = "guitar" if skip_separation and prefer_mode == "auto" else prefer_mode
    report(65, "正在提取旋律与音符…")
    selection_info = select_and_transcribe(
        cached_stems_dir, job_dir, prefer_mode=effective_mode, beats=beats_info["beats"],
        arrangement_mode=arrangement_mode,
    )
    notes = load_json(job_dir / "notes.json")
    if not notes and selection_info["mode"] == "ORIGINAL":
        raise AudioInputError("未识别到可用的吉他音符，请尝试弹唱模式或更清晰的录音。")

    report(80, "正在识别调性和每小节的和弦…")
    bass_wav_p = Path(selection_info["bass_wav"]) if selection_info.get("bass_wav") else None
    harmony_info = analyze_harmony(
        harmony_wav=Path(selection_info["harmony_wav"]),
        beats=beats_info["beats"],
        job_dir=job_dir,
        downbeats=beats_info["downbeats"],
        beats_per_bar=int(beats_info["time_signature"][0]),
        bass_wav=bass_wav_p,
        reduce_high_melody=selection_info["mode"] == "LEAD"
        and selection_info["harmony_source"] == "accompaniment_mix",
    )

    report(86, "正在对齐音符和节拍…")
    score_json_path = job_dir / "score.json"
    score = build_score_json(
        title=song_title,
        beats_info=beats_info,
        selection_info=selection_info,
        notes=notes,
        harmony_info=harmony_info,
        out_path=score_json_path,
    )

    report(92, "正在编排指法、节奏和变调夹位置…")
    arranger = GuitarArranger()
    arranged = arranger.arrange(score, arrangement_mode=arrangement_mode)
    if not any(track["events"] for track in arranged["tracks"]):
        raise AudioInputError("没有识别到可演奏的音符或和弦，请换用更清晰的录音。")
    save_json(job_dir / "arranged_guitar.json", arranged)

    report(96, "正在生成和弦谱和六线谱…")
    atex_path = job_dir / "output.atex"
    atex_text = export_alphatex(arranged, out_path=atex_path)

    chord_txt_path = job_dir / "chord_sheet.txt"
    chord_txt_path.write_text(_format_chord_grid_text(arranged), encoding="utf-8")

    total_elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "job_id": job_id,
        "title": song_title,
        "fingerprint": fingerprint,
        "cache_hit": cache_hit,
        "preview": preview,
        "duration_s": prep["duration_s"],
        "bpm": arranged["meta"]["bpm"],
        "time_signature": arranged["meta"]["time_signature"],
        "original_key": arranged["meta"]["original_key"],
        "shape_key": arranged["meta"]["shape_key"],
        "capo": arranged["meta"]["capo"],
        "mode": arranged["meta"]["mode"],
        "tab_source": arranged["meta"]["tab_source"],
        "note_count": selection_info["note_count"],
        "chord_count": len(arranged["chords"]),
        "num_bars": arranged["meta"]["num_bars"],
        "bar_chords": arranged["bar_chords"],
        "chord_diagrams": arranged.get("chord_diagrams", []),
        "practice_guide": arranged["meta"].get("practice_guide", {}),
        "elapsed_sec": total_elapsed,
        "files": {
            "job_dir": str(job_dir),
            "alphatex": str(atex_path),
            "chord_sheet": str(chord_txt_path),
            "score_json": str(score_json_path),
        },
    }
    if create_viewer:
        write_viewer(atex_text, summary, job_dir / "tab_viewer.html")
        summary["files"]["viewer_html"] = str(job_dir / "tab_viewer.html")
    summary["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    save_json(job_dir / "summary.json", summary)
    report(100, f"吉他谱生成完成！总耗时 {summary['elapsed_sec']:.1f}s")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="吉他自动扒谱工具 CLI (纯 CPU 优化版)")
    parser.add_argument("audio", type=Path, help="输入音乐文件路径 (mp3/wav/flac/m4a)")
    parser.add_argument("--preview", action="store_true", help="快速预览模式（默认仅处理前 60 秒）")
    parser.add_argument("--preview-seconds", type=float, default=None, help="自定义预览秒数")
    parser.add_argument(
        "--mode",
        choices=["auto", "lead", "guitar"],
        default="auto",
        help="出谱模式: auto(默认智能判断) / lead(弹唱和弦+主旋律谱) / guitar(原版复音吉他声部)",
    )
    parser.add_argument(
        "--skip-separation", action="store_true", help="跳过音源分离（仅限无伴奏单把吉他纯干声！）"
    )
    parser.add_argument("--title", type=str, default=None, help="自定义谱面标题")
    parser.add_argument("--arrangement-mode", choices=["singable", "follow", "pattern"], help="覆盖本次弹唱编配模式")
    args = parser.parse_args()

    summary = run_pipeline(
        audio_path=args.audio,
        preview=args.preview,
        preview_seconds=args.preview_seconds,
        skip_separation=args.skip_separation,
        prefer_mode=args.mode,
        arrangement_mode=args.arrangement_mode,
        title=args.title,
    )
    print("\n================ 出谱摘要 ================")
    print(f"曲名       : {summary['title']}")
    print(
        f"扒谱模式   : {'原版吉他声部' if summary['mode'] == 'ORIGINAL' else '弹唱和弦 + 主旋律 (' + summary['tab_source'] + ')'}"
    )
    print(f"原曲调性   : {summary['original_key']}  |  BPM: {summary['bpm']}")
    print(
        f"变调夹建议 : {'Capo ' + str(summary['capo']) + ' 品' if summary['capo'] > 0 else '免变调夹'} (按 {summary['shape_key']} 调指法)"
    )
    print(f"总小节数   : {summary['num_bars']} 小节  |  音符数: {summary['note_count']}")
    print(f"和弦总览谱 : {summary['files']['chord_sheet']}")
    print(f"网页看谱   : {summary['files']['viewer_html']}")
    print("==========================================")


if __name__ == "__main__":
    main()
