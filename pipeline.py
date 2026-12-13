"""总调度流水线：串联 S0~S8，支持分离缓存隔离、S1/S2 并行、弹唱/原版模式选择、和弦总览与独立看谱网页生成。"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arrangers.guitar import GuitarArranger
from exporters.alphatex import export_alphatex
from stages.amt.build_score import build_score_json
from stages.amt.harmony import analyze_harmony
from stages.amt.preprocess import preprocess_audio
from stages.amt.select_track import select_and_transcribe
from utils_io import load_config, load_json, read_wav_safe, save_json, write_wav_safe

ProgressCallback = Callable[[int, str], None]


def _get_sep_python() -> Path:
    sep_py = PROJECT_ROOT / ".venv-sep" / "Scripts" / "python.exe"
    if sep_py.exists():
        return sep_py
    return Path(sys.executable)


def _format_chord_grid_text(arranged: dict) -> str:
    """生成带段落划分、常用和弦按法与右手弹唱节奏型口诀的纯文本弹唱谱。"""
    meta = arranged["meta"]
    capo = meta["capo"]
    capo_line = f"Capo {capo} 品 (按 {meta['shape_key']} 调指法)" if capo > 0 else f"免变调夹 (按 {meta['shape_key']} 调指法)"
    diags = arranged.get("chord_diagrams", [])
    grips_line = "  ".join(f"{d['name']}({d['grip_text']})" for d in diags) if diags else "标准开放和弦"
    p_guide = meta.get("practice_guide", {})
    header = [
        f"曲名: {meta['title']}  [日常吉他弹唱练习谱]",
        f"原调: {meta['original_key']}  |  弹奏指法: {capo_line}  |  速度: {meta['bpm']} BPM ({meta['time_signature'][0]}/{meta['time_signature'][1]})",
        f"本曲和弦按法 (6->1弦): {grips_line}",
        f"右手练习建议: {p_guide.get('verse_pattern', '主歌 53231323 分解')}  |  {p_guide.get('chorus_pattern', '副歌 ↓ ↓↑ ‿↑↓↑ 扫弦')}",
        "-" * 72,
    ]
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


def _generate_standalone_viewer(atex_text: str, arranged: dict, summary: dict, out_html: Path) -> None:
    """生成包含【小节和弦弹唱总览】+【alphaTab 五线谱/六线谱同步播放】的独立 HTML。"""
    atex_json = json.dumps(atex_text, ensure_ascii=False)
    bars_json = json.dumps(arranged.get("bar_chords", []), ensure_ascii=False)
    diags_json = json.dumps(arranged.get("chord_diagrams", []), ensure_ascii=False)
    guide_json = json.dumps(arranged["meta"].get("practice_guide", {}), ensure_ascii=False)
    title_esc = html.escape(str(summary["title"]))
    mode_desc = "原版吉他声部" if summary["mode"] == "ORIGINAL" else "日常吉他弹唱谱 (前奏 + 主歌分解 + 副歌扫弦)"
    meta_line = (
        f"原调: {summary['original_key']} | "
        f"{'变调夹 Capo ' + str(summary['capo']) + ' 品' if summary['capo'] > 0 else '免变调夹'} "
        f"(按 {summary['shape_key']} 调指法) | "
        f"BPM: {summary['bpm']} | 模式: {mode_desc}"
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>{title_esc} - 吉他谱</title>
  <script src="../../web/vendor/acoustic_master.js"></script>
  <script src="../../web/vendor/alphatab/alphaTab.min.js"></script>
  <style>
    body {{ font-family: "Microsoft YaHei", system-ui, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; }}
    header {{ background: #0f172a; color: #fff; padding: 16px 28px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; position: sticky; top: 0; z-index: 100; }}
    .meta {{ font-size: 13px; color: #cbd5e1; margin-top: 4px; }}
    .controls {{ display: flex; gap: 10px; align-items: center; }}
    button, select {{ padding: 8px 14px; border-radius: 6px; border: none; font-size: 14px; cursor: pointer; }}
    button.primary {{ background: #2563eb; color: white; font-weight: 600; }}
    button.primary:hover {{ background: #1d4ed8; }}
    .wrap {{ max-width: 1140px; margin: 20px auto; padding: 0 16px; }}
    .card {{ background: #fff; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.05); padding: 18px 22px; margin-bottom: 18px; }}
    .chord-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(135px, 1fr)); gap: 8px; margin-top: 10px; }}
    .chord-cell {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 10px; background: #f8fafc; font-size: 14px; }}
    .chord-cell.sec-chorus {{ background: #eff6ff; border-color: #bfdbfe; }}
    .chord-cell .bn {{ font-size: 11px; color: #64748b; margin-right: 6px; }}
    .chord-cell .cn {{ font-weight: 700; color: #1d4ed8; }}
    .sec-tag {{ font-size: 10px; background: #dbeafe; color: #1e40af; border-radius: 4px; padding: 1px 5px; margin-right: 4px; font-weight: 600; }}
    .practice-tips {{ margin-top: 8px; padding: 8px 12px; background: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; font-size: 13px; color: #334155; line-height: 1.65; }}
    .at-cursor-bar {{ background: rgba(255, 242, 0, 0.25); }}
    .at-cursor-beat {{ background: rgba(37, 99, 235, 0.8); width: 3px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <div style="font-size:18px;font-weight:700;">{title_esc}</div>
      <div class="meta">{html.escape(meta_line)}</div>
    </div>
    <div class="controls">
      <select id="sfSel" title="切换高保真原声木吉他实录音源">
        <option value="steel" selected>民谣木吉他 (Seagull 钢弦实录 HD)</option>
        <option value="nylon">古典木吉他 (西班牙尼龙弦 · 电容麦 HD)</option>
      </select>
      <select id="trackSel" title="切换吉他谱分轨"></select>
      <select id="staveSel" title="切换六线谱/五线谱显示">
        <option value="tab" selected>纯吉他六线谱 (带节拍连线)</option>
        <option value="scoretab">五线谱 + 六线谱 (均带节拍连线)</option>
      </select>
      <button class="primary" id="playBtn" disabled>加载吉他音源中...</button>
      <button id="stopBtn">停止</button>
      <select id="speedSel">
        <option value="0.5">0.5x 慢速拆解</option>
        <option value="0.75">0.75x 慢练</option>
        <option value="0.85">0.85x 舒适跟唱</option>
        <option value="0.9">0.9x 微慢跟练</option>
        <option value="1" selected>1.0x 原速</option>
        <option value="1.15">1.15x</option>
      </select>
    </div>
  </header>
  <div class="wrap">
    <div class="card">
      <div style="font-weight:700;font-size:15px;">弹唱练习指南 &amp; 小节和弦走向（按 {html.escape(str(summary['shape_key']))} 调开放指法弹奏）</div>
      <div class="practice-tips" id="practiceTips"></div>
      <div class="chord-grid" id="chordGrid"></div>
    </div>
    <div class="card"><div id="alphaTab"></div></div>
  </div>
  <script>
    const bars = {bars_json};
    const diags = {diags_json};
    const guide = {guide_json};
    const gripHtml = diags.length
      ? `<div><b>左手本曲和弦 (6→1弦)：</b>` + diags.map(d => `<code style="background:#e2e8f0;padding:1px 6px;border-radius:4px;margin-right:6px;">${{d.name}}: ${{d.grip_text}}</code>`).join('') + `</div>`
      : '';
    const patHtml = guide.verse_pattern
      ? `<div><b>右手弹唱节奏型：</b>${{guide.verse_pattern}} &nbsp;|&nbsp; ${{guide.chorus_pattern || ''}}</div>`
      : '';
    document.getElementById('practiceTips').innerHTML = gripHtml + patHtml;
    document.getElementById('chordGrid').innerHTML = bars.map(b => {{
      const badge = b.section_start && b.section_cn ? `<span class="sec-tag">${{b.section_cn}}</span>` : '';
      const cls = b.section === 'CHORUS' ? 'chord-cell sec-chorus' : 'chord-cell';
      return `<div class="${{cls}}"><span class="bn">#${{b.bar}}</span>${{badge}}<span class="cn">${{b.display}}</span></div>`;
    }}).join('');
    const texData = {atex_json};
    const isHttpProto = window.location.protocol.startsWith('http');
    const api = new alphaTab.AlphaTabApi(document.getElementById('alphaTab'), {{
      core: {{
        fontDirectory: '../../web/vendor/alphatab/font/',
        useWorkers: isHttpProto
      }},
      display: {{
        staveProfile: 'Tab'
      }},
      notation: {{
        rhythmMode: 'ShowWithBars',
        rhythmHeight: 22,
        elements: {{
          effectLetRing: false,
          effectDynamics: false
        }}
      }},
      player: {{
        enablePlayer: true,
        enableCursor: true,
        enableUserInteraction: true
      }}
    }});
    const playBtn = document.getElementById('playBtn');
    const trackSel = document.getElementById('trackSel');
    const sfSel = document.getElementById('sfSel');
    function syncActiveTrackPlayback() {{
      if (!api || !api.score || !api.score.tracks || !api.score.tracks.length) return;
      const idx = Math.max(0, Math.min(api.score.tracks.length - 1, parseInt(trackSel.value || '0', 10) || 0));
      api.score.tracks.forEach((tr, i) => {{
        const active = (i === idx);
        api.changeTrackMute([tr], !active);
        api.changeTrackSolo([tr], active);
      }});
    }}
    api.scoreLoaded.on((score) => {{
      trackSel.innerHTML = score.tracks.map((t, i) => `<option value="${{i}}">${{t.name}}</option>`).join('');
      trackSel.value = '0';
      syncActiveTrackPlayback();
    }});
    trackSel.onchange = (e) => {{
      const idx = parseInt(e.target.value, 10);
      if (api.score && api.score.tracks[idx]) {{
        api.renderTracks([api.score.tracks[idx]]);
        syncActiveTrackPlayback();
      }}
    }};
    document.getElementById('staveSel').onchange = (e) => {{
      api.settings.display.staveProfile = e.target.value === 'tab' ? 3 : 1;
      api.settings.notation.rhythmMode = 2;
      api.updateSettings();
      api.render();
    }};
    api.midiLoaded.on(() => syncActiveTrackPlayback());
    api.playerReady.on(() => {{
      syncActiveTrackPlayback();
      playBtn.disabled = false;
      playBtn.textContent = '播放 / 暂停';
    }});
    playBtn.onclick = () => api.playPause();
    document.getElementById('stopBtn').onclick = () => api.stop();
    document.getElementById('speedSel').onchange = (e) => {{ api.playbackSpeed = parseFloat(e.target.value); }};
    api.tex(texData);

    const sfCache = {{}};
    async function decodeBase64OffThread(b64) {{
      try {{
        // 利用浏览器底层 C++ 异步解码 data URL，彻底避免主线程百万次 charCodeAt 循环卡顿
        const res = await fetch('data:application/octet-stream;base64,' + b64);
        const buf = await res.arrayBuffer();
        return new Uint8Array(buf);
      }} catch (_) {{
        const bin = atob(b64);
        const len = bin.length;
        const bytes = new Uint8Array(len);
        const chunk = 262144;
        for (let offset = 0; offset < len; offset += chunk) {{
          const end = Math.min(offset + chunk, len);
          for (let i = offset; i < end; i++) bytes[i] = bin.charCodeAt(i);
          if (end < len) await new Promise(r => setTimeout(r, 0));
        }}
        return bytes;
      }}
    }}
    function loadOfflineSf(kind) {{
      playBtn.disabled = true;
      playBtn.textContent = '加载木吉他音源...';
      if (sfCache[kind]) {{
        api.loadSoundFont(sfCache[kind], false);
        return;
      }}
      const isNylon = kind === 'nylon';
      if (isHttpProto) {{
        const httpSfUrl = isNylon
          ? '../../web/soundfonts/studio_classical_nylon_hd.sf2'
          : '../../web/soundfonts/studio_acoustic_steel_hd.sf2';
        fetch(httpSfUrl).then(r => r.arrayBuffer()).then(buf => {{
          const bytes = new Uint8Array(buf);
          sfCache[kind] = bytes;
          api.loadSoundFont(bytes, false);
        }});
        return;
      }}
      const scriptUrl = isNylon
        ? '../../web/soundfonts/studio_classical_nylon_hd_sf2.js'
        : '../../web/soundfonts/studio_acoustic_steel_hd_sf2.js';
      const varName = isNylon ? 'STUDIO_NYLON_SF2_B64' : 'STUDIO_STEEL_SF2_B64';
      const sfScript = document.createElement('script');
      sfScript.async = true;
      sfScript.src = scriptUrl;
      sfScript.onload = async () => {{
        const b64 = window[varName];
        delete window[varName];
        if (b64) {{
          const bytes = await decodeBase64OffThread(b64);
          sfCache[kind] = bytes;
          api.loadSoundFont(bytes, false);
        }}
      }};
      document.body.appendChild(sfScript);
    }}
    sfSel.onchange = () => {{
      api.pause();
      loadOfflineSf(sfSel.value);
    }};
    // 等谱面完全绘制完成后，再非阻塞异步加载 4.3MB 轻量母带木吉他音源（开网页与滚动全程零卡顿）
    let initialSfTriggered = false;
    api.postRenderFinished.on(() => {{
      if (!initialSfTriggered) {{
        initialSfTriggered = true;
        setTimeout(() => loadOfflineSf('steel'), 40);
      }}
    }});
  </script>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def run_pipeline(
    audio_path: Path,
    job_id: str | None = None,
    preview: bool = False,
    preview_seconds: float | None = None,
    skip_separation: bool = False,
    prefer_mode: str = "auto",
    title: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """运行完整吉他扒谱流程并返回结果摘要。"""
    t_start = time.perf_counter()
    cfg = load_config()

    def report(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb is not None:
            progress_cb(pct, msg)

    if job_id is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{stamp}_{uuid.uuid4().hex[:6]}"

    job_dir = PROJECT_ROOT / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    max_sec = None
    if preview:
        max_sec = preview_seconds or float(cfg["preview"].get("default_seconds", 60.0))

    report(5, "S0 正在转码音频并检查本地缓存...")
    prep = preprocess_audio(
        audio_path,
        job_dir,
        preview_seconds=max_sec,
        skip_separation=skip_separation,
    )
    fingerprint = prep["fingerprint"]
    input_wav = Path(prep["input_wav"])
    song_title = title or Path(audio_path).stem

    cache_dir = PROJECT_ROOT / "cache" / fingerprint
    cached_stems_dir = cache_dir / "stems"
    cached_beats_json = cache_dir / "beats.json"

    # 校验缓存必须真正包含合法分离结果（若是完整分离模式，必须存在 vocals.wav 等多轨，杜绝旧直通污染）
    stems_meta_file = cached_stems_dir / "stems_meta.json"
    stems_ready = False
    if stems_meta_file.exists():
        meta_obj = load_json(stems_meta_file)
        if skip_separation:
            stems_ready = (cached_stems_dir / "guitar.wav").exists()
        else:
            stems_ready = (
                meta_obj.get("mode") != "bypass_separation"
                and (cached_stems_dir / "vocals.wav").exists()
                and (cached_stems_dir / "guitar.wav").exists()
            )
    beats_ready = cached_beats_json.exists()

    sep_py = _get_sep_python()
    sep_script = PROJECT_ROOT / "stages" / "sep" / "separate.py"
    beats_script = PROJECT_ROOT / "stages" / "sep" / "beats.py"
    cpu_threads = int(cfg["cpu"].get("torch_threads", 8))

    if skip_separation and not stems_ready:
        report(20, "已启用纯吉他单轨直通（仅限无伴奏单把吉他录音），正在准备音轨...")
        cached_stems_dir.mkdir(parents=True, exist_ok=True)
        y_mono, sr_a = read_wav_safe(input_wav, target_sr=int(cfg["cpu"].get("analysis_sr", 22050)), mono=True)
        write_wav_safe(cached_stems_dir / "guitar.wav", y_mono, sr_a)
        save_json(stems_meta_file, {"mode": "bypass_separation"})
        stems_ready = True

    procs: list[tuple[str, subprocess.Popen]] = []
    cache_dir.mkdir(parents=True, exist_ok=True)

    if stems_ready and beats_ready:
        report(55, f"命中本地音轨缓存 ({fingerprint})，直接复用分离结果！")
    else:
        if not stems_ready:
            report(12, f"S1 启动 Demucs 6 轨音源分离 (纯 CPU {cpu_threads} 线程优化，整曲首次约需 1~3 分钟)...")
            p_sep = subprocess.Popen(
                [
                    str(sep_py),
                    str(sep_script),
                    "--input",
                    str(input_wav),
                    "--out-dir",
                    str(cached_stems_dir),
                    "--threads",
                    str(cpu_threads),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            procs.append(("S1 音源分离", p_sep))

        if not beats_ready:
            report(15, "S2 并行启动节拍、半速纠错与和声强拍对齐...")
            p_beats = subprocess.Popen(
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
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            procs.append(("S2 节拍分析", p_beats))

        for name, proc in procs:
            output_lines = []
            if proc.stdout is not None:
                for line in proc.stdout:
                    clean = line.strip()
                    if clean:
                        output_lines.append(clean)
                        print(f"  {clean}", flush=True)
            ret = proc.wait()
            if ret != 0:
                tail = "\n".join(output_lines[-15:])
                raise RuntimeError(f"{name} 执行失败 (退出码 {ret}):\n{tail}")

        report(58, "S1/S2 音源分离与节拍分析完成，已写入缓存。")

    beats_info = load_json(cached_beats_json)
    save_json(job_dir / "beats.json", beats_info)

    effective_mode = "guitar" if skip_separation and prefer_mode == "auto" else prefer_mode
    report(65, f"S3/S4 正在提取旋律与音符 (模式={effective_mode})...")
    selection_info = select_and_transcribe(cached_stems_dir, job_dir, prefer_mode=effective_mode)
    notes = load_json(job_dir / "notes.json")

    report(80, "S5 正在融合 Bass 根音与伴奏色度识别调性及小节和弦...")
    bass_wav_p = Path(selection_info["bass_wav"]) if selection_info.get("bass_wav") else None
    harmony_info = analyze_harmony(
        harmony_wav=Path(selection_info["harmony_wav"]),
        beats=beats_info["beats"],
        job_dir=job_dir,
        downbeats=beats_info["downbeats"],
        beats_per_bar=int(beats_info["time_signature"][0]),
        bass_wav=bass_wav_p,
    )

    report(86, "S6 正在构建统一中间层 Score JSON...")
    score_json_path = job_dir / "score.json"
    score = build_score_json(
        title=song_title,
        beats_info=beats_info,
        selection_info=selection_info,
        notes=notes,
        harmony_info=harmony_info,
        out_path=score_json_path,
    )

    report(92, "S7 正在计算变调夹、连音节奏与吉他最优指法 (Viterbi DP)...")
    arranger = GuitarArranger()
    arranged = arranger.arrange(score)
    save_json(job_dir / "arranged_guitar.json", arranged)

    report(96, "S8 正在导出和弦总览、alphaTex 吉他谱与网页预览器...")
    atex_path = job_dir / "output.atex"
    atex_text = export_alphatex(arranged, out_path=atex_path)

    chord_txt_path = job_dir / "chord_sheet.txt"
    chord_txt_path.write_text(_format_chord_grid_text(arranged), encoding="utf-8")

    total_elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "job_id": job_id,
        "title": song_title,
        "fingerprint": fingerprint,
        "cache_hit": bool(stems_ready and beats_ready and not procs),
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
            "viewer_html": str(job_dir / "tab_viewer.html"),
        },
    }
    _generate_standalone_viewer(atex_text, arranged, summary, job_dir / "tab_viewer.html")
    save_json(job_dir / "summary.json", summary)
    report(100, f"吉他谱生成完成！总耗时 {total_elapsed:.1f}s -> {job_dir / 'tab_viewer.html'}")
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
    parser.add_argument("--skip-separation", action="store_true", help="跳过音源分离（仅限无伴奏单把吉他纯干声！）")
    parser.add_argument("--title", type=str, default=None, help="自定义谱面标题")
    args = parser.parse_args()

    summary = run_pipeline(
        audio_path=args.audio,
        preview=args.preview,
        preview_seconds=args.preview_seconds,
        skip_separation=args.skip_separation,
        prefer_mode=args.mode,
        title=args.title,
    )
    print("\n================ 出谱摘要 ================")
    print(f"曲名       : {summary['title']}")
    print(f"扒谱模式   : {'原版吉他声部' if summary['mode'] == 'ORIGINAL' else '弹唱和弦 + 主旋律 (' + summary['tab_source'] + ')'}")
    print(f"原曲调性   : {summary['original_key']}  |  BPM: {summary['bpm']}")
    print(f"变调夹建议 : {'Capo ' + str(summary['capo']) + ' 品' if summary['capo'] > 0 else '免变调夹'} (按 {summary['shape_key']} 调指法)")
    print(f"总小节数   : {summary['num_bars']} 小节  |  音符数: {summary['note_count']}")
    print(f"和弦总览谱 : {summary['files']['chord_sheet']}")
    print(f"网页看谱   : {summary['files']['viewer_html']}")
    print("==========================================")


if __name__ == "__main__":
    main()
