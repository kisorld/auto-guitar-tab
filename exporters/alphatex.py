r"""S8 alphaTex 谱面导出器：
- 支持多音轨导出：
  1. 吉他弹唱谱（前奏低把位引子 + 主歌分解伴奏 + 副歌民谣扫弦）
  2. 纯分解弹唱谱（全曲舒缓指弹分解伴奏）
  3. 指弹独奏参考（人声主旋律 + 和弦音合奏）
- 自动在谱面顶部生成本曲用到的【标准六线谱和弦指法图 (\chord)】
- 支持段落标记框 (\section "主歌" "分解伴奏" / "副歌" "民谣扫弦")
- 支持上下扫弦方向标记 ({bd N} 下扫 ↓ / {bu N} 上扫 ↑)、4/4 拍半小节切分连音标准排版、自然延音 ({lr}) 与强弱层次 ({dy})。
"""
from __future__ import annotations

from pathlib import Path

DURATION_TABLE: list[tuple[int, int, bool]] = [
    (16, 1, False),
    (12, 2, True),
    (8, 2, False),
    (6, 4, True),
    (4, 4, False),
    (3, 8, True),
    (2, 8, False),
    (1, 16, False),
]


def decompose_ticks(ticks: int) -> list[tuple[int, int, bool]]:
    rem = max(0, int(ticks))
    parts: list[tuple[int, int, bool]] = []
    while rem > 0:
        for t_len, denom, dotted in DURATION_TABLE:
            if t_len <= rem:
                parts.append((t_len, denom, dotted))
                rem -= t_len
                break
    return parts


def _escape_quote(text: str) -> str:
    return " ".join(text.splitlines()).replace("\\", "/").replace('"', "'")


def _format_chord_diagram_directive(diag: dict) -> str:
    """生成 alphaTex 顶部六线谱和弦指法格子图指令，高把位横按自动附带 firstfret。"""
    name = _escape_quote(str(diag["name"]))
    frets = list(diag["frets_1_to_6"])
    nz = [int(f) for f in frets if isinstance(f, int) and f > 0]
    props = ""
    if nz and max(nz) > 4 and min(nz) > 1:
        props = f" {{firstfret {min(nz)}}}"
    tokens = " ".join(f'"{f}"' if isinstance(f, str) else str(int(f)) for f in frets)
    return f'\\chord{props} "{name}" {tokens}'


def _format_note_atom(p: dict, tied: bool) -> str:
    base = f"-.{p['string']}" if tied else f"{p['fret']}.{p['string']}"
    if p.get("let_ring"):
        return f"{base}{{lr}}"
    return base


def _format_beat_token(
    positions: list[dict] | None,
    denom: int,
    dotted: bool,
    chord_label: str | None,
    tied: bool = False,
    dynamics: str | None = None,
    brush_type: str | None = None,
    brush_ticks: int = 0,
) -> str:
    if not positions:
        core = "r"
    elif len(positions) == 1:
        core = _format_note_atom(positions[0], tied=tied)
    else:
        inner = " ".join(_format_note_atom(p, tied=tied) for p in positions)
        core = f"({inner})"

    props = []
    if dotted:
        props.append("d")
    if chord_label:
        props.append(f'ch "{_escape_quote(chord_label)}"')
    if dynamics and positions:
        props.append(f"dy {dynamics}")
    if brush_ticks > 0 and positions and len(positions) >= 2 and not tied:
        b_cmd = "bu" if brush_type == "bu" else "bd"
        props.append(f"{b_cmd} {int(brush_ticks)}")

    prop_str = f" {{{' '.join(props)}}}" if props else ""
    return f":{denom} {core}{prop_str}"


def _render_single_track_bars(
    events: list[dict],
    chords: list[dict],
    num_bars: int,
    ticks_per_bar: int,
    section_markers: dict | None = None,
) -> list[str]:
    total_ticks = num_bars * ticks_per_bar
    markers_map = section_markers or {}

    chord_at_tick: dict[int, str] = {}
    last_chord_name = None
    for ch in sorted(chords, key=lambda c: c["start_tick"]):
        t_ch = int(ch["start_tick"])
        if 0 <= t_ch < total_ticks and ch["name"] != last_chord_name:
            chord_at_tick[t_ch] = ch["name"]
            last_chord_name = ch["name"]

    raw_segments: list[dict] = []
    cursor = 0
    for ev in sorted(events, key=lambda e: e["start_tick"]):
        st = int(ev["start_tick"])
        if st >= total_ticks:
            break
        if st > cursor:
            raw_segments.append(
                {
                    "start": cursor,
                    "dur": st - cursor,
                    "positions": None,
                    "dynamics": None,
                    "brush_type": None,
                    "brush_ticks": 0,
                }
            )
            cursor = st
        dur = min(int(ev["dur_ticks"]), total_ticks - st)
        if dur > 0:
            raw_segments.append(
                {
                    "start": st,
                    "dur": dur,
                    "positions": ev["positions"],
                    "dynamics": ev.get("dynamics"),
                    "brush_type": ev.get("brush_type"),
                    "brush_ticks": int(ev.get("brush_ticks", 0)),
                }
            )
            cursor = st + dur

    if cursor < total_ticks:
        raw_segments.append(
            {
                "start": cursor,
                "dur": total_ticks - cursor,
                "positions": None,
                "dynamics": None,
                "brush_type": None,
                "brush_ticks": 0,
            }
        )

    chord_change_ticks = sorted(chord_at_tick.keys())
    bar_tokens: list[list[str]] = [[] for _ in range(num_bars)]
    current_dyn: str | None = None

    for seg in raw_segments:
        seg_pos = seg["positions"]
        seg_dyn = seg["dynamics"]
        seg_btype = seg.get("brush_type")
        seg_brush = seg["brush_ticks"]
        cur_t = seg["start"]
        seg_end = seg["start"] + seg["dur"]
        is_continuation = False

        while cur_t < seg_end and cur_t < total_ticks:
            bar_idx = cur_t // ticks_per_bar
            bar_start = bar_idx * ticks_per_bar
            next_boundary = min(seg_end, bar_start + ticks_per_bar)

            # 4/4 拍标准切分记谱规则：从前半小节反拍跨过第 3 拍正拍（bar_mid）的切分音（如扫弦 ↓ ↓↑ ‿↑↓↑），
            # 自动在第 3 拍中线拆为连音（:8 ‿ :8），符尾分组一目了然，日常看谱打拍子绝不眼花
            if ticks_per_bar == 16 and (cur_t - bar_start) % 8 != 0:
                bar_mid = bar_start + 8
                if cur_t < bar_mid < next_boundary:
                    next_boundary = bar_mid

            for ct in chord_change_ticks:
                if cur_t < ct < next_boundary:
                    next_boundary = ct
                    break

            chunk = next_boundary - cur_t
            for part_ticks, denom, dotted in decompose_ticks(chunk):
                ch_label = chord_at_tick.pop(cur_t, None)
                emit_dyn = None
                if seg_pos is not None and seg_dyn and seg_dyn != current_dyn:
                    emit_dyn = seg_dyn
                    current_dyn = seg_dyn

                token = _format_beat_token(
                    positions=seg_pos,
                    denom=denom,
                    dotted=dotted,
                    chord_label=ch_label,
                    tied=(is_continuation and seg_pos is not None),
                    dynamics=emit_dyn,
                    brush_type=(seg_btype if not is_continuation else None),
                    brush_ticks=(seg_brush if not is_continuation else 0),
                )
                bar_tokens[bar_idx].append(token)
                cur_t += part_ticks
                if seg_pos is not None:
                    is_continuation = True

    out_lines: list[str] = []
    for b_idx, tokens in enumerate(bar_tokens):
        out_lines.append(f"// Bar {b_idx + 1}")
        # 第 1 小节顶部已有 alphaTab 自动绘制的 ♩=BPM 与 Capo 标记，跳过第 1 小节的 \section 框避免文字重叠
        sec_info = None if b_idx == 0 else (markers_map.get(str(b_idx)) or markers_map.get(b_idx))
        sec_prefix = ""
        if sec_info and len(sec_info) >= 2:
            m_tag = _escape_quote(str(sec_info[0]))
            m_txt = _escape_quote(str(sec_info[1]))
            sec_prefix = f'\\section "{m_tag}" "{m_txt}" '
        elif sec_info and len(sec_info) == 1:
            sec_prefix = f'\\section "{_escape_quote(str(sec_info[0]))}" '
        # A final pipe starts an extra, empty measure in alphaTab.
        divider = " |" if b_idx + 1 < num_bars else ""
        out_lines.append(sec_prefix + " ".join(tokens) + divider)
    return out_lines


def export_alphatex(arranged: dict, out_path: Path | None = None) -> str:
    """将编排结果导出为带顶部和弦指法图与段落标记的多轨 alphaTex 乐谱文本。"""
    meta = arranged["meta"]
    ticks_per_bar = int(meta["ticks_per_bar"])
    num_bars = max(1, int(meta["num_bars"]))
    ts_num, ts_den = meta["time_signature"]
    bpm = max(30, int(round(float(meta["bpm"]))))
    capo = int(meta["capo"])

    if meta["mode"] == "ORIGINAL":
        mode_cn = "原版吉他声部扒谱"
    else:
        mode_cn = "吉他弹唱谱 (前奏引子 + 主歌分解 + 副歌民谣扫弦)"

    capo_cn = (
        f"变调夹 Capo {capo} 品 · 按 {meta['shape_key']} 调指法"
        if capo > 0
        else f"免变调夹 · 按 {meta['shape_key']} 调指法"
    )
    subtitle = f"原调 {meta['original_key']} | {capo_cn} | {mode_cn}"

    lines = [
        f'\\title "{_escape_quote(str(meta["title"]))}"',
        f'\\subtitle "{_escape_quote(subtitle)}"',
        f"\\tempo {bpm}",
        ".",
    ]

    tracks = arranged.get("tracks") or [{"name": "Guitar", "events": arranged.get("events", [])}]
    chords = arranged.get("chords", [])
    chord_diagrams = arranged.get("chord_diagrams", [])

    for idx_tr, tr in enumerate(tracks):
        tr_title = tr["name"]
        if capo > 0:
            tr_title = f"{tr_title} [Capo {capo}]"
        lines.append(f'\\track "{_escape_quote(tr_title)}"')
        lines.append("\\instrument acousticguitarsteel")
        if capo > 0:
            lines.append(f"\\capo {capo}")
        lines.append(f"\\ts {ts_num} {ts_den}")
        for diag in chord_diagrams:
            lines.append(_format_chord_diagram_directive(diag))
        lines.extend(
            _render_single_track_bars(
                events=tr["events"],
                chords=chords,
                num_bars=num_bars,
                ticks_per_bar=ticks_per_bar,
                # alphaTab 中 \section 属于全局 MasterBar，仅在主弹唱轨(第0轨)写入以免被副轨覆盖
                section_markers=tr.get("section_markers") if idx_tr == 0 else None,
            )
        )

    atex_text = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(atex_text, encoding="utf-8")
    return atex_text
