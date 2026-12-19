r"""S8 alphaTex 谱面导出器（高还原度升级版）：
- 支持动态变拍号小节（如曲中 \ts 2 4 呼吸扩展小节无缝切回 \ts 4 4）
- 支持复音低音弦跨拍连音保持（tied_hold -> -.string，实现双声部低音持续共鸣且换和弦零串音）
- 支持右手拍弦切音（x.string）、闷音（{pm}）、同弦击勾弦（{h}）、滑音（{sl}）、自然延音（{lr}）与强弱动态（{dy}）
- 支持真实 960 TPQN 物理尺度的上下扫弦（{bd N} / {bu N}）与温暖慢速琶音（{ad N}）
"""
from __future__ import annotations

from bisect import bisect_right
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


def _format_note_atom(p: dict, tied: bool, prev_active_strings: set[int]) -> str:
    s_num = int(p["string"])
    is_tie = (tied or bool(p.get("tied_hold"))) and (s_num in prev_active_strings)
    if is_tie:
        base = f"-.{s_num}"
    elif p.get("dead"):
        base = f"x.{s_num}"
    else:
        base = f"{int(p['fret'])}.{s_num}"

    fx: list[str] = []
    if p.get("let_ring") and not p.get("dead"):
        fx.append("lr")
    if not is_tie and not p.get("dead"):
        if p.get("hammer_pull"):
            fx.append("h")
        elif p.get("slide"):
            fx.append("sl")
        if p.get("palm_mute"):
            fx.append("pm")
    if fx:
        return f"{base}{{{' '.join(fx)}}}"
    return base


def _format_beat_token(
    positions: list[dict] | None,
    denom: int,
    dotted: bool,
    chord_label: str | None,
    prev_active_strings: set[int],
    tied: bool = False,
    dynamics: str | None = None,
    brush_type: str | None = None,
    brush_ticks: int = 0,
    triplet: bool = False,
) -> tuple[str, set[int]]:
    if not positions:
        core = "r"
        next_active: set[int] = set()
    elif len(positions) == 1:
        core = _format_note_atom(positions[0], tied=tied, prev_active_strings=prev_active_strings)
        next_active = set() if positions[0].get("dead") else {int(positions[0]["string"])}
    else:
        inner = " ".join(
            _format_note_atom(p, tied=tied, prev_active_strings=prev_active_strings) for p in positions
        )
        core = f"({inner})"
        next_active = {int(p["string"]) for p in positions if not p.get("dead")}

    props = []
    if dotted:
        props.append("d")
    if triplet:
        props.append("tu 3")
    if chord_label:
        props.append(f'ch "{_escape_quote(chord_label)}"')
    if dynamics and positions:
        props.append(f"dy {dynamics}")

    attacked_cnt = (
        sum(
            1
            for p in positions
            if not p.get("dead") and not ((tied or p.get("tied_hold")) and int(p["string"]) in prev_active_strings)
        )
        if positions
        else 0
    )
    if brush_ticks > 0 and attacked_cnt >= 2 and not tied:
        b_cmd = brush_type if brush_type in ("bu", "bd", "au", "ad") else "bd"
        props.append(f"{b_cmd} {int(brush_ticks)}")

    prop_str = f" {{{' '.join(props)}}}" if props else ""
    return f":{denom} {core}{prop_str}", next_active


def _locate_bar_index(bar_specs: list[dict], tick: int) -> int:
    for sp in bar_specs:
        if sp["start_tick"] <= tick < sp["end_tick"]:
            return sp["bar_idx"]
    return len(bar_specs) - 1


def _render_single_track_bars(
    events: list[dict],
    chords: list[dict],
    bar_specs: list[dict],
    initial_ts: tuple[int, int],
    section_markers: dict | None = None,
    ticks_per_beat: int = 4,
    write_tempo: bool = True,
) -> list[str]:
    num_bars = len(bar_specs)
    total_ticks = bar_specs[-1]["end_tick"]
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
        if st < cursor:
            # 保护严格单调不重叠，防止产生超出小节容量的额外拍长
            ev_end = st + int(ev["dur_ticks"])
            if ev_end <= cursor:
                continue
            st = cursor
            dur = min(ev_end - cursor, total_ticks - st)
        else:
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

    scale = ticks_per_beat // 4
    # A subdivision at 4 or 8 out of 12 ticks makes this beat a triplet.
    # Split all its notes AND rests at beat boundaries, leaving other beats
    # (including the two practice alternatives) in ordinary notation.
    triplets = {
        seg["start"] // ticks_per_beat * ticks_per_beat
        for seg in raw_segments if seg["start"] % scale
    }
    boundaries = sorted(set(chord_at_tick) | triplets | {t + ticks_per_beat for t in triplets})
    bar_tokens: list[list[str]] = [[] for _ in range(num_bars)]
    current_dyn: str | None = None
    prev_active_strings: set[int] = set()

    for seg in raw_segments:
        seg_pos = seg["positions"]
        seg_dyn = seg["dynamics"]
        seg_btype = seg.get("brush_type")
        seg_brush = seg["brush_ticks"]
        cur_t = seg["start"]
        seg_end = seg["start"] + seg["dur"]
        is_continuation = False

        while cur_t < seg_end and cur_t < total_ticks:
            bar_idx = _locate_bar_index(bar_specs, cur_t)
            sp = bar_specs[bar_idx]
            bar_start = sp["start_tick"]
            bar_end = sp["end_tick"]
            bar_dur = sp["dur_ticks"]
            next_boundary = min(seg_end, bar_end)

            # 4/4 拍标准切分记谱规则：跨过第 3 拍中线的反拍切分音拆为连音
            if bar_dur == 4 * ticks_per_beat and (cur_t - bar_start) % (2 * ticks_per_beat) != 0:
                bar_mid = bar_start + 2 * ticks_per_beat
                if cur_t < bar_mid < next_boundary:
                    next_boundary = bar_mid

            i = bisect_right(boundaries, cur_t)
            if i < len(boundaries):
                next_boundary = min(next_boundary, boundaries[i])

            chunk = next_boundary - cur_t
            triplet = cur_t // ticks_per_beat * ticks_per_beat in triplets
            if triplet:
                if chunk not in (4, 8):
                    raise ValueError("三连音时值不完整")
                parts = [(chunk, 8 if chunk == 4 else 4, False)]
            else:
                if chunk % scale:
                    raise ValueError("音符未对齐节拍网格")
                parts = [(n * scale, d, dot) for n, d, dot in decompose_ticks(chunk // scale)]
            for part_ticks, denom, dotted in parts:
                ch_label = chord_at_tick.pop(cur_t, None)
                emit_dyn = None
                if seg_pos is not None and seg_dyn and seg_dyn != current_dyn:
                    emit_dyn = seg_dyn
                    current_dyn = seg_dyn

                token, prev_active_strings = _format_beat_token(
                    positions=seg_pos,
                    denom=denom,
                    dotted=dotted,
                    chord_label=ch_label,
                    prev_active_strings=prev_active_strings,
                    tied=(is_continuation and seg_pos is not None),
                    dynamics=emit_dyn,
                    brush_type=(seg_btype if not is_continuation else None),
                    brush_ticks=(seg_brush if not is_continuation else 0),
                    triplet=triplet,
                )
                bar_tokens[bar_idx].append(token)
                cur_t += part_ticks
                if seg_pos is not None:
                    is_continuation = True

    out_lines: list[str] = []
    cur_ts = (int(initial_ts[0]), int(initial_ts[1]))
    for b_idx, tokens in enumerate(bar_tokens):
        out_lines.append(f"// Bar {b_idx + 1}")
        sp_ts = bar_specs[b_idx].get("ts", [cur_ts[0], cur_ts[1]])
        bar_ts = (int(sp_ts[0]), int(sp_ts[1]))
        prefixes: list[str] = []
        if bar_ts != cur_ts:
            prefixes.append(f"\\ts {bar_ts[0]} {bar_ts[1]}")
            cur_ts = bar_ts
        if write_tempo and b_idx and "tempo" in bar_specs[b_idx]:
            prefixes.append(f"\\tempo {bar_specs[b_idx]['tempo']:g}")

        sec_info = None if b_idx == 0 else (markers_map.get(str(b_idx)) or markers_map.get(b_idx))
        if sec_info and len(sec_info) >= 2:
            m_tag = _escape_quote(str(sec_info[0]))
            m_txt = _escape_quote(str(sec_info[1]))
            prefixes.append(f'\\section "{m_tag}" "{m_txt}"')
        elif sec_info and len(sec_info) == 1:
            prefixes.append(f'\\section "{_escape_quote(str(sec_info[0]))}"')

        prefix_str = (" ".join(prefixes) + " ") if prefixes else ""
        divider = " |" if b_idx + 1 < num_bars else ""
        out_lines.append(prefix_str + " ".join(tokens) + divider)
    return out_lines


def export_alphatex(arranged: dict, out_path: Path | None = None) -> str:
    """将编排结果导出为带顶部和弦指法图、动态拍号与段落标记的多轨 alphaTex 乐谱文本。"""
    meta = arranged["meta"]
    ticks_per_bar = int(meta["ticks_per_bar"])
    num_bars = max(1, int(meta["num_bars"]))
    ts_num, ts_den = int(meta["time_signature"][0]), int(meta["time_signature"][1])
    capo = int(meta["capo"])

    raw_specs = meta.get("bar_specs")
    if raw_specs and len(raw_specs) == num_bars:
        bar_specs = raw_specs
    else:
        bar_specs = [
            {
                "bar_idx": i,
                "start_tick": i * ticks_per_bar,
                "end_tick": (i + 1) * ticks_per_bar,
                "dur_ticks": ticks_per_bar,
                "ts": [ts_num, ts_den],
            }
            for i in range(num_bars)
        ]

    if meta["mode"] == "ORIGINAL":
        mode_cn = "原版吉他声部扒谱"
    elif meta.get("practice_guide", {}).get("source_bars"):
        mode_cn = "吉他弹唱谱 (跟随原曲伴奏)"
    elif meta.get("practice_guide", {}).get("phrases"):
        mode_cn = "吉他弹唱谱 (按乐句编配)"
    else:
        mode_cn = "吉他弹唱谱 (前奏引子 + 主歌分解 + 副歌民谣扫弦)"

    capo_cn = (
        f"变调夹 Capo {capo} 品 · 按 {meta['shape_key']} 调指法"
        if capo > 0
        else f"免变调夹 · 按 {meta['shape_key']} 调指法"
    )
    subtitle = f"原调 {meta['original_key']} | {capo_cn} | {mode_cn}"

    bpm = max(30.0, float(bar_specs[0].get("tempo", meta["bpm"])))
    lines = [
        f'\\title "{_escape_quote(str(meta["title"]))}"',
        f'\\subtitle "{_escape_quote(subtitle)}"',
        f"\\tempo {bpm:g}",
        ".",
    ]

    tracks = arranged.get("tracks") or [{"name": "Guitar", "events": arranged.get("events", [])}]
    chords = arranged.get("chords", [])
    chord_diagrams = arranged.get("chord_diagrams", [])
    first_bar_ts = tuple(bar_specs[0].get("ts", [ts_num, ts_den]))

    for idx_tr, tr in enumerate(tracks):
        tr_title = tr["name"]
        if capo > 0:
            tr_title = f"{tr_title} [Capo {capo}]"
        lines.append(f'\\track "{_escape_quote(tr_title)}"')
        lines.append("\\instrument acousticguitarsteel")
        if capo > 0:
            lines.append(f"\\capo {capo}")
        lines.append(f"\\ts {int(first_bar_ts[0])} {int(first_bar_ts[1])}")
        for diag in chord_diagrams:
            lines.append(_format_chord_diagram_directive(diag))
        lines.extend(
            _render_single_track_bars(
                events=tr["events"],
                chords=chords,
                bar_specs=bar_specs,
                initial_ts=(int(first_bar_ts[0]), int(first_bar_ts[1])),
                section_markers=tr.get("section_markers") if idx_tr == 0 else None,
                ticks_per_beat=int(meta.get("ticks_per_beat", 4)),
                write_tempo=idx_tr == 0,
            )
        )

    atex_text = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(atex_text, encoding="utf-8")
    return atex_text
