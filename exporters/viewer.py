"""Project-independent single-file viewer built from the same UI as the web app."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

WEB = Path(__file__).resolve().parents[1] / "web"
TEMPLATES = Environment(
    loader=FileSystemLoader(WEB / "templates"),
    autoescape=select_autoescape(["html"]),
    undefined=StrictUndefined,
)
# Keep titles and tips readable. Jinja's tojson escapes HTML delimiters.
TEMPLATES.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "allow_nan": False}
SUMMARY_FIELDS = (
    "title",
    "cache_hit",
    "preview",
    "duration_s",
    "bpm",
    "time_signature",
    "original_key",
    "shape_key",
    "capo",
    "mode",
    "tab_source",
    "note_count",
    "chord_count",
    "num_bars",
    "bar_chords",
    "chord_diagrams",
    "practice_guide",
    "elapsed_sec",
)
SOUNDS = {
    "steel": "studio_acoustic_steel_hd.sf2",
    "nylon": "studio_classical_nylon_hd.sf2",
}


def public_summary(summary: dict) -> dict:
    return {key: summary[key] for key in SUMMARY_FIELDS if key in summary}


def _encode(path: Path) -> str:
    return b64encode(path.read_bytes()).decode("ascii")


def viewer_html(atex: str, summary: dict, *, soundfonts: dict[str, bytes] | None = None) -> str:
    vendor = WEB / "vendor"
    static = WEB / "static"
    return TEMPLATES.get_template("offline.html").render(
        offline=True,
        summary=public_summary(summary),
        alphatex=atex,
        css=(static / "style.css").read_text(encoding="utf-8"),
        player=(static / "player.js").read_text(encoding="utf-8"),
        engine=(vendor / "alphatab" / "alphaTab.min.js").read_text(encoding="utf-8"),
        master=(vendor / "acoustic_master.js").read_text(encoding="utf-8"),
        music_font=_encode(vendor / "alphatab" / "font" / "Bravura.woff2"),
        notices="\n\n".join(
            (vendor / "alphatab" / name).read_text(encoding="utf-8")
            for name in ("LICENSE.header", "LICENSE", "font/Bravura-OFL.txt")
        ),
        sounds={
            key: b64encode(soundfonts[key]).decode("ascii")
            if soundfonts is not None
            else _encode(WEB / "soundfonts" / name)
            for key, name in SOUNDS.items()
        },
    )


def write_viewer(atex: str, summary: dict, path: Path) -> None:
    path.write_text(viewer_html(atex, summary), encoding="utf-8")
