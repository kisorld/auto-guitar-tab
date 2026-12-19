"""Build a local, versioned source distribution with a standalone practice score."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exporters.viewer import SOUNDS, viewer_html
from scripts.make_soundfonts import FILES, soundfont
from web import __version__
from web.examples import example

PREFIX = f"auto-guitar-tab-{__version__}"
ARCHIVE = f"Auto-Guitar-Tab-{__version__}.zip"
DEMO = f"Auto-Guitar-Tab-{__version__}-demo.html"
# Only named application files, never a recursive copy of the user's installation.
FILES_BY_DIRECTORY = {
    "": (
        ".gitignore .gitattributes LICENSE README.md THIRD_PARTY_NOTICES.md config.yaml pyproject.toml "
        "requirements-amt.txt requirements-sep.txt requirements-onnx.txt requirements-dev.txt "
        "start.cmd setup.ps1 start_web.ps1 run.ps1 pipeline.py utils_io.py"
    ),
    "docs": "ARCHITECTURE.md ARTWORK.md RELEASE.md",
    ".github/workflows": "ci.yml",
    "docs/images": "home.png score.png mobile.png",
    "arrangers": "__init__.py base.py guitar.py phrases.py",
    "exporters": "__init__.py alphatex.py viewer.py",
    "stages": "__init__.py",
    "stages/amt": "__init__.py accompaniment.py build_score.py harmony.py preprocess.py select_track.py transcribe.py",
    "stages/sep": "__init__.py beats.py model.py separate.py",
    "web": "__init__.py config.py examples.py server.py storage.py uploads.py worker.py",
    "web/templates": (
        "base.html cards.html guide.html icons.html index.html library.html missing.html offline.html "
        "practice.html progress.html score.html"
    ),
    "web/static": "app.js landscape.webp mark.svg player.js style.css",
    "web/vendor": "acoustic_master.js",
    "web/vendor/alphatab": "alphaTab.min.js LICENSE LICENSE.header",
    "web/vendor/alphatab/font": "Bravura.woff2 Bravura.woff Bravura.otf Bravura-OFL.txt",
    "scripts": "bootstrap.py build_release.py evaluate_guitarset.py make_soundfonts.py serve.py",
    "tests": (
        "browser_smoke.py check_playback.cjs generate_test_songs.py test_accompaniment.py test_audio_e2e.py test_core.py "
        "test_pipeline.py test_release.py test_singable_arrangement.py test_web.py"
    ),
}
SOURCES = sorted(
    str(PurePosixPath(folder, name)) for folder, names in FILES_BY_DIRECTORY.items() for name in names.split()
)
GENERATED = {f"web/soundfonts/{filename}" for filename in FILES.values()}


def source_bytes(name: str) -> bytes:
    source = ROOT / name
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"缺少发行文件或存在符号链接 {source}")
    data = source.read_bytes()
    if source.suffix not in (".otf", ".woff", ".woff2", ".webp", ".png"):
        data = data.replace(b"\r\n", b"\n")
        if source.suffix in (".cmd", ".ps1"):
            data = data.replace(b"\n", b"\r\n")
    return data


def archive_file(archive: ZipFile, name: str, content: bytes):
    info = ZipInfo(f"{PREFIX}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)


def verify_archive(path: Path):
    with ZipFile(path) as archive:
        expected = {f"{PREFIX}/{name}" for name in set(SOURCES) | GENERATED}
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("发行包内容与文件清单不符")
        if bad := archive.testzip():
            raise ValueError(f"压缩文件损坏 {bad}")
        for name in GENERATED:
            data = archive.read(f"{PREFIX}/{name}")
            if data[:4] != b"RIFF" or data[8:12] != b"sfbk" or len(data) < 1_000_000:
                raise ValueError(f"音源无效 {name}")


def build(output: Path):
    if FILES != SOUNDS:
        raise ValueError("播放器音源名称与构建脚本不一致")
    for name in SOURCES:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        fonts = {kind: soundfont(kind) for kind in FILES}
        with ZipFile(staging / ARCHIVE, "w") as archive:
            for name in SOURCES:
                archive_file(archive, name, source_bytes(name))
            for kind, filename in FILES.items():
                archive_file(archive, f"web/soundfonts/{filename}", fonts[kind])
        verify_archive(staging / ARCHIVE)
        score = example("morning")
        html = viewer_html(score["alphatex"], score["summary"], soundfonts=fonts)
        (staging / DEMO).write_bytes(html.encode())
        lines = []
        for name in (ARCHIVE, DEMO):
            digest = hashlib.sha256((staging / name).read_bytes()).hexdigest()
            lines.append(f"{digest}  {name}\n")
        (staging / "SHA256SUMS.txt").write_bytes("".join(lines).encode("ascii"))
        for name in (ARCHIVE, DEMO, "SHA256SUMS.txt"):
            (staging / name).replace(output / name)
            print(output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    build(parser.parse_args().output)
