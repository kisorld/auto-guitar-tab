"""FastAPI 网页端后台服务：支持弹唱谱/原版吉他模式切换、防误触高级选项、实时进度与小节和弦总览。"""
from __future__ import annotations

import shutil
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import run_pipeline
from utils_io import load_json

app = FastAPI(title="吉他自动扒谱工具", version="2.0.0")

JOBS_STATE: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        if job_id in JOBS_STATE:
            JOBS_STATE[job_id].update(kwargs)


def _worker(
    job_id: str,
    upload_file_path: Path,
    original_title: str,
    preview: bool,
    prefer_mode: str,
    skip_separation: bool,
) -> None:
    def on_progress(pct: int, msg: str) -> None:
        _update_job(job_id, status="running", progress=pct, message=msg)

    try:
        summary = run_pipeline(
            audio_path=upload_file_path,
            job_id=job_id,
            preview=preview,
            skip_separation=skip_separation,
            prefer_mode=prefer_mode,
            title=original_title,
            progress_cb=on_progress,
        )
        atex_path = Path(summary["files"]["alphatex"])
        atex_content = atex_path.read_text(encoding="utf-8")
        _update_job(
            job_id,
            status="done",
            progress=100,
            message="吉他谱生成完成！",
            summary=summary,
            alphatex=atex_content,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            message=f"处理出错: {exc}",
        )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = PROJECT_ROOT / "web" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    preview: bool = Form(False),
    prefer_mode: str = Form("lead"),
    skip_separation: bool = Form(False),
) -> dict:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
    job_dir = PROJECT_ROOT / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    raw_name = file.filename or "uploaded_audio.mp3"
    suffix = Path(raw_name).suffix or ".wav"
    safe_upload_path = job_dir / f"raw_upload{suffix}"
    with open(safe_upload_path, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    song_title = Path(raw_name).stem
    with JOBS_LOCK:
        JOBS_STATE[job_id] = {
            "job_id": job_id,
            "title": song_title,
            "status": "queued",
            "progress": 2,
            "message": "音频上传成功，准备启动音源分离与扒谱...",
            "summary": None,
            "alphatex": None,
        }

    t = threading.Thread(
        target=_worker,
        args=(job_id, safe_upload_path, song_title, preview, prefer_mode, skip_separation),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    with JOBS_LOCK:
        state = JOBS_STATE.get(job_id)
        if state:
            return dict(state)

    summary_file = PROJECT_ROOT / "jobs" / job_id / "summary.json"
    atex_file = PROJECT_ROOT / "jobs" / job_id / "output.atex"
    if summary_file.exists() and atex_file.exists():
        summary = load_json(summary_file)
        return {
            "job_id": job_id,
            "title": summary.get("title", job_id),
            "status": "done",
            "progress": 100,
            "message": "已从历史记录加载",
            "summary": summary,
            "alphatex": atex_file.read_text(encoding="utf-8"),
        }
    raise HTTPException(status_code=404, detail="找不到该任务")


_SF_DIR = PROJECT_ROOT / "web" / "soundfonts"
_SF_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/soundfonts", StaticFiles(directory=str(_SF_DIR)), name="soundfonts")

_VENDOR_DIR = PROJECT_ROOT / "web" / "vendor"
_VENDOR_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/vendor", StaticFiles(directory=str(_VENDOR_DIR)), name="vendor")


@app.get("/api/jobs/{job_id}/download/{kind}")
def download_artifact(job_id: str, kind: str) -> FileResponse:
    job_dir = PROJECT_ROOT / "jobs" / job_id
    mapping = {
        "atex": (job_dir / "output.atex", f"{job_id}.atex"),
        "chords": (job_dir / "chord_sheet.txt", f"{job_id}_chords.txt"),
        "score": (job_dir / "score.json", f"{job_id}_score.json"),
        "html": (job_dir / "tab_viewer.html", f"{job_id}_guitar_tab.html"),
        "audio": (job_dir / "input.wav", f"{job_id}_input.wav"),
    }
    if kind not in mapping or not mapping[kind][0].exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    path, dl_name = mapping[kind]
    return FileResponse(path, filename=dl_name)
