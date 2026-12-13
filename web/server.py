"""Local FastAPI application. Uploads and scores are never exposed as static files."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import quote, urlencode

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from pydantic import BaseModel, StrictBool
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware

from exporters.viewer import TEMPLATES, public_summary, viewer_html
from utils_io import load_config, load_json

from . import __version__
from .config import JOB_ID, WEB, Settings
from .examples import EXAMPLES, example, example_audio
from .storage import JobConflict, JobNotFound, Library, QueueFull, public_job
from .uploads import save_upload
from .worker import Worker

FILTER = Literal["all", "active", "done", "error", "cancelled", "favorite"]
DOWNLOADS = {
    "atex": ("output.atex", ".atex", "text/plain"),
    "chords": ("chord_sheet.txt", "_和弦.txt", "text/plain"),
    "score": ("score.json", "_乐谱.json", "application/json"),
    "audio": ("input.wav", "_音频.wav", "audio/wav"),
    "html": (None, "_离线吉他谱.html", "text/html"),
}


class Favorite(BaseModel):
    favorite: StrictBool


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


class BodyLimit:
    """Bound multipart data before disk spooling, including requests without a length."""

    def __init__(self, app, max_bytes):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PATCH", "PUT"):
            return await self.app(scope, receive, send)
        limit = self.max_bytes + 65536 if scope["path"] == "/api/jobs" else 4096
        length = Headers(scope=scope).get("content-length")
        if length and (not length.isdecimal() or len(length) > 16 or int(length) > limit):
            return await JSONResponse({"detail": "上传内容超过大小限制。"}, status_code=413)(
                scope, receive, send
            )
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "上传内容超过大小限制。")
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: Settings | None = None, *, runner=None) -> FastAPI:
    settings = settings or Settings.from_env()
    library = Library(settings)
    preview_s = min(float(load_config()["preview"]["default_seconds"]), settings.max_duration_s)
    cookie = settings.cookie_name
    legacy_cookie = f"agt_{settings.environment}"

    @asynccontextmanager
    async def lifespan(app):
        settings.root.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(settings.root / "service.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout as exc:
            raise RuntimeError("该曲谱库已由另一服务使用，请关闭重复实例或设置 AGT_DATA_DIR。") from exc
        try:
            library.initialize()
            library.recover()
            worker = app.state.worker = Worker(library, runner)
            worker.start()
            try:
                yield
            finally:
                await run_in_threadpool(worker.stop)
        finally:
            lock.release()

    app = FastAPI(
        title="Auto Guitar Tab",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.library = library
    app.add_middleware(BodyLimit, max_bytes=settings.max_upload_bytes)

    @app.middleware("http")
    async def local_workspace(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            expected = f"{request.url.scheme}://{request.headers.get('host')}"
            site = request.headers.get("sec-fetch-site")
            if (origin and origin != expected) or (site and site not in {"same-origin", "none"}):
                return JSONResponse({"detail": "请在本地应用内操作。"}, status_code=403)

        path = request.url.path
        static = path.startswith(("/static/", "/vendor/", "/soundfonts/"))
        # A pre-upgrade credential is accepted only if this specific database
        # already knows it. New databases always receive independent cookies.
        migrating = cookie not in request.cookies and legacy_cookie in request.cookies
        token = request.cookies.get(legacy_cookie if migrating else cookie, "")
        owner = None
        if not static and path != "/api/health" and re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            owner = await run_in_threadpool(library.resolve, _digest(token), existing_only=migrating)
        fresh = owner is None
        if fresh:
            token = secrets.token_urlsafe(32)
        request.state.credential = _digest(token)
        request.state.owner = owner or request.state.credential
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Cache-Control"] = "public, max-age=86400" if static else "private, no-store"
        # Top-level links from other apps should reopen the existing library.
        # Reject cross-origin writes above and never create a profile on a subresource load.
        direct = (
            request.headers.get("sec-fetch-site") != "cross-site"
            or request.headers.get("sec-fetch-mode") == "navigate"
        )
        restored = getattr(request.state, "new_token", None)
        if (
            not static
            and path != "/api/health"
            and direct
            and (fresh or migrating or restored or path in ("/", "/library"))
        ):
            response.set_cookie(
                cookie,
                restored or token,
                max_age=31536000,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="lax",
            )
        if (
            response.headers.get("content-type", "").startswith("text/html")
            and "content-disposition" not in response.headers
        ):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; "
                "script-src 'self' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                "media-src 'self' blob:; img-src 'self' data:; object-src 'none'"
            )
        return response

    allowed_hosts = ["127.0.0.1", "localhost"]
    if settings.environment == "test":
        allowed_hosts.append("testserver")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    def page(name, active="", status=200, **data):
        html = TEMPLATES.get_template(name + ".html").render(
            active=active,
            version=__version__,
            config=settings,
            examples=EXAMPLES,
            preview_s=f"{preview_s:g}",
            offline=False,
            **data,
        )
        return HTMLResponse(html, status_code=status)

    @app.exception_handler(JobNotFound)
    async def missing(request, _exc):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "未找到该任务。"}, status_code=404)
        return page("missing", status=404)

    @app.exception_handler(RequestValidationError)
    async def validate_request(request, exc):
        if request.url.path == "/library":
            return RedirectResponse("/library", status_code=303)
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(JobConflict)
    async def conflict(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(QueueFull)
    async def full(_request, _exc):
        return JSONResponse(
            {"detail": "处理队列已满，请稍后重试。"}, status_code=429, headers={"Retry-After": "15"}
        )

    @app.exception_handler(404)
    async def not_found(request, exc):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": exc.detail}, status_code=404)
        return page("missing", status=404)

    @app.get("/api/health")
    def health():
        with library.connect() as db:
            db.execute("SELECT 1 FROM jobs LIMIT 1")
        active = app.state.worker.thread.is_alive()
        return JSONResponse(
            {"status": "ok" if active else "unavailable", "version": __version__},
            status_code=200 if active else 503,
        )

    @app.get("/")
    def index(request: Request, job: str | None = None):
        if job is not None:
            if not JOB_ID.fullmatch(job):
                raise JobNotFound
            return RedirectResponse(f"/jobs/{job}", status_code=303)
        recent = library.list(request.state.owner, limit=3)
        return page("index", "home", recent=recent["items"])

    @app.get("/guide")
    def guide():
        return page("guide", "guide")

    def library_query(request: Request):
        # Copy only known filters, never a client-provided redirect URL.
        query = urlencode(
            [
                (key, request.query_params[key][:100])
                for key in ("state", "q", "p")
                if request.query_params.get(key)
            ]
        )
        return "?" + query if query else ""

    @app.get("/library")
    def collection(request: Request, q: str = "", state: FILTER = "all", p: int = Query(1, ge=1, le=100000)):
        size = 12
        results = library.list(
            request.state.owner, state=state, search=q[:100], limit=size, offset=(p - 1) * size
        )
        pages = (results["total"] + size - 1) // size
        # A bookmark or the last item removed from a filter may point past the end.
        if p > max(1, pages):
            query = urlencode({"state": state, "q": q[:100], "p": max(1, pages)})
            return RedirectResponse("/library?" + query, status_code=303)
        return page(
            "library",
            "library",
            q=q[:100],
            state=state,
            current=p,
            query=library_query(request),
            pages=pages,
            **results,
        )

    def result(job):
        directory = settings.job_dir(job["owner"], job["job_id"])
        try:
            return {
                "summary": public_summary(load_json(directory / "summary.json")),
                "alphatex": (directory / "output.atex").read_text(encoding="utf-8"),
            }
        except (OSError, ValueError):
            raise JobNotFound from None

    @app.get("/jobs/{job_id}")
    def job_page(request: Request, job_id: str):
        job = library.get(request.state.owner, job_id)
        back = "/library" + library_query(request)
        if job["status"] == "done":
            return page(
                "score",
                "library",
                job=public_job(job),
                demo=False,
                back=back,
                downloads=f"/api/jobs/{job_id}/download",
                **result(job),
            )
        return page("progress", "library", job=public_job(job), back=back)

    @app.get("/examples/{slug}")
    def example_page(slug: str):
        if slug not in EXAMPLES:
            raise JobNotFound
        score = example(slug)
        return page(
            "score",
            "home",
            demo=True,
            job=None,
            downloads=f"/api/examples/{slug}/download",
            summary=public_summary(score["summary"]),
            alphatex=score["alphatex"],
        )

    @app.get("/api/example-audio")
    def sample_audio():
        return Response(example_audio(), media_type="audio/wav")

    @app.post("/api/library/recovery")
    def recovery_file(request: Request):
        key = "AGT1-" + secrets.token_urlsafe(32)
        library.create_recovery_key(request.state.owner, request.state.credential, _digest(key))
        return Response(
            key + "\n",
            media_type="text/plain",
            headers={
                "Content-Disposition": 'attachment; filename="Auto-Guitar-Tab-recovery.txt"',
            },
        )

    @app.post("/api/library/restore", status_code=204)
    async def restore(request: Request):
        key = (await request.body()).strip()
        if not re.fullmatch(rb"AGT1-[A-Za-z0-9_-]{43}", key):
            raise HTTPException(422, "请选择弦谱生成的恢复文件。")
        token = secrets.token_urlsafe(32)
        await run_in_threadpool(
            library.restore_access, request.state.owner, _digest(key.decode("ascii")), _digest(token)
        )
        request.state.new_token = token
        return Response(status_code=204)

    @app.post("/api/jobs", status_code=202)
    async def create_job(request: Request):
        async with request.form(max_files=1, max_fields=5, max_part_size=1024) as form:
            job_id = await run_in_threadpool(save_upload, library, request.state.owner, form)
        app.state.worker.wake.set()
        return {"job_id": job_id}

    @app.get("/api/jobs")
    def list_jobs(
        request: Request,
        q: str = Query("", max_length=100),
        state: FILTER = "all",
        limit: int = Query(12, ge=1, le=50),
        offset: int = Query(0, ge=0, le=1000000),
    ):
        return library.list(request.state.owner, search=q, state=state, limit=limit, offset=offset)

    @app.get("/api/jobs/{job_id}")
    def job_status(request: Request, job_id: str, compact: bool = False):
        job = library.get(request.state.owner, job_id)
        data = public_job(job)
        if not compact:
            data.update(result(job) if job["status"] == "done" else {"summary": None, "alphatex": None})
        return data

    @app.patch("/api/jobs/{job_id}")
    def mark_favorite(request: Request, job_id: str, body: Favorite):
        library.favorite(request.state.owner, job_id, body.favorite)
        return {"favorite": body.favorite}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(request: Request, job_id: str):
        library.cancel(request.state.owner, job_id)
        return public_job(library.get(request.state.owner, job_id))

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry(request: Request, job_id: str):
        library.retry(request.state.owner, job_id)
        app.state.worker.wake.set()
        return {"job_id": job_id}

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete(request: Request, job_id: str):
        try:
            library.delete(request.state.owner, job_id)
        except OSError:
            raise HTTPException(409, "文件正在使用中，请稍后再试。") from None
        return Response(status_code=204)

    def attachment(data: dict, title: str, kind: str):
        _, extension, media_type = DOWNLOADS[kind]
        if kind == "html":
            body = viewer_html(data["alphatex"], data["summary"])
        elif kind == "score":
            body = json.dumps(data["score"], ensure_ascii=False, indent=2)
        else:
            body = data["alphatex" if kind == "atex" else "chords"]
        filename = quote(title + extension, safe="")
        return Response(
            body,
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"},
        )

    @app.get("/api/examples/{slug}/download/{kind}")
    def download_example(slug: str, kind: str):
        if slug not in EXAMPLES or kind not in ("html", "atex", "score", "chords"):
            raise JobNotFound
        return attachment(example(slug), EXAMPLES[slug]["title"], kind)

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def download(request: Request, job_id: str, kind: str):
        job = library.get(request.state.owner, job_id)
        if job["status"] != "done" or kind not in DOWNLOADS:
            raise JobNotFound
        if kind == "html":
            return attachment(result(job), job["title"], kind)
        name, extension, media_type = DOWNLOADS[kind]
        path = settings.job_dir(request.state.owner, job_id) / name
        if not path.is_file() or path.is_symlink():
            raise JobNotFound
        return FileResponse(path, media_type=media_type, filename=job["title"] + extension)

    for folder in ("static", "soundfonts", "vendor"):
        app.mount(f"/{folder}", StaticFiles(directory=WEB / folder), name=folder)
    return app


app = create_app()
