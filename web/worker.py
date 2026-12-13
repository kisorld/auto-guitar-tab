"""A single bounded CPU worker. No in-memory registry of uploads or results."""

from __future__ import annotations

import logging
import threading
from typing import Callable

from .storage import Library

log = logging.getLogger(__name__)


class Worker:
    def __init__(self, library: Library, runner: Callable | None = None):
        self.library = library
        self.runner = runner
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="transcription", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.wake.set()
        self.thread.join()

    def _run(self):
        while not self.stopping.is_set():
            self.wake.clear()
            try:
                job = self.library.claim()
                if job:
                    self.process(job)
                    continue
            except Exception:
                log.exception("无法处理任务队列")
            self.wake.wait(timeout=10)

    def process(self, job):
        owner, job_id = job["owner"], job["job_id"]
        settings = self.library.settings
        directory = settings.job_dir(owner, job_id)
        upload = directory / ("upload" + job["suffix"])

        def cancelled():
            return self.stopping.is_set() or self.library.get(owner, job_id)["status"] == "cancelling"

        def report(pct, message):
            if pct < 100:
                self.library.progress(owner, job_id, pct, message)

        try:
            # Keep serving the library and exported scores without loading the ML stack at startup.
            from pipeline import PipelineCancelled, run_pipeline
            from utils_io import AudioInputError
        except ImportError:
            log.exception("转录依赖不可用")
            self.library.finish(owner, job_id, "error", "转录环境不完整，请运行安装脚本后重试。")
            return

        try:
            summary = (self.runner or run_pipeline)(
                audio_path=upload,
                job_id=job_id,
                title=job["title"],
                preview=bool(job["preview"]),
                prefer_mode=job["prefer_mode"],
                skip_separation=bool(job["skip_separation"]),
                jobs_root=directory.parent,
                cache_root=settings.workspace(owner) / "cache",
                duration_limit=settings.max_duration_s,
                create_viewer=False,
                progress_cb=report,
                cancel_cb=cancelled,
                cache_cb=lambda key: self.library.register_cache(owner, job_id, key),
            )
        except PipelineCancelled:
            # A shutdown preserves the upload and queue slot. An explicit cancellation
            # wins over shutdown in Library.finish.
            self.library.finish(owner, job_id, "queued", "服务重启后将继续处理。")
        except AudioInputError as exc:
            self.library.finish(owner, job_id, "error", str(exc))
        except Exception:
            log.exception("任务 %s 处理失败", job_id)
            self.library.finish(owner, job_id, "error", "生成失败，请检查音频和模型安装后重试。")
        else:
            status = self.library.finish(owner, job_id, "done", "吉他谱已生成", summary)
            if status == "done":
                # input.wav is the requested, exportable audio. A retry only needs
                # the original file for cancelled or failed jobs.
                for path in (upload, directory / "harmony_mix.wav", directory / "inst_melody_mix.wav"):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        log.warning("无法移除任务 %s 的临时文件 %s", job_id, path.name)
