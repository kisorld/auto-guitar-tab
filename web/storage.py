"""Persistent single-machine queue. All client operations are scoped to an owner."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from .config import Settings

ACTIVE = ("queued", "running", "cancelling")
TERMINAL = ("done", "error", "cancelled")
# Only small, non-sensitive fields belong in the library index.
CARD_FIELDS = ("bpm", "original_key", "shape_key", "capo", "mode", "num_bars", "duration_s")
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY CHECK(length(job_id) = 32),
    owner TEXT NOT NULL CHECK(length(owner) = 64),
    title TEXT NOT NULL,
    suffix TEXT NOT NULL,
    preview INTEGER NOT NULL,
    prefer_mode TEXT NOT NULL CHECK(prefer_mode IN ('auto', 'lead', 'guitar')),
    skip_separation INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'cancelling', 'done', 'error', 'cancelled')),
    progress INTEGER NOT NULL CHECK(progress BETWEEN 0 AND 100),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    queued_at TEXT NOT NULL,
    favorite INTEGER NOT NULL DEFAULT 0,
    cache_key TEXT,
    card TEXT
);
CREATE INDEX IF NOT EXISTS jobs_by_owner ON jobs(owner, created_at DESC);
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status, queued_at);
CREATE INDEX IF NOT EXISTS jobs_by_cache ON jobs(owner, cache_key);
CREATE TABLE IF NOT EXISTS library_access (
    owner TEXT PRIMARY KEY CHECK(length(owner) = 64),
    credential TEXT UNIQUE NOT NULL CHECK(length(credential) = 64),
    recovery_key TEXT UNIQUE CHECK(length(recovery_key) = 64)
);
PRAGMA user_version = 2;
"""


class JobNotFound(Exception):
    pass


class JobConflict(Exception):
    pass


class QueueFull(Exception):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def public_job(row: sqlite3.Row | dict) -> dict:
    fields = ("job_id", "title", "prefer_mode", "status", "progress", "message", "created_at", "updated_at")
    job = {field: row[field] for field in fields}
    for field in ("preview", "skip_separation", "favorite"):
        job[field] = bool(row[field])
    if row["card"]:
        job["meta"] = json.loads(row["card"])
    return job


class Library:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.path = settings.root / "library.sqlite3"

    @contextmanager
    def connect(self, *, write: bool = False):
        # A connection belongs to exactly one API call or one worker operation.
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def initialize(self):
        self.settings.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > 2:
                raise RuntimeError("曲谱库来自更高版本，请先升级程序")
            # v1 had only the jobs table. All original credentials remain valid.
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def resolve(self, credential: str, *, existing_only: bool = False) -> str | None:
        # Initially the cookie digest is also the owner ID. After recovery the
        # workspace stays in place, but exactly one new credential grants access.
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM library_access WHERE credential=? OR owner=?", (credential, credential)
            ).fetchone()
            if not row:
                if (
                    existing_only
                    and not db.execute("SELECT 1 FROM jobs WHERE owner=? LIMIT 1", (credential,)).fetchone()
                ):
                    return None
                return credential
            return row["owner"] if row["credential"] == credential else None

    def create_recovery_key(self, owner: str, credential: str, key_hash: str):
        with self.connect(write=True) as db:
            if not db.execute("SELECT 1 FROM jobs WHERE owner=? LIMIT 1", (owner,)).fetchone():
                raise JobConflict("当前曲谱库为空。")
            saved = db.execute(
                """INSERT INTO library_access(owner,credential,recovery_key) VALUES(?,?,?)
                   ON CONFLICT(owner) DO UPDATE SET recovery_key=excluded.recovery_key
                   WHERE library_access.credential=excluded.credential""",
                (owner, credential, key_hash),
            )
            if saved.rowcount != 1:
                raise JobConflict("曲谱库已转移，请刷新页面。")

    def restore_access(self, current_owner: str, key_hash: str, new_credential: str):
        # Selecting a key never merges two users' libraries. Redeeming the key,
        # revoking the old session and changing the login happen in one write.
        with self.connect(write=True) as db:
            if db.execute("SELECT 1 FROM jobs WHERE owner=? LIMIT 1", (current_owner,)).fetchone():
                raise JobConflict("当前浏览器已有曲谱，请使用没有曲谱的浏览器恢复。")
            restored = db.execute(
                "UPDATE library_access SET credential=?, recovery_key=NULL WHERE recovery_key=?",
                (new_credential, key_hash),
            )
            if restored.rowcount != 1:
                raise JobConflict("恢复文件已失效，或不属于此数据目录。")

    def recover(self):
        # Called only with the exclusive service lock. Queued uploads remain in FIFO order.
        with self.connect(write=True) as db:
            db.execute(
                """UPDATE jobs SET status='error', message='上次处理被中断，请重试。', updated_at=?
                   WHERE status='running'""",
                (now(),),
            )
            db.execute(
                """UPDATE jobs SET status='cancelled', message='已取消', updated_at=?
                   WHERE status='cancelling'""",
                (now(),),
            )

    def _check_capacity(self, db):
        count = db.execute(
            "SELECT count(*) FROM jobs WHERE status IN ('running','queued','cancelling')"
        ).fetchone()[0]
        if count >= self.settings.max_pending:
            raise QueueFull

    def enqueue(
        self,
        owner: str,
        job_id: str,
        title: str,
        suffix: str,
        preview: bool,
        prefer_mode: str,
        skip_separation: bool,
    ):
        stamp = now()
        with self.connect(write=True) as db:
            self._check_capacity(db)
            db.execute(
                """INSERT INTO jobs(job_id,owner,title,suffix,preview,prefer_mode,skip_separation,
                    status,progress,message,created_at,updated_at,queued_at)
                    VALUES(?,?,?,?,?,?,?,'queued',0,'等待处理',?,?,?)""",
                (job_id, owner, title, suffix, preview, prefer_mode, skip_separation, stamp, stamp, stamp),
            )

    @staticmethod
    def _find(db, owner, job_id):
        row = db.execute("SELECT * FROM jobs WHERE owner=? AND job_id=?", (owner, job_id)).fetchone()
        if row is None:
            raise JobNotFound
        return dict(row)

    def get(self, owner: str, job_id: str) -> dict:
        with self.connect() as db:
            return self._find(db, owner, job_id)

    def list(self, owner: str, *, search="", state="all", limit=12, offset=0) -> dict:
        where = ["owner=?"]
        args = [owner]
        if search.strip():
            where.append("instr(lower(title),lower(?))>0")
            args.append(search.strip())
        if state == "active":
            where.append("status IN ('queued','running','cancelling')")
        elif state == "favorite":
            where.append("favorite=1")
        elif state in TERMINAL:
            where.append("status=?")
            args.append(state)
        query = " FROM jobs WHERE " + " AND ".join(where)
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT count(*)" + query, args).fetchone()[0]
            rows = db.execute(
                "SELECT *" + query + " ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            )
            return {"items": [public_job(row) for row in rows], "total": total}

    def favorite(self, owner, job_id, value):
        with self.connect(write=True) as db:
            self._find(db, owner, job_id)
            db.execute("UPDATE jobs SET favorite=? WHERE job_id=? AND owner=?", (value, job_id, owner))

    def cancel(self, owner, job_id):
        with self.connect(write=True) as db:
            job = self._find(db, owner, job_id)
            if job["status"] not in ACTIVE:
                raise JobConflict("任务已经结束。")
            queued = job["status"] == "queued"
            db.execute(
                "UPDATE jobs SET status=?, message=?, updated_at=? WHERE owner=? AND job_id=?",
                (
                    "cancelled" if queued else "cancelling",
                    "已取消" if queued else "正在取消，请稍候…",
                    now(),
                    owner,
                    job_id,
                ),
            )

    def retry(self, owner, job_id):
        with self.connect(write=True) as db:
            job = self._find(db, owner, job_id)
            if job["status"] not in ("error", "cancelled"):
                raise JobConflict("只能重新处理失败或取消的任务。")
            if not (self.settings.job_dir(owner, job_id) / ("upload" + job["suffix"])).is_file():
                raise JobConflict("原始音频已丢失，请重新上传。")
            self._check_capacity(db)
            stamp = now()
            db.execute(
                """UPDATE jobs SET status='queued', progress=0, message='等待重新处理',
                   queued_at=?, updated_at=? WHERE owner=? AND job_id=?""",
                (stamp, stamp, owner, job_id),
            )

    def delete(self, owner, job_id):
        # Serialize cache reference changes with worker.register_cache. A second
        # arrangement of the same song must keep its shared stem files.
        with self.connect(write=True) as db:
            job = self._find(db, owner, job_id)
            if job["status"] not in TERMINAL:
                raise JobConflict("请先取消任务，等处理结束后再删除。")
            directory = self.settings.job_dir(owner, job_id)
            if directory.exists():
                shutil.rmtree(directory)
            db.execute("DELETE FROM jobs WHERE owner=? AND job_id=?", (owner, job_id))
            db.execute(
                """UPDATE library_access SET recovery_key=NULL WHERE owner=?
                   AND NOT EXISTS(SELECT 1 FROM jobs WHERE owner=?)""",
                (owner, owner),
            )
            self._remove_unused_cache(db, owner, job["cache_key"])

    def _remove_unused_cache(self, db, owner: str, key: str | None):
        if key and re.fullmatch("[0-9a-f]{16,64}", key):
            used = db.execute(
                "SELECT 1 FROM jobs WHERE owner=? AND cache_key=? LIMIT 1", (owner, key)
            ).fetchone()
            directory = self.settings.workspace(owner) / "cache" / key
            if not used and directory.exists():
                shutil.rmtree(directory)

    # Only the local worker uses the following operations.
    def claim(self) -> dict | None:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE status='queued' ORDER BY queued_at,rowid LIMIT 1"
            ).fetchone()
            if not row:
                return None
            db.execute(
                """UPDATE jobs SET status='running', progress=1, message='正在准备音频', updated_at=?
                   WHERE job_id=?""",
                (now(), row["job_id"]),
            )
            return self._find(db, row["owner"], row["job_id"])

    def register_cache(self, owner: str, job_id: str, key: str):
        with self.connect(write=True) as db:
            previous = self._find(db, owner, job_id)["cache_key"]
            db.execute("UPDATE jobs SET cache_key=? WHERE owner=? AND job_id=?", (key, owner, job_id))
            if previous != key:
                self._remove_unused_cache(db, owner, previous)

    def progress(self, owner, job_id, percent, message):
        with self.connect(write=True) as db:
            db.execute(
                """UPDATE jobs SET progress=max(progress,?), message=?, updated_at=?
                   WHERE owner=? AND job_id=? AND status='running'""",
                (min(99, percent), message, now(), owner, job_id),
            )

    def finish(self, owner, job_id, status, message, summary=None):
        with self.connect(write=True) as db:
            job = self._find(db, owner, job_id)
            if job["status"] == "cancelling":
                status, message = "cancelled", "已取消"
            done = status == "done"
            card = {field: summary[field] for field in CARD_FIELDS if field in summary} if done else None
            db.execute(
                """UPDATE jobs SET status=?, progress=?, message=?, updated_at=?, card=?
                   WHERE owner=? AND job_id=? AND status IN ('running','cancelling')""",
                (
                    status,
                    100 if done else job["progress"],
                    message,
                    now(),
                    json.dumps(card, ensure_ascii=False) if card else None,
                    owner,
                    job_id,
                ),
            )
            return status
