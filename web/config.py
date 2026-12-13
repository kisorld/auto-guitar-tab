"""Local service limits and the directory boundary shared by the API and worker."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
ENVIRONMENTS = {"production", "development", "test"}
JOB_ID = re.compile(r"[a-f0-9]{32}")
OWNER_ID = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Settings:
    data_dir: Path = ROOT / "data"
    environment: str = "production"
    max_upload_mb: int = 100
    max_duration_s: int = 600
    max_pending: int = 6

    def __post_init__(self):
        if self.root.resolve().is_relative_to(WEB):
            raise ValueError("AGT_DATA_DIR 不能放在 Web 资源目录中")
        if self.environment not in ENVIRONMENTS:
            raise ValueError("AGT_ENV 必须为 production、development 或 test")
        if min(self.max_upload_mb, self.max_duration_s, self.max_pending) < 1:
            raise ValueError("上传大小、时长与队列上限必须为正整数")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            data_dir=Path(os.getenv("AGT_DATA_DIR", ROOT / "data")).expanduser().resolve(),
            environment=os.getenv("AGT_ENV", "production"),
            max_upload_mb=int(os.getenv("AGT_MAX_UPLOAD_MB", "100")),
            max_duration_s=int(os.getenv("AGT_MAX_DURATION_S", "600")),
            max_pending=int(os.getenv("AGT_MAX_PENDING", "6")),
        )

    @property
    def root(self) -> Path:
        return self.data_dir / self.environment

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cookie_name(self) -> str:
        # Ports do not partition browser cookies. Keep parallel installations
        # independent even when both serve the production environment.
        path = os.path.normcase(str(self.root.resolve())).encode("utf-8")
        return f"agt_{self.environment}_{hashlib.sha256(path).hexdigest()[:16]}"

    def workspace(self, owner: str) -> Path:
        if not OWNER_ID.fullmatch(owner):
            raise ValueError("无效的工作区")
        return self.root / "workspaces" / owner

    def job_dir(self, owner: str, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("无效的任务编号")
        return self.workspace(owner) / "jobs" / job_id
