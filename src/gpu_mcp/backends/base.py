"""後端抽象層。

每個後端實作：
- available() -> (bool, 說明)：目前能否接 job（配額/憑證/人工步驟）
- submit(job, ctx) -> handle：提交訓練；ctx 含 checkpoint 路徑等
- poll(job, handle) -> PollResult：狀態；quota_exhausted / session_dead 觸發切換
- fetch_outputs(job, handle)：把遠端 checkpoint/log 同步回本地真相目錄
- cancel(job, handle)
- logs(job, handle, tail) -> str
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..models import BackendOutcome, Job
from ..store import JobStore


@dataclass
class SubmitContext:
    checkpoint_dir: Path          # 本地 checkpoint 真相目錄
    resume_from: Path | None      # 最新 checkpoint（None = 從頭訓練）
    job_dir: Path


@dataclass
class PollResult:
    outcome: BackendOutcome
    message: str = ""
    progress: dict | None = None


class Backend:
    name = "base"
    fully_automated = True  # False = 半自動（如 Colab），不進預設全自動鏈

    def __init__(self, store: JobStore):
        self.store = store

    def available(self) -> tuple[bool, str]:
        return True, "ok"

    def has_gpu(self) -> bool | None:
        """提交前可知的 GPU 狀態：True/False 已知、None 未知（遠端，靠探針）。"""
        return None

    def quota_info(self) -> dict:
        return {"backend": self.name}

    def submit(self, job: Job, ctx: SubmitContext) -> str:
        raise NotImplementedError

    def poll(self, job: Job, handle: str) -> PollResult:
        raise NotImplementedError

    def fetch_outputs(self, job: Job, handle: str) -> None:
        """把遠端產出同步回本地；預設無動作（local 直接寫本地）。"""

    def cancel(self, job: Job, handle: str) -> None:
        pass

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        return ""
