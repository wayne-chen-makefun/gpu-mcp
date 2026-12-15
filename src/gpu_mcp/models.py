"""Job / attempt 資料模型與狀態機定義。"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum


class JobState(str, Enum):
    QUEUED = "queued"                # 等待提交到某個後端
    RUNNING = "running"              # 已在後端執行
    WAITING_MANUAL = "waiting_manual"  # Colab：等使用者人工開啟 session
    COMPLETED = "completed"
    FAILED = "failed"                # 所有後端都失敗/額度耗盡且無備援
    CANCELLED = "cancelled"


TERMINAL = {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED}


class BackendOutcome(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    QUOTA_EXHAUSTED = "quota_exhausted"  # 額度用完 → 觸發切換
    SESSION_DEAD = "session_dead"        # session 中斷/heartbeat 逾時 → 觸發切換
    ERROR = "error"                      # 其他錯誤 → 視設定決定是否切換
    GPU_UNAVAILABLE = "gpu_unavailable"  # require_gpu 但 worker 實測無 GPU
                                         # （如 Kaggle 未電話驗證靜默降 CPU）
                                         # → 本 job 內排除該後端並切換
    WAITING_MANUAL = "waiting_manual"


@dataclass
class Attempt:
    backend: str
    handle: str = ""                 # 後端專屬識別（kernel slug / pid / notebook 路徑）
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    outcome: str = ""                # BackendOutcome 值，結束時填
    message: str = ""
    resumed_from_checkpoint: str = ""  # 本次 attempt 從哪個 checkpoint 繼續
    gpu_probe: dict = field(default_factory=dict)  # worker GPU 實測結果


@dataclass
class Job:
    script_path: str
    name: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    args: list[str] = field(default_factory=list)
    require_gpu: bool = True
    estimated_hours: float = 1.0     # 預估訓練時長（額度感知排程用）
    state: JobState = JobState.QUEUED
    backend_order: list[str] = field(default_factory=list)  # 本 job 的後端優先序
    attempts: list[Attempt] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_error: str = ""
    # checkpoint 策略：訓練腳本約定把 checkpoint 寫到 checkpoint_dir，
    # 並定期更新 progress.json（heartbeat）。見 README「訓練腳本約定」。
    checkpoint_glob: str = "checkpoint*"

    @property
    def current_attempt(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def tried_backends(self) -> list[str]:
        return [a.backend for a in self.attempts]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        d = dict(d)
        d["state"] = JobState(d["state"])
        d["attempts"] = [Attempt(**a) for a in d.get("attempts", [])]
        return cls(**d)
