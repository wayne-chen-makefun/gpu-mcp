"""Job 持久化：本地目錄是真相來源。

workspace/
  jobs/<job_id>/job.json        狀態機
  jobs/<job_id>/checkpoints/    最新 checkpoint（跨後端同步的真相）
  jobs/<job_id>/progress.json   訓練腳本寫的 heartbeat
  jobs/<job_id>/logs/           各 attempt 的 log
  quota.json                    本地估算的後端用量
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .models import Job


class JobStore:
    def __init__(self, workspace: Path):
        self.root = Path(workspace)
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def checkpoint_dir(self, job_id: str) -> Path:
        d = self.job_dir(job_id) / "checkpoints"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, job: Job) -> None:
        with self._lock:
            job.updated_at = time.time()
            d = self.job_dir(job.id)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "job.json.tmp"
            tmp.write_text(json.dumps(job.to_dict(), indent=2, ensure_ascii=False))
            tmp.replace(d / "job.json")  # atomic

    def load(self, job_id: str) -> Job | None:
        p = self.job_dir(job_id) / "job.json"
        if not p.exists():
            return None
        return Job.from_dict(json.loads(p.read_text()))

    def list_jobs(self) -> list[Job]:
        out = []
        for p in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                out.append(Job.from_dict(json.loads(p.read_text())))
            except Exception:
                continue
        return out

    def latest_checkpoint(self, job: Job) -> Path | None:
        d = self.checkpoint_dir(job.id)
        cands = [p for p in d.glob(job.checkpoint_glob) if p.is_file()]
        return max(cands, key=lambda p: p.stat().st_mtime) if cands else None

    def progress(self, job_id: str) -> dict | None:
        p = self.job_dir(job_id) / "progress.json"
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            data["_mtime"] = p.stat().st_mtime
            return data
        except Exception:
            return None

    def quota_ledger(self):
        """本地記帳（Colab 等無額度 API 的後端估算已用時數）。"""
        from .quota import QuotaLedger
        return QuotaLedger(self.root)

    # --- 本地配額估算（Kaggle 官方 quota 以 `kaggle quota` 為準，這裡是備援估算）---
    def record_usage(self, backend: str, hours: float) -> None:
        with self._lock:
            p = self.root / "quota.json"
            data = json.loads(p.read_text()) if p.exists() else {}
            week = time.strftime("%Y-%W", time.gmtime())
            entry = data.setdefault(backend, {})
            entry[week] = entry.get(week, 0.0) + hours
            p.write_text(json.dumps(data, indent=2))

    def usage_this_week(self, backend: str) -> float:
        p = self.root / "quota.json"
        if not p.exists():
            return 0.0
        data = json.loads(p.read_text())
        week = time.strftime("%Y-%W", time.gmtime())
        return float(data.get(backend, {}).get(week, 0.0))
