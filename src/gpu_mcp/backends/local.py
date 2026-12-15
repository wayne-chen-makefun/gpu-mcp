"""LocalBackend：本機 CPU/GPU 備援，真的跑 subprocess。

訓練腳本約定（所有後端一致）：
  python train.py --checkpoint-dir <dir> [--resume-from <file>] [job args...]
  環境變數：GPU_MCP_JOB_ID / GPU_MCP_CHECKPOINT_DIR / GPU_MCP_PROGRESS_FILE
  腳本應定期：存 checkpoint 到 checkpoint-dir、更新 progress.json（heartbeat）
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..config import LocalConfig
from ..gpu_probe import NO_GPU_EXIT_CODE, probe_and_write, probe_gpu
from ..models import BackendOutcome, Job
from .base import Backend, PollResult, SubmitContext


def training_env(job: Job, checkpoint_dir: Path, progress_file: Path) -> dict:
    env = dict(os.environ)
    env.update({
        "GPU_MCP_JOB_ID": job.id,
        "GPU_MCP_CHECKPOINT_DIR": str(checkpoint_dir),
        "GPU_MCP_PROGRESS_FILE": str(progress_file),
    })
    return env


def training_argv(python: str, job: Job, checkpoint_dir: Path,
                  resume_from: Path | None) -> list[str]:
    argv = [python, job.script_path, "--checkpoint-dir", str(checkpoint_dir)]
    if resume_from:
        argv += ["--resume-from", str(resume_from)]
    argv += job.args
    return argv


class LocalBackend(Backend):
    name = "local"

    def __init__(self, store, cfg: LocalConfig):
        super().__init__(store)
        self.cfg = cfg
        self._procs: dict[str, subprocess.Popen] = {}
        self._gpu_cache: bool | None = None

    def available(self) -> tuple[bool, str]:
        if not self.cfg.enabled:
            return False, "disabled in config"
        running = sum(1 for p in self._procs.values() if p.poll() is None)
        if running >= self.cfg.max_concurrent:
            return False, f"local busy ({running}/{self.cfg.max_concurrent})"
        return True, "ok (CPU/GPU 本機)"

    def has_gpu(self) -> bool:
        if self._gpu_cache is None:
            self._gpu_cache = probe_gpu()["gpu_available"]
        return self._gpu_cache

    def quota_info(self) -> dict:
        info = probe_gpu()
        return {"backend": self.name, "quota": "unlimited (own machine)",
                "gpu": info["nvidia_smi_devices"] or "none detected",
                "gpu_available": info["gpu_available"]}

    def submit(self, job: Job, ctx: SubmitContext) -> str:
        info = probe_and_write(ctx.job_dir / "gpu_probe.json")
        self._gpu_cache = info["gpu_available"]
        if job.require_gpu and not info["gpu_available"]:
            from .kaggle import QuotaExhausted
            raise QuotaExhausted(
                "local 實測無 GPU，require_gpu job 不在本機 CPU 靜默執行")
        python = self.cfg.python or sys.executable
        log_path = ctx.job_dir / "logs" / f"local-{int(time.time())}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = training_argv(python, job, ctx.checkpoint_dir, ctx.resume_from)
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                argv, stdout=log, stderr=subprocess.STDOUT,
                env=training_env(job, ctx.checkpoint_dir,
                                 ctx.job_dir / "progress.json"),
                start_new_session=True)
        self._procs[job.id] = proc
        (ctx.job_dir / "local.pid").write_text(str(proc.pid))
        (ctx.job_dir / "local.logpath").write_text(str(log_path))
        return str(proc.pid)

    def poll(self, job: Job, handle: str) -> PollResult:
        proc = self._procs.get(job.id)
        if proc is None:
            # server 重啟後用 pid 探測
            try:
                os.kill(int(handle), 0)
                return PollResult(BackendOutcome.RUNNING, "running (pid probe)")
            except Exception:
                return PollResult(BackendOutcome.SESSION_DEAD,
                                  "process gone after server restart")
        rc = proc.poll()
        if rc is None:
            return PollResult(BackendOutcome.RUNNING, "running",
                              progress=self.store.progress(job.id))
        if rc == 0:
            return PollResult(BackendOutcome.COMPLETED, "exit 0")
        return PollResult(BackendOutcome.ERROR, f"exit code {rc}")

    def cancel(self, job: Job, handle: str) -> None:
        proc = self._procs.get(job.id)
        try:
            pid = proc.pid if proc else int(handle)
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            pass

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        p = self.store.job_dir(job.id) / "local.logpath"
        if not p.exists():
            return ""
        lines = Path(p.read_text()).read_text(errors="replace").splitlines()
        return "\n".join(lines[-tail:])
