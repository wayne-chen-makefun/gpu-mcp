"""LightningBackend：官方 lightning-sdk Jobs 全自動後端。

Lightning AI Free 方案：註冊送 5 credits（1 credit = $1，免信用卡），
加綁卡再送 25 credits（一次性、12 個月到期）；T4 $0.55/hr、L4 $0.79/hr，
約 9–54 GPU 小時。官方 SDK 的 Job.run() 本就是為無頭批次訓練設計，
條款允許自動化。

作法：Job.run(image=..., machine=..., command=...)，訓練腳本以 base64
內嵌在 command 中解出執行；checkpoint 若不大於上限也以 base64 帶入還原，
產出寫 job artifacts 目錄，結束後 download_artifacts 拉回本地。
限制：checkpoint 過大（> config 上限）時無法經 command 傳輸，submit 會
明確報錯讓 orchestrator 切換其他後端（Modal/Kaggle 的 Volume/dataset
傳輸無此限制）。憑證走 LIGHTNING_API_KEY 環境變數或 `lightning login`。
"""
from __future__ import annotations

import base64
import os
import re
import shutil
import sys
from pathlib import Path

from ..config import LightningConfig
from ..models import BackendOutcome, Job
from .base import Backend, PollResult, SubmitContext

QUOTA_PATTERNS = re.compile(
    r"(quota|credit|insufficient|balance|billing|payment)", re.I)


def _has_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


class LightningBackend(Backend):
    name = "lightning"
    fully_automated = True

    def __init__(self, store, cfg: LightningConfig):
        super().__init__(store)
        self.cfg = cfg

    def available(self):
        if not self.cfg.enabled:
            return False, "config 未啟用"
        if not _has_module("lightning_sdk"):
            return False, "未安裝 lightning-sdk：pip install -e '.[lightning]'"
        if not self.cfg.teamspace:
            return False, "config 需填 lightning.teamspace（owner/teamspace）"
        if not (os.environ.get("LIGHTNING_API_KEY")
                or Path("~/.lightning").expanduser().exists()):
            return False, "缺憑證：lightning login 或設 LIGHTNING_API_KEY"
        return True, "ok"

    def quota_info(self):
        return {"backend": self.name, "fully_automated": True,
                "free_credits_usd": "註冊 5、綁卡再 +25（一次性）",
                "machine": self.cfg.machine,
                "note": "credits 用完即需付費；checkpoint 經 base64 傳輸有大小上限"}

    def _job_name(self, job: Job) -> str:
        return f"gpu-mcp-{job.id}"

    def submit(self, job: Job, ctx: SubmitContext) -> str:
        script_b64 = base64.b64encode(
            Path(job.script_path).read_bytes()).decode()
        ckpt_b64, ckpt_name = "", ""
        if ctx.resume_from and Path(ctx.resume_from).exists():
            data = Path(ctx.resume_from).read_bytes()
            if len(data) > self.cfg.max_checkpoint_bytes:
                raise RuntimeError(
                    f"checkpoint {len(data)} bytes 超過 Lightning base64 "
                    f"上限 {self.cfg.max_checkpoint_bytes}，請改用 modal/kaggle")
            ckpt_b64 = base64.b64encode(data).decode()
            ckpt_name = Path(ctx.resume_from).name
        from lightning_sdk import Job as LJob, Machine
        args = " ".join(repr(a) for a in job.args)
        command = (
            "python3 - <<'PY'\n"
            "import base64, os, subprocess, sys\n"
            f"open('/tmp/train.py','wb').write(base64.b64decode({script_b64!r}))\n"
            "ckpt_dir = os.path.abspath('checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)\n"
            f"ckpt_b64, ckpt_name = {ckpt_b64!r}, {ckpt_name!r}\n"
            "resume = None\n"
            "if ckpt_b64:\n"
            "    resume = os.path.join(ckpt_dir, ckpt_name)\n"
            "    open(resume,'wb').write(base64.b64decode(ckpt_b64))\n"
            "env = dict(os.environ, GPU_MCP_CHECKPOINT_DIR=ckpt_dir,\n"
            "           GPU_MCP_PROGRESS_FILE=os.path.abspath('progress.json'))\n"
            "argv = [sys.executable, '/tmp/train.py', '--checkpoint-dir', ckpt_dir]\n"
            "if resume: argv += ['--resume-from', resume]\n"
            f"argv += [{args}]\n"
            "sys.exit(subprocess.run(argv, env=env).returncode)\n"
            "PY")
        try:
            ljob = LJob.run(
                name=self._job_name(job), teamspace=self.cfg.teamspace,
                image=self.cfg.image,
                machine=Machine.from_str(self.cfg.machine),
                command=command, interruptible=self.cfg.interruptible)
        except Exception as e:
            if QUOTA_PATTERNS.search(str(e)):
                from .kaggle import QuotaExhausted
                raise QuotaExhausted(str(e)[-300:])
            raise
        return self._job_name(job)

    def _ljob(self, job: Job):
        from lightning_sdk import Job as LJob
        return LJob(self._job_name(job), teamspace=self.cfg.teamspace)

    def poll(self, job: Job, handle: str) -> PollResult:
        try:
            status = str(self._ljob(job).status).lower()
        except Exception as e:
            if QUOTA_PATTERNS.search(str(e)):
                return PollResult(BackendOutcome.QUOTA_EXHAUSTED, str(e)[:300])
            return PollResult(BackendOutcome.ERROR, str(e)[:300])
        if any(k in status for k in ("completed", "succeeded", "success")):
            return PollResult(BackendOutcome.COMPLETED, status)
        if any(k in status for k in ("failed", "error")):
            logs = self.logs(job, handle, tail=50)
            if QUOTA_PATTERNS.search(logs):
                return PollResult(BackendOutcome.QUOTA_EXHAUSTED, logs[-300:])
            return PollResult(BackendOutcome.ERROR, status)
        if any(k in status for k in ("stopped", "cancelled", "killed")):
            return PollResult(BackendOutcome.SESSION_DEAD, status)
        return PollResult(BackendOutcome.RUNNING, status)

    def fetch_outputs(self, job: Job, handle: str) -> None:
        dest = self.store.job_dir(job.id) / "lightning-out"
        dest.mkdir(parents=True, exist_ok=True)
        self._ljob(job).download_artifacts(str(dest))
        target = self.store.checkpoint_dir(job.id)
        target.mkdir(parents=True, exist_ok=True)
        for f in dest.rglob("checkpoint*"):
            if f.is_file():
                shutil.copy(f, target / f.name)
        for prog in dest.rglob("progress.json"):
            shutil.copy(prog, self.store.job_dir(job.id) / "progress.json")
            break

    def cancel(self, job: Job, handle: str) -> None:
        try:
            self._ljob(job).stop()
        except Exception:
            pass

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        try:
            text = self._ljob(job).logs or ""
        except Exception as e:
            return f"(logs 讀取失敗: {e})"
        return "\n".join(str(text).splitlines()[-tail:])
