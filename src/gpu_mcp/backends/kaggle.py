"""KaggleBackend：官方 Kaggle API / CLI 真實實作（kernels push/status/output）。

這是官方支援的路徑：push 一個 kernel 版本即在 Kaggle 伺服器上執行，
不需要開著瀏覽器。免費 GPU 約 30h/週（浮動）、單次最長 12h、T4 x2，
需手機驗證帳號。憑證走 ~/.kaggle/kaggle.json 或 KAGGLE_USERNAME/KAGGLE_KEY
環境變數，由 kaggle CLI 自行讀取，本程式不碰 token 內容。

checkpoint 跨後端同步：提交前若本地有 checkpoint，先上傳成 private dataset
（<user>/gpu-mcp-<jobid>-ckpt）並掛進 kernel；kernel 內的 wrapper 把它複製到
working 目錄後以 --resume-from 啟動訓練。訓練產出寫到 /kaggle/working，
結束/中斷後以 kernels output 下載回本地真相目錄。
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import KaggleConfig
from ..gpu_probe import PROBE_SNIPPET
from ..models import BackendOutcome, Job
from .base import Backend, PollResult, SubmitContext

QUOTA_PATTERNS = re.compile(
    r"(quota|gpu hours|exceeded.*limit|no gpu|accelerator.*unavailable)", re.I)

# 腳本 base64 內嵌進 run.py 的上限。Kaggle SaveKernel 對 kernel code 大小有
# 未公開上限，實測 0.96MB 腳本（base64 後 ~1.3MB）即回不透明的 400
# Bad Request（2026-12-15 R11 型態 CNN 卡 1.5h 的真因）。超過上限改走
# private dataset 掛載，wrapper 從 /kaggle/input 複製 train.py。
SCRIPT_INLINE_LIMIT = 256_000

WRAPPER = '''\
"""gpu-mcp Kaggle wrapper：還原 checkpoint、跑訓練、把產出留在 /kaggle/working。"""
import base64, os, shutil, subprocess, sys, glob
open("/kaggle/working/train.py","wb").write(base64.b64decode({script_b64!r}))

CKPT_DIR = "/kaggle/working/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
resume = None
for src in glob.glob("/kaggle/input/*/checkpoint*"):
    dst = os.path.join(CKPT_DIR, os.path.basename(src))
    shutil.copy(src, dst)
    resume = dst
{probe_snippet}
_gpu_mcp_probe("/kaggle/working/gpu_probe.json", {require_gpu})
env = dict(os.environ, GPU_MCP_JOB_ID="{job_id}",
           GPU_MCP_CHECKPOINT_DIR=CKPT_DIR,
           GPU_MCP_PROGRESS_FILE="/kaggle/working/progress.json")
argv = [sys.executable, "/kaggle/working/train.py", "--checkpoint-dir", CKPT_DIR]
if resume:
    argv += ["--resume-from", resume]
argv += {args!r}
print("gpu-mcp wrapper:", argv, flush=True)
sys.exit(subprocess.run(argv, env=env).returncode)
'''

WRAPPER_SCRIPT_DATASET = '''\
"""gpu-mcp Kaggle wrapper（大腳本版）：train.py 由 dataset 掛載提供。"""
import os, shutil, subprocess, sys, glob
srcs = glob.glob("/kaggle/input/*/train.py")
assert srcs, "dataset 內找不到 train.py: " + str(glob.glob("/kaggle/input/*/*"))
shutil.copy(srcs[0], "/kaggle/working/train.py")

CKPT_DIR = "/kaggle/working/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
resume = None
for src in glob.glob("/kaggle/input/*/checkpoint*"):
    dst = os.path.join(CKPT_DIR, os.path.basename(src))
    shutil.copy(src, dst)
    resume = dst
{probe_snippet}
_gpu_mcp_probe("/kaggle/working/gpu_probe.json", {require_gpu})
env = dict(os.environ, GPU_MCP_JOB_ID="{job_id}",
           GPU_MCP_CHECKPOINT_DIR=CKPT_DIR,
           GPU_MCP_PROGRESS_FILE="/kaggle/working/progress.json")
argv = [sys.executable, "/kaggle/working/train.py", "--checkpoint-dir", CKPT_DIR]
if resume:
    argv += ["--resume-from", resume]
argv += {args!r}
print("gpu-mcp wrapper:", argv, flush=True)
sys.exit(subprocess.run(argv, env=env).returncode)
'''


def _run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class KaggleBackend(Backend):
    name = "kaggle"

    def __init__(self, store, cfg: KaggleConfig):
        super().__init__(store)
        self.cfg = cfg

    # --- CLI / 憑證 ---
    def _cli(self) -> list[str] | None:
        exe = shutil.which("kaggle")
        if exe:
            return [exe]
        probe = _run([sys.executable, "-m", "kaggle", "--version"], timeout=30)
        return [sys.executable, "-m", "kaggle"] if probe.returncode == 0 else None

    def _username(self) -> str:
        if self.cfg.username:
            return self.cfg.username
        import os
        if os.environ.get("KAGGLE_USERNAME"):
            return os.environ["KAGGLE_USERNAME"]
        p = Path("~/.kaggle/kaggle.json").expanduser()
        if p.exists():
            try:
                return json.loads(p.read_text()).get("username", "")
            except Exception:
                return ""
        return ""

    def available(self) -> tuple[bool, str]:
        if not self.cfg.enabled:
            return False, "disabled in config"
        if self._cli() is None:
            return False, "kaggle CLI 未安裝（pip install kaggle）"
        if not self._username():
            return False, "未設定 Kaggle 憑證（~/.kaggle/kaggle.json 或 KAGGLE_USERNAME/KAGGLE_KEY）"
        used = self.store.usage_this_week(self.name)
        if used >= self.cfg.weekly_gpu_hours:
            return False, f"本地估算本週 GPU 已用 {used:.1f}h / {self.cfg.weekly_gpu_hours}h"
        return True, "ok"

    def quota_info(self) -> dict:
        info = {"backend": self.name,
                "weekly_gpu_hours_limit": self.cfg.weekly_gpu_hours,
                "local_estimate_used_hours": round(self.store.usage_this_week(self.name), 2),
                "accelerator": self.cfg.accelerator,
                "note": "官方約 30h/週浮動、單次最長 12h；以 kaggle quota / 帳號頁為準"}
        cli = self._cli()
        if cli:  # 新版 CLI 有 quota 子命令，舊版沒有就跳過
            try:
                r = _run(cli + ["quota", "--format", "json"], timeout=60)
                if r.returncode == 0 and r.stdout.strip():
                    info["kaggle_quota_cli"] = r.stdout.strip()[:2000]
            except Exception:
                pass
        return info

    # --- dataset 上傳（checkpoint / 大腳本共用）---
    def _push_dataset(self, slug: str, ds_dir: Path, files: list[Path]) -> str:
        cli, user = self._cli(), self._username()
        ds_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if Path(f).resolve() != (ds_dir / f.name).resolve():
                shutil.copy(f, ds_dir / f.name)
        (ds_dir / "dataset-metadata.json").write_text(json.dumps({
            "title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}))
        r = _run(cli + ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"])
        if r.returncode != 0:  # 已存在 → 新版本
            r = _run(cli + ["datasets", "version", "-p", str(ds_dir),
                            "-m", f"gpu-mcp {slug}", "--dir-mode", "zip"])
        if r.returncode != 0:
            raise RuntimeError(
                f"dataset {slug} 上傳失敗: {(r.stdout + r.stderr)[-800:]}")
        self._wait_dataset_ready(f"{user}/{slug}")
        return f"{user}/{slug}"

    def _wait_dataset_ready(self, ref: str, timeout_s: int = 300) -> None:
        """dataset 上傳後需處理時間，未 ready 就 push kernel 會失敗/掛不到。"""
        import time
        cli = self._cli()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = _run(cli + ["datasets", "status", ref], timeout=60)
            text = (r.stdout + r.stderr).lower()
            if "ready" in text:
                return
            if r.returncode != 0 and "not found" not in text:
                return  # 查不到狀態不擋路，交給 kernel push 判定
            time.sleep(10)

    def _push_checkpoint_dataset(self, job: Job, ctx: SubmitContext) -> str | None:
        if not ctx.resume_from:
            return None
        return self._push_dataset(f"gpu-mcp-{job.id}-ckpt",
                                  ctx.job_dir / "kaggle-ckpt-dataset",
                                  [ctx.resume_from])

    def _push_script_dataset(self, job: Job, ctx: SubmitContext) -> str:
        src = Path(job.script_path)
        ds_dir = ctx.job_dir / "kaggle-script-dataset"
        ds_dir.mkdir(parents=True, exist_ok=True)
        staged = ds_dir / "train.py"
        shutil.copy(src, staged)
        return self._push_dataset(f"gpu-mcp-{job.id}-script", ds_dir, [staged])

    # --- submit / poll / fetch ---
    def submit(self, job: Job, ctx: SubmitContext) -> str:
        cli, user = self._cli(), self._username()
        if not cli or not user:
            raise RuntimeError("Kaggle CLI/憑證未就緒")
        datasets = []
        ckpt_ds = self._push_checkpoint_dataset(job, ctx)
        if ckpt_ds:
            datasets.append(ckpt_ds)
        slug = f"gpu-mcp-{job.id}"
        kdir = ctx.job_dir / "kaggle-kernel"
        kdir.mkdir(parents=True, exist_ok=True)
        script_bytes = Path(job.script_path).read_bytes()
        if len(script_bytes) > SCRIPT_INLINE_LIMIT:
            # 大腳本走 dataset 掛載，避免 SaveKernel 400（見 SCRIPT_INLINE_LIMIT）
            datasets.append(self._push_script_dataset(job, ctx))
            (kdir / "run.py").write_text(
                WRAPPER_SCRIPT_DATASET.format(job_id=job.id, args=job.args,
                                       probe_snippet=PROBE_SNIPPET,
                                       require_gpu=job.require_gpu))
        else:
            script_b64 = base64.b64encode(script_bytes).decode()
            (kdir / "run.py").write_text(
                WRAPPER.format(job_id=job.id, args=job.args,
                               script_b64=script_b64,
                               probe_snippet=PROBE_SNIPPET,
                               require_gpu=job.require_gpu))
        meta = {
            "id": f"{user}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script",
            "is_private": self.cfg.private_kernel,
            "enable_gpu": job.require_gpu,
            "enable_internet": self.cfg.enable_internet,
            "dataset_sources": datasets,
            "competition_sources": [], "kernel_sources": [],
        }
        if job.require_gpu:
            meta["machine_shape"] = self.cfg.accelerator
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        cmd = cli + ["kernels", "push", "-p", str(kdir)]
        if job.require_gpu:
            cmd += ["--accelerator", self.cfg.accelerator]
        r = _run(cmd)
        if r.returncode != 0:
            msg = (r.stdout + r.stderr)[-2000:]
            if QUOTA_PATTERNS.search(msg):
                raise QuotaExhausted(msg)
            raise RuntimeError(
                f"kaggle kernels push 失敗（script {len(script_bytes)} bytes、"
                f"run.py {(kdir / 'run.py').stat().st_size} bytes）: {msg}")
        return f"{user}/{slug}"

    def poll(self, job: Job, handle: str) -> PollResult:
        cli = self._cli()
        r = _run(cli + ["kernels", "status", handle], timeout=120)
        text = (r.stdout + r.stderr).strip()
        low = text.lower()
        if "complete" in low:
            return PollResult(BackendOutcome.COMPLETED, text[-300:])
        if "error" in low or "cancel" in low:
            if QUOTA_PATTERNS.search(text):
                return PollResult(BackendOutcome.QUOTA_EXHAUSTED, text[-300:])
            return PollResult(BackendOutcome.ERROR, text[-300:])
        return PollResult(BackendOutcome.RUNNING, text[-300:])

    def fetch_outputs(self, job: Job, handle: str) -> None:
        cli = self._cli()
        out_dir = self.store.job_dir(job.id) / "kaggle-output"
        out_dir.mkdir(parents=True, exist_ok=True)
        _run(cli + ["kernels", "output", handle, "-p", str(out_dir), "--force"],
             timeout=900)
        ckpt_dir = self.store.checkpoint_dir(job.id)
        for src in out_dir.rglob("checkpoint*"):
            if src.is_file():
                shutil.copy(src, ckpt_dir / src.name)
        probe = out_dir / "gpu_probe.json"
        if probe.exists():
            shutil.copy(probe, self.store.job_dir(job.id) / "gpu_probe.json")
        prog = out_dir / "progress.json"
        if prog.exists():
            shutil.copy(prog, self.store.job_dir(job.id) / "progress.json")

    def cancel(self, job: Job, handle: str) -> None:
        # Kaggle API 無取消 kernel 的官方命令；只能等它跑完或在網頁手動停止。
        # 這裡不假裝能取消，orchestrator 會標記 job cancelled 並停止追蹤，
        # 但遠端 kernel 可能仍消耗配額直到結束（README 有說明）。
        pass

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        out_dir = self.store.job_dir(job.id) / "kaggle-output"
        logs = sorted(out_dir.rglob("*.log")) if out_dir.exists() else []
        if not logs:
            return "(尚無 log；kernel 結束後以 kernels output 下載)"
        return "\n".join(logs[-1].read_text(errors="replace").splitlines()[-tail:])


class QuotaExhausted(RuntimeError):
    pass
