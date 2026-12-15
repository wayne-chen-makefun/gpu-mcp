"""ColabBackend：官方 google-colab-cli 全自動實作（notebook 為 fallback）。

Google 官方 Colab CLI（github.com/googlecolab/google-colab-cli，
`pip install google-colab-cli`）定位即「provision GPU/TPU runtime、
執行本地程式、orchestrate automated cloud pipelines」，是官方支援的
自動化路徑。本後端流程：

1. `colab --auth=<oauth2|adc> new -s gpu-mcp-<jobid> --gpu T4` 開 session
2. 產生 wrapper（訓練腳本 + checkpoint 以 base64 內嵌還原到 /content，
   以 --resume-from 啟動，產出寫 /content/checkpoints 與 progress.json），
   以背景 subprocess 跑 `colab exec -s <name> -f wrapper.py`
3. poll 看 subprocess 狀態；fetch_outputs 以 `colab download` 把
   checkpoint/progress 同步回本地真相目錄
4. 結束/取消時 `colab stop -s <name>` 釋放（避免燒 compute units）

免費層限制（2026-12 查證，詳見 README）：通常只給 T4、session 最長
約 12 小時、配額動態未公布、重度使用會被暫時擋 GPU（一天以上）；
CLI session 由後端維持 liveness，但免費層仍可能被回收——回收時
poll 回報 session_dead/quota_exhausted，orchestrator 切下一個後端
從 checkpoint 續訓。一次性 OAuth 登入需使用者本人完成（oauth2 首次
跳瀏覽器同意；或 --auth=adc 用 gcloud ADC，較適合 headless）。

mode="notebook" 時退回半自動 notebook + Drive 同步方案（fallback）。
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

from ..config import ColabConfig
from ..gpu_probe import NO_GPU_EXIT_CODE, PROBE_SNIPPET
from ..models import BackendOutcome, Job
from .base import Backend, PollResult, SubmitContext

QUOTA_PATTERNS = re.compile(
    r"(quota|usage limit|cannot currently connect|no gpu|not available|"
    r"compute units|insufficient|400)", re.I)
DEAD_PATTERNS = re.compile(
    r"(session not found|404|pruned|disconnected|runtime.*(dead|terminated))",
    re.I)

WRAPPER = '''\
"""gpu-mcp Colab wrapper（自動產生）：還原 checkpoint、跑訓練。"""
import base64, os, subprocess, sys
os.makedirs("/content/checkpoints", exist_ok=True)
open("/content/train.py", "wb").write(base64.b64decode({script_b64!r}))
resume = None
ckpt_b64, ckpt_name = {ckpt_b64!r}, {ckpt_name!r}
if ckpt_b64:
    resume = "/content/checkpoints/" + ckpt_name
    open(resume, "wb").write(base64.b64decode(ckpt_b64))
{probe_snippet}
_gpu_mcp_probe("/content/gpu_probe.json", {require_gpu})
env = dict(os.environ, GPU_MCP_JOB_ID={job_id!r},
           GPU_MCP_CHECKPOINT_DIR="/content/checkpoints",
           GPU_MCP_PROGRESS_FILE="/content/progress.json")
argv = [sys.executable, "/content/train.py",
        "--checkpoint-dir", "/content/checkpoints"]
if resume:
    argv += ["--resume-from", resume]
argv += {args!r}
print("gpu-mcp wrapper:", argv, flush=True)
sys.exit(subprocess.run(argv, env=env).returncode)
'''


def _run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def build_notebook(job: Job, drive_folder: str) -> dict:
    base = f"/content/drive/MyDrive/{drive_folder}/{job.id}"
    cells = [
        ("markdown", f"# gpu-mcp job {job.id}\n"
                     "人工步驟：Runtime → Change runtime type → GPU，然後 Run all。\n"
                     "checkpoint 會同步到 Drive，session 中斷後可由其他後端接續。"),
        ("code", "from google.colab import drive\ndrive.mount('/content/drive')"),
        ("code", f"import os, shutil, glob\nBASE = {base!r}\n"
                 "CKPT = '/content/checkpoints'\n"
                 "os.makedirs(CKPT, exist_ok=True)\n"
                 "resume = None\n"
                 "for src in glob.glob(BASE + '/checkpoints/checkpoint*'):\n"
                 "    shutil.copy(src, CKPT)\n"
                 "    resume = os.path.join(CKPT, os.path.basename(src))\n"
                 "print('resume from', resume)"),
        ("code", "import subprocess, sys, os\n"
                 f"argv = [sys.executable, BASE + '/train.py', '--checkpoint-dir', CKPT]\n"
                 "if resume:\n    argv += ['--resume-from', resume]\n"
                 f"argv += {job.args!r}\n"
                 "env = dict(os.environ, GPU_MCP_JOB_ID=" + repr(job.id) + ",\n"
                 "           GPU_MCP_CHECKPOINT_DIR=CKPT,\n"
                 "           GPU_MCP_PROGRESS_FILE=BASE + '/progress.json')\n"
                 "rc = subprocess.run(argv, env=env).returncode\n"
                 "print('training exit', rc)"),
        ("code", "import shutil, glob, os\n"
                 "os.makedirs(BASE + '/checkpoints', exist_ok=True)\n"
                 "for src in glob.glob(CKPT + '/checkpoint*'):\n"
                 "    shutil.copy(src, BASE + '/checkpoints/')\n"
                 "print('checkpoint synced to Drive')"),
    ]
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"accelerator": "GPU",
                     "colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [{"cell_type": t, "metadata": {},
                   "source": s.splitlines(keepends=True),
                   **({"outputs": [], "execution_count": None} if t == "code" else {})}
                  for t, s in cells],
    }




class ColabBackend(Backend):
    name = "colab"

    def __init__(self, store, cfg: ColabConfig):
        super().__init__(store)
        self.cfg = cfg
        # cli 模式全自動；notebook 模式半自動
        self.fully_automated = cfg.mode == "cli"
        self._procs: dict[str, subprocess.Popen] = {}

    # --- 共用 ---
    def _cli(self, *args: str) -> list[str]:
        return ["colab", f"--auth={self.cfg.auth}", *args]

    def _session(self, job: Job) -> str:
        return f"gpu-mcp-{job.id}"

    def available(self) -> tuple[bool, str]:
        if not self.cfg.enabled:
            return False, "disabled in config"
        if self.cfg.mode == "notebook":
            if self.cfg.drive_root and not Path(
                    self.cfg.drive_root).expanduser().exists():
                return False, f"Drive 同步資料夾不存在: {self.cfg.drive_root}"
            return True, "ok（notebook 半自動，需人工開啟）"
        if not shutil.which("colab"):
            return False, ("未安裝官方 Colab CLI："
                           "pip install google-colab-cli（一次性 OAuth 需本人登入）")
        return True, "ok（官方 Colab CLI 全自動）"

    def quota_info(self) -> dict:
        return {"backend": self.name, "mode": self.cfg.mode,
                "fully_automated": self.fully_automated,
                "gpu": self.cfg.gpu,
                "quota": "免費層通常 T4、session 約 12h 上限、配額動態未公布、"
                         "重度使用可能被暫擋 GPU 一天以上",
                "automation": "官方 google-colab-cli（new/exec/download/stop）"
                if self.cfg.mode == "cli" else "notebook 半自動 fallback"}

    def submit(self, job: Job, ctx: SubmitContext) -> str:
        if self.cfg.mode == "notebook":
            return self._submit_notebook(job, ctx)
        return self._submit_cli(job, ctx)

    def poll(self, job: Job, handle: str) -> PollResult:
        if self.cfg.mode == "notebook":
            return self._poll_notebook(job, handle)
        return self._poll_cli(job, handle)

    def fetch_outputs(self, job: Job, handle: str) -> None:
        if self.cfg.mode == "notebook":
            return self._fetch_notebook(job, handle)
        return self._fetch_cli(job, handle)

    def cancel(self, job: Job, handle: str) -> None:
        proc = self._procs.pop(job.id, None)
        if proc and proc.poll() is None:
            proc.terminate()
        if self.cfg.mode == "cli":
            _run(self._cli("stop", "-s", self._session(job)), timeout=120)
            self._ledger_close(job)

    # --- 本地記帳（Colab 無額度 API，估算已用時數用）---
    def _ledger_open(self, job: Job, session: str) -> None:
        try:
            self.store.quota_ledger().record_open(
                "colab", session, gpu=self.cfg.gpu, job_id=job.id)
        except Exception:
            pass  # 記帳失敗不擋訓練

    def _ledger_close(self, job: Job) -> None:
        try:
            self.store.quota_ledger().record_close(
                "colab", self._session(job))
        except Exception:
            pass

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        log = self.store.job_dir(job.id) / "colab.log"
        if log.exists():
            return "\n".join(log.read_text(errors="replace").splitlines()[-tail:])
        return ""

    # --- CLI 全自動 ---
    def _submit_cli(self, job: Job, ctx: SubmitContext) -> str:
        session = self._session(job)
        ckpt_b64, ckpt_name = "", ""
        if ctx.resume_from and Path(ctx.resume_from).exists():
            data = Path(ctx.resume_from).read_bytes()
            if len(data) > self.cfg.max_checkpoint_bytes:
                raise RuntimeError(
                    f"checkpoint {len(data)} bytes 超過 Colab base64 上限 "
                    f"{self.cfg.max_checkpoint_bytes}，請改用 modal/kaggle")
            ckpt_b64 = base64.b64encode(data).decode()
            ckpt_name = Path(ctx.resume_from).name
        # 容量拒絕（503）常見且短暫：每種 GPU 指數退避重試，
        # 主 GPU 拿不到再試 fallback accelerator；全部失敗才回報
        # quota_exhausted 讓 orchestrator 切下一個後端。
        gpus = [self.cfg.gpu] + [g for g in self.cfg.gpu_fallbacks
                                 if g != self.cfg.gpu] if job.require_gpu else []
        last_msg = ""
        opened = False
        for gpu in (gpus or [None]):
            for attempt_i in range(max(1, self.cfg.new_retries)):
                cmd = self._cli("new", "-s", session)
                if gpu:
                    cmd += ["--gpu", gpu]
                r = _run(cmd)
                if r.returncode == 0:
                    opened = True
                    break
                last_msg = r.stderr + r.stdout
                if attempt_i + 1 < max(1, self.cfg.new_retries):
                    time.sleep(self.cfg.retry_backoff_seconds * (2 ** attempt_i))
            if opened:
                break
        if not opened:
            if QUOTA_PATTERNS.search(last_msg) or "503" in last_msg:
                from .kaggle import QuotaExhausted
                raise QuotaExhausted(
                    f"colab new 容量拒絕（試過 GPU {gpus}、各 "
                    f"{self.cfg.new_retries} 次退避重試）: {last_msg[-300:]}")
            raise RuntimeError(f"colab new 失敗: {last_msg[-300:]}")
        self._ledger_open(job, session)
        wrapper = ctx.job_dir / "colab-wrapper.py"
        wrapper.write_text(WRAPPER.format(
            script_b64=base64.b64encode(
                Path(job.script_path).read_bytes()).decode(),
            ckpt_b64=ckpt_b64, ckpt_name=ckpt_name,
            job_id=job.id, args=job.args,
            probe_snippet=PROBE_SNIPPET, require_gpu=job.require_gpu))
        log = open(ctx.job_dir / "colab.log", "ab")
        proc = subprocess.Popen(
            self._cli("exec", "-s", session, "--timeout", "0",
                      "-f", str(wrapper)),
            stdout=log, stderr=subprocess.STDOUT)
        self._procs[job.id] = proc
        (ctx.job_dir / "colab.pid").write_text(str(proc.pid))
        return session

    def _poll_cli(self, job: Job, handle: str) -> PollResult:
        proc = self._procs.get(job.id)
        if proc is None:  # server 重啟後以 pid 檔找回
            pid_file = self.store.job_dir(job.id) / "colab.pid"
            if pid_file.exists():
                try:
                    os.kill(int(pid_file.read_text()), 0)
                    return PollResult(BackendOutcome.RUNNING, "exec 執行中")
                except (ProcessLookupError, ValueError):
                    pass
            return PollResult(BackendOutcome.SESSION_DEAD,
                              "找不到 exec process，判定 session 中斷")
        rc = proc.poll()
        if rc is None:
            self._fetch_cli(job, handle, progress_only=True)
            return PollResult(BackendOutcome.RUNNING, "exec 執行中")
        self._procs.pop(job.id, None)
        if rc == 0:
            return PollResult(BackendOutcome.COMPLETED, "訓練完成")
        log_tail = self.logs(job, handle, tail=50)
        if rc == NO_GPU_EXIT_CODE or "GPU_MCP_NO_GPU" in log_tail:
            return PollResult(BackendOutcome.GPU_UNAVAILABLE,
                              "Colab session 實測無 GPU（免費層給 CPU/容量不足）: "
                              + log_tail[-200:])
        if QUOTA_PATTERNS.search(log_tail):
            return PollResult(BackendOutcome.QUOTA_EXHAUSTED, log_tail[-300:])
        if DEAD_PATTERNS.search(log_tail):
            return PollResult(BackendOutcome.SESSION_DEAD, log_tail[-300:])
        return PollResult(BackendOutcome.ERROR, f"exec exit {rc}: {log_tail[-200:]}")

    def _fetch_cli(self, job: Job, handle: str,
                   progress_only: bool = False) -> None:
        session = self._session(job)
        job_dir = self.store.job_dir(job.id)
        # progress.json（heartbeat）
        _run(self._cli("download", "-s", session, "/content/progress.json",
                       str(job_dir / "progress.json")), timeout=120)
        _run(self._cli("download", "-s", session, "/content/gpu_probe.json",
                       str(job_dir / "gpu_probe.json")), timeout=120)
        if progress_only:
            return
        dest = job_dir / "colab-out"
        dest.mkdir(parents=True, exist_ok=True)
        # colab download 只支援單檔（下載目錄會靜默失敗，2026-12-15 實測），
        # 先 ls 遠端 checkpoint 目錄，再逐檔下載 checkpoint*。
        names = {"checkpoint.pt"}
        ls = _run(self._cli("ls", "-s", session, "/content/checkpoints"),
                  timeout=120)
        for tok in re.split(r"\s+", ls.stdout + ls.stderr):
            base = tok.strip().rstrip("/").rsplit("/", 1)[-1]
            if base.startswith("checkpoint") and "." in base:
                names.add(base)
        target = self.store.checkpoint_dir(job.id)
        target.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            out = dest / name
            r = _run(self._cli("download", "-s", session,
                               f"/content/checkpoints/{name}", str(out)),
                     timeout=600)
            if r.returncode == 0 and out.exists() and out.stat().st_size:
                shutil.copy(out, target / name)
        # 釋放 session，避免燒額度
        _run(self._cli("stop", "-s", session), timeout=120)
        self._ledger_close(job)

    # --- notebook 半自動 fallback ---
    def _drive_job_dir(self, job: Job) -> Path | None:
        if not self.cfg.drive_root:
            return None
        return (Path(self.cfg.drive_root).expanduser()
                / self.cfg.drive_folder / job.id)

    def _submit_notebook(self, job: Job, ctx: SubmitContext) -> str:
        nb = build_notebook(job, self.cfg.drive_folder)
        nb_path = ctx.job_dir / f"colab-{job.id}.ipynb"
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
        drive_dir = self._drive_job_dir(job)
        if drive_dir:
            (drive_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            shutil.copy(nb_path, drive_dir / nb_path.name)
            shutil.copy(job.script_path, drive_dir / "train.py")
            if ctx.resume_from:
                shutil.copy(ctx.resume_from,
                            drive_dir / "checkpoints" / ctx.resume_from.name)
            return str(drive_dir / nb_path.name)
        return str(nb_path)

    def manual_instructions(self, job: Job, handle: str) -> str:
        return (f"請人工開啟 Colab notebook：{handle}\n"
                "1) 上傳到 Google Drive 後以 Colab 開啟（或直接從 Drive 開）\n"
                "2) Runtime → Change runtime type → GPU\n"
                "3) Run all；checkpoint 會同步回 Drive\n"
                "session 中斷/額度用完時，系統會偵測 heartbeat 逾時並切換後端續訓。")

    def _poll_notebook(self, job: Job, handle: str) -> PollResult:
        drive_dir = self._drive_job_dir(job)
        if drive_dir:
            prog = drive_dir / "progress.json"
            if prog.exists():
                shutil.copy(prog, self.store.job_dir(job.id) / "progress.json")
                try:
                    data = json.loads(prog.read_text())
                except Exception:
                    data = {}
                if data.get("done"):
                    return PollResult(BackendOutcome.COMPLETED, "progress.done")
                age = time.time() - prog.stat().st_mtime
                return PollResult(BackendOutcome.RUNNING,
                                  f"heartbeat {age:.0f}s ago", progress=data)
        return PollResult(BackendOutcome.WAITING_MANUAL,
                          self.manual_instructions(job, handle))

    def _fetch_notebook(self, job: Job, handle: str) -> None:
        drive_dir = self._drive_job_dir(job)
        if not drive_dir:
            return
        ckpt_dir = self.store.checkpoint_dir(job.id)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for src in (drive_dir / "checkpoints").glob("checkpoint*"):
            shutil.copy(src, ckpt_dir / src.name)
