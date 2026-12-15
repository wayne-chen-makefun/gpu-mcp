"""ModalBackend：官方 Modal SDK 全自動後端。

Modal Starter 方案 $0/月、每月 $30 免費 compute credit（T4 約 $0.59/hr，
約 50 小時/月；需在帳戶綁定付款方式，超額才扣款——建議在 Modal 後台設
workspace budget 上限）。官方 SDK 本就是為無頭自動化設計，條款允許。

作法：產生一個 Modal app（訓練腳本以 base64 內嵌、checkpoint 經 Volume
傳輸），`modal deploy` 後以 Function.spawn() 非同步提交，handle 存
FunctionCall id；poll 以 FunctionCall.from_id().get(timeout=0) 查狀態；
產出（checkpoint/progress.json）寫在 Volume，fetch_outputs 以
`modal volume get` 拉回本地真相目錄。憑證走 MODAL_TOKEN_ID/
MODAL_TOKEN_SECRET 環境變數或 ~/.modal.toml，本程式不碰 token 內容。
"""
from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import ModalConfig
from ..models import BackendOutcome, Job
from .base import Backend, PollResult, SubmitContext

QUOTA_PATTERNS = re.compile(
    r"(quota|credit|billing|payment|budget|exceeded|insufficient)", re.I)

APP_TEMPLATE = '''\
"""gpu-mcp Modal app（自動產生）：還原 checkpoint、跑訓練、產出寫 Volume。"""
import base64, os, subprocess, sys
import modal

app = modal.App("gpu-mcp-{job_id}")
vol = modal.Volume.from_name("gpu-mcp", create_if_missing=True)
image = modal.Image.debian_slim().pip_install({packages!r})

SCRIPT_B64 = {script_b64!r}

@app.function(image=image, gpu={gpu!r}, volumes={{"/vol": vol}},
              timeout={timeout})
def train():
    base = "/vol/{job_id}"
    ckpt_dir = os.path.join(base, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open("/tmp/train.py", "wb") as f:
        f.write(base64.b64decode(SCRIPT_B64))
    resume = None
    for name in sorted(os.listdir(ckpt_dir)):
        if name.startswith("checkpoint"):
            resume = os.path.join(ckpt_dir, name)
    env = dict(os.environ, GPU_MCP_JOB_ID="{job_id}",
               GPU_MCP_CHECKPOINT_DIR=ckpt_dir,
               GPU_MCP_PROGRESS_FILE=os.path.join(base, "progress.json"))
    argv = [sys.executable, "/tmp/train.py", "--checkpoint-dir", ckpt_dir]
    if resume:
        argv += ["--resume-from", resume]
    argv += {args!r}
    rc = subprocess.run(argv, env=env).returncode
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"train exited {{rc}}")
    return "done"
'''

SPAWN_SCRIPT = '''\
import modal
fn = modal.Function.from_name("gpu-mcp-{job_id}", "train")
call = fn.spawn()
print(call.object_id)
'''

POLL_SCRIPT = '''\
import sys, modal
call = modal.FunctionCall.from_id(sys.argv[1])
try:
    print("COMPLETED", call.get(timeout=0))
except TimeoutError:
    print("RUNNING")
except Exception as e:
    print("ERROR", type(e).__name__, str(e)[:400])
'''


def _run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class ModalBackend(Backend):
    name = "modal"
    fully_automated = True

    def __init__(self, store, cfg: ModalConfig):
        super().__init__(store)
        self.cfg = cfg

    def _cli(self) -> str | None:
        return shutil.which("modal") or (
            sys.executable if _has_module("modal") else None)

    def available(self):
        if not self.cfg.enabled:
            return False, "config 未啟用"
        if not _has_module("modal"):
            return False, "未安裝 modal SDK：pip install -e '.[modal]'"
        if not (os.environ.get("MODAL_TOKEN_ID")
                or Path("~/.modal.toml").expanduser().exists()):
            return False, "缺 Modal 憑證：modal setup 或設 MODAL_TOKEN_ID/SECRET"
        return True, "ok"

    def quota_info(self):
        return {"backend": self.name, "fully_automated": True,
                "free_credit_usd_per_month": 30, "gpu": self.cfg.gpu,
                "note": "Starter $0/月含 $30 credit；需綁付款方式，建議設 budget 上限"}

    def submit(self, job: Job, ctx: SubmitContext) -> str:
        work = ctx.job_dir / "modal"
        work.mkdir(parents=True, exist_ok=True)
        # checkpoint 上 Volume（若有）
        if ctx.resume_from and Path(ctx.resume_from).exists():
            r = _run(["modal", "volume", "put", "gpu-mcp",
                      str(ctx.resume_from),
                      f"/{job.id}/checkpoints/{Path(ctx.resume_from).name}"])
            if r.returncode != 0 and "not found" in (r.stderr + r.stdout).lower():
                _run(["modal", "volume", "create", "gpu-mcp"])
                r = _run(["modal", "volume", "put", "gpu-mcp",
                          str(ctx.resume_from),
                          f"/{job.id}/checkpoints/{Path(ctx.resume_from).name}"])
            if r.returncode != 0:
                raise RuntimeError(f"modal volume put 失敗: {r.stderr[-300:]}")
        script_b64 = base64.b64encode(
            Path(job.script_path).read_bytes()).decode()
        app_py = work / "app.py"
        app_py.write_text(APP_TEMPLATE.format(
            job_id=job.id, packages=self.cfg.packages, gpu=self.cfg.gpu,
            timeout=self.cfg.timeout_seconds, script_b64=script_b64,
            args=job.args))
        r = _run(["modal", "deploy", str(app_py)])
        if r.returncode != 0:
            msg = r.stderr + r.stdout
            if QUOTA_PATTERNS.search(msg):
                from .kaggle import QuotaExhausted
                raise QuotaExhausted(msg[-300:])
            raise RuntimeError(f"modal deploy 失敗: {msg[-300:]}")
        spawn_py = work / "spawn.py"
        spawn_py.write_text(SPAWN_SCRIPT.format(job_id=job.id))
        r = _run([sys.executable, str(spawn_py)])
        if r.returncode != 0:
            msg = r.stderr + r.stdout
            if QUOTA_PATTERNS.search(msg):
                from .kaggle import QuotaExhausted
                raise QuotaExhausted(msg[-300:])
            raise RuntimeError(f"modal spawn 失敗: {msg[-300:]}")
        return r.stdout.strip().splitlines()[-1]

    def poll(self, job: Job, handle: str) -> PollResult:
        poll_py = self.store.job_dir(job.id) / "modal" / "poll.py"
        if not poll_py.exists():
            poll_py.parent.mkdir(parents=True, exist_ok=True)
            poll_py.write_text(POLL_SCRIPT)
        r = _run([sys.executable, str(poll_py), handle], timeout=120)
        out = (r.stdout + r.stderr).strip()
        if out.startswith("COMPLETED"):
            return PollResult(BackendOutcome.COMPLETED, out[:200])
        if out.startswith("RUNNING"):
            return PollResult(BackendOutcome.RUNNING)
        if QUOTA_PATTERNS.search(out):
            return PollResult(BackendOutcome.QUOTA_EXHAUSTED, out[:300])
        return PollResult(BackendOutcome.ERROR, out[:300])

    def fetch_outputs(self, job: Job, handle: str) -> None:
        dest = self.store.job_dir(job.id) / "modal-out"
        dest.mkdir(parents=True, exist_ok=True)
        _run(["modal", "volume", "get", "gpu-mcp", f"/{job.id}",
              str(dest), "--force"], timeout=300)
        # 同步 checkpoint/progress 回真相目錄
        ckpt_src = dest / job.id / "checkpoints"
        if not ckpt_src.exists():
            ckpt_src = dest / "checkpoints"
        if ckpt_src.exists():
            target = self.store.checkpoint_dir(job.id)
            target.mkdir(parents=True, exist_ok=True)
            for f in ckpt_src.glob("checkpoint*"):
                shutil.copy(f, target / f.name)
        for prog in dest.rglob("progress.json"):
            shutil.copy(prog, self.store.job_dir(job.id) / "progress.json")
            break

    def cancel(self, job: Job, handle: str) -> None:
        _run(["modal", "app", "stop", f"gpu-mcp-{job.id}"], timeout=120)

    def logs(self, job: Job, handle: str, tail: int = 100) -> str:
        r = _run(["modal", "app", "logs", f"gpu-mcp-{job.id}"],
                 timeout=120)
        return "\n".join((r.stdout + r.stderr).splitlines()[-tail:])


def _has_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None
