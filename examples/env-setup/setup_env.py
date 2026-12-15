"""Colab 訓練環境建置 + 驗證（冪等，可重複執行）。

在 Colab VM 上執行：檢查 GPU / Python / 套件版本，缺的 pip install
（torch 已內建不重裝），跑 GPU smoke test（MLP 200 steps），
產出 env_report.json 與 checkpoint.pt 到 --checkpoint-dir。

遵守 gpu-mcp 約定：--checkpoint-dir / --resume-from /
GPU_MCP_PROGRESS_FILE heartbeat。報告另存 checkpoint_env_report.json，
因為 ColabBackend 只同步 checkpoint* 檔案回本地。
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PACKAGES = {  # import 名 -> pip 名
    "torch": "torch",
    "torchvision": "torchvision",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
}
_step = 0


def progress(stage: str, done: bool = False) -> None:
    global _step
    _step += 1
    print(f"[setup {_step}] {stage}", flush=True)
    p = os.environ.get("GPU_MCP_PROGRESS_FILE")
    if p:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(json.dumps(
            {"epoch": _step, "stage": stage, "done": done, "ts": time.time()}))


def gpu_info() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
         "--format=csv,noheader"],
        capture_output=True, text=True)
    if out.returncode != 0:
        return {"nvidia_smi": None, "error": (out.stderr or out.stdout)[-300:]}
    return {"nvidia_smi": out.stdout.strip()}


def ensure_packages() -> dict:
    versions, installed_now = {}, []
    for mod_name, pip_name in PACKAGES.items():
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
            progress(f"{mod_name} {versions[mod_name]} 已存在，略過安裝")
        except ImportError:
            progress(f"{mod_name} 缺失，pip install {pip_name} ...")
            r = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", pip_name],
                capture_output=True, text=True)
            if r.returncode != 0:
                versions[mod_name] = f"INSTALL FAILED: {r.stderr[-300:]}"
                continue
            installed_now.append(pip_name)
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
    return {"versions": versions, "installed_now": installed_now}


def smoke_test(ckpt_dir: Path) -> dict:
    import torch
    from torch import nn

    progress("smoke test: import torch 完成")
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    result = {
        "cuda_available": cuda,
        "torch_cuda_version": torch.version.cuda,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_capability": (list(torch.cuda.get_device_capability(0))
                           if cuda else None),
    }
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(1024, 32, device=device)
    y = (x.sum(dim=1, keepdim=True) + 0.1 * torch.randn(1024, 1, device=device) > 0).float()
    losses = []
    t0 = time.time()
    for step in range(200):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 199:
            losses.append({"step": step, "loss": round(float(loss.item()), 4)})
            progress(f"smoke step {step} loss {loss.item():.4f} ({device})")
    if cuda:
        torch.cuda.synchronize()
    result.update({
        "steps": 200,
        "loss_curve": losses,
        "loss_first": losses[0]["loss"],
        "loss_last": losses[-1]["loss"],
        "loss_decreased": losses[-1]["loss"] < losses[0]["loss"],
        "seconds": round(time.time() - t0, 2),
        "gpu_mem_allocated_mb": (round(torch.cuda.memory_allocated() / 2**20, 1)
                                 if cuda else None),
        "gpu_mem_reserved_mb": (round(torch.cuda.memory_reserved() / 2**20, 1)
                                if cuda else None),
    })
    torch.save({"epoch": 200,
                "state": {"model": {k: v.cpu() for k, v in
                                    model.state_dict().items()}}},
               ckpt_dir / "checkpoint.pt")
    progress("smoke test 完成，checkpoint.pt 已存")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--resume-from", default=None)  # 冪等建置，不需 resume
    args = ap.parse_args()
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    report = {"ts": time.time(),
              "python": platform.python_version(),
              "platform": platform.platform()}
    progress(f"Python {report['python']}")
    report["gpu"] = gpu_info()
    progress(f"GPU: {report['gpu']}")
    report["packages"] = ensure_packages()
    report["smoke_test"] = smoke_test(ckpt_dir)
    report["ok"] = bool(report["smoke_test"]["cuda_available"]
                        and report["smoke_test"]["loss_decreased"])

    text = json.dumps(report, ensure_ascii=False, indent=2)
    (ckpt_dir / "env_report.json").write_text(text)
    (ckpt_dir / "checkpoint_env_report.json").write_text(text)
    progress("env_report.json 已寫出", done=True)
    print("ENV_REPORT_JSON_BEGIN", flush=True)
    print(text, flush=True)
    print("ENV_REPORT_JSON_END", flush=True)
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
