"""範例訓練腳本：示範 gpu-mcp 的 checkpoint / resume / heartbeat 約定。

有 PyTorch 時訓練一個小 MLP；沒有 torch 時用純 Python 模擬訓練迴圈，
resume 語意相同（從 checkpoint 的 epoch 繼續，不重頭來）。

約定：
  --checkpoint-dir DIR    checkpoint 與產出寫這裡
  --resume-from FILE      若給定，從此 checkpoint 繼續
  環境變數 GPU_MCP_PROGRESS_FILE：定期寫 {"epoch": n, "loss": x, "done": bool}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def write_progress(epoch: int, loss: float, done: bool = False) -> None:
    p = os.environ.get("GPU_MCP_PROGRESS_FILE")
    if p:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(json.dumps(
            {"epoch": epoch, "loss": loss, "done": done, "ts": time.time()}))


def save_checkpoint(path: Path, epoch: int, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    try:
        import torch
        torch.save({"epoch": epoch, "state": state}, tmp)
    except ImportError:
        tmp.write_text(json.dumps({"epoch": epoch, "state": state}))
    tmp.replace(path)  # atomic，避免中斷時寫壞 checkpoint


def load_checkpoint(path: Path) -> tuple[int, dict]:
    try:
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except ImportError:
        ckpt = json.loads(path.read_text())
    return ckpt["epoch"], ckpt["state"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-seconds", type=float, default=2.0,
                    help="模擬模式每 epoch 秒數（示範中斷/切換用）")
    args = ap.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, state = 0, {"weight": 0.0}
    if args.resume_from and Path(args.resume_from).exists():
        start_epoch, state = load_checkpoint(Path(args.resume_from))
        print(f"resumed from epoch {start_epoch}", flush=True)

    try:
        import torch
        from torch import nn
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        if state.get("model"):
            model.load_state_dict(state["model"])
        x = torch.randn(512, 16, device=device)
        y = (x.sum(dim=1, keepdim=True) > 0).float()
        for epoch in range(start_epoch, args.epochs):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
            loss.backward(); opt.step()
            print(f"epoch {epoch} loss {loss.item():.4f} ({device})", flush=True)
            save_checkpoint(ckpt_dir / "checkpoint.pt", epoch + 1,
                            {"model": {k: v.cpu() for k, v in model.state_dict().items()}})
            write_progress(epoch + 1, float(loss.item()),
                           done=(epoch + 1 == args.epochs))
    except ImportError:
        # 純 Python 模擬：weight 往目標收斂，loss 遞減
        w = state.get("weight", 0.0)
        for epoch in range(start_epoch, args.epochs):
            time.sleep(args.epoch_seconds)
            w += (1.0 - w) * 0.2
            loss = (1.0 - w) ** 2
            print(f"epoch {epoch} loss {loss:.4f} (simulated)", flush=True)
            save_checkpoint(ckpt_dir / "checkpoint.json", epoch + 1, {"weight": w})
            write_progress(epoch + 1, loss, done=(epoch + 1 == args.epochs))
    print("training done", flush=True)


if __name__ == "__main__":
    main()
