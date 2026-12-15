"""GPU 實測探針：後端宣稱給 GPU 不算數，worker 上實測才算。

背景（2026-12-15 實測）：Kaggle 未電話驗證帳號 push kernel 時，
enable_gpu/machine_shape 會被伺服器接受並儲存，但 worker 靜默開
CPU-only image（torch +cpu 版），GPU quota 也不消耗——job 用 CPU
跑完還回報成功，使用者完全無從得知。Colab 免費層同理可能給 CPU。

因此每個後端的 wrapper 在訓練前先跑探針：
- nvidia-smi -L 列裝置（最可靠，不依賴 torch build）
- /dev/nvidia* 裝置節點
- torch.cuda.is_available() / 裝置名（torch 存在時）
結果寫 gpu_probe.json 並印 GPU_MCP_PROBE 行；require_gpu 且無 GPU
時 wrapper 以 exit code 86 結束，orchestrator 判定 gpu_unavailable
並切換後端，絕不靜默用 CPU 跑完。
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
from pathlib import Path

NO_GPU_EXIT_CODE = 86
PROBE_FILENAME = "gpu_probe.json"


def probe_gpu() -> dict:
    """在本機/worker 上實測 GPU。回 dict，gpu_available 為最終判定。"""
    devices: list[str] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run([smi, "-L"], capture_output=True, text=True,
                               timeout=30)
            devices = [ln.strip() for ln in r.stdout.splitlines()
                       if ln.strip().startswith("GPU")]
        except Exception:
            pass
    nodes = sorted(glob.glob("/dev/nvidia[0-9]*"))
    torch_info: dict = {}
    try:
        import torch
        torch_info = {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "cuda_devices": [torch.cuda.get_device_name(i)
                             for i in range(torch.cuda.device_count())],
        }
    except Exception as e:  # torch 未安裝不代表沒 GPU，以 nvidia-smi 為準
        torch_info = {"torch_error": str(e)[:200]}
    gpu_available = bool(devices) or bool(torch_info.get("cuda_available"))
    return {
        "gpu_available": gpu_available,
        "nvidia_smi_devices": devices,
        "dev_nodes": nodes,
        **torch_info,
    }


def probe_and_write(path: str | Path) -> dict:
    info = probe_gpu()
    try:
        Path(path).write_text(json.dumps(info, indent=2))
    except Exception:
        pass
    print("GPU_MCP_PROBE " + json.dumps(info), flush=True)
    if not info["gpu_available"]:
        print("GPU_MCP_NO_GPU require_gpu job 在此 worker 拿不到 GPU", flush=True)
    return info


# 嵌入遠端 wrapper 的探針片段（自包含，不依賴 gpu_mcp 套件已安裝）。
# 使用方式：wrapper 內先 exec 本片段、呼叫 _gpu_mcp_probe(path, require_gpu)，
# require_gpu 且無 GPU 時直接 sys.exit(86)，不浪費時間用 CPU 跑訓練。
PROBE_SNIPPET = '''
import glob as _glob, json as _json, shutil as _shutil, subprocess as _sp, sys as _sys
def _gpu_mcp_probe(_path, _require_gpu):
    _devices = []
    _smi = _shutil.which("nvidia-smi")
    if _smi:
        try:
            _r = _sp.run([_smi, "-L"], capture_output=True, text=True, timeout=30)
            _devices = [ln.strip() for ln in _r.stdout.splitlines()
                        if ln.strip().startswith("GPU")]
        except Exception:
            pass
    _info = {"gpu_available": bool(_devices),
             "nvidia_smi_devices": _devices,
             "dev_nodes": sorted(_glob.glob("/dev/nvidia[0-9]*"))}
    try:
        import torch as _torch
        _info["torch_version"] = _torch.__version__
        _info["cuda_available"] = bool(_torch.cuda.is_available())
        _info["cuda_device_count"] = int(_torch.cuda.device_count())
        _info["cuda_devices"] = [_torch.cuda.get_device_name(i)
                                 for i in range(_torch.cuda.device_count())]
        _info["gpu_available"] = _info["gpu_available"] or _info["cuda_available"]
    except Exception as _e:
        _info["torch_error"] = str(_e)[:200]
    try:
        open(_path, "w").write(_json.dumps(_info, indent=2))
    except Exception:
        pass
    print("GPU_MCP_PROBE " + _json.dumps(_info), flush=True)
    if _require_gpu and not _info["gpu_available"]:
        print("GPU_MCP_NO_GPU require_gpu job 在此 worker 拿不到 GPU", flush=True)
        _sys.exit(86)
    return _info
'''
