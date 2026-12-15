"""設定載入：YAML 設定檔 + 環境變數覆寫。憑證不在此處理（Kaggle 走 ~/.kaggle/kaggle.json 或 KAGGLE_USERNAME/KAGGLE_KEY 環境變數，由 kaggle CLI 自行讀取）。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class KaggleConfig:
    enabled: bool = True
    username: str = ""               # 留空則從 ~/.kaggle/kaggle.json 讀
    accelerator: str = "NvidiaTeslaT4"  # 2026-09 起免費 GPU 為 T4 x2，P100 已退役
    weekly_gpu_hours: float = 30.0   # 官方約 30h/週（浮動，依需求調整）
    private_kernel: bool = True
    enable_internet: bool = False


@dataclass
class ModalConfig:
    enabled: bool = True
    gpu: str = "T4"                  # Starter $30/月 credit；T4 約 $0.59/hr
    packages: list = field(default_factory=lambda: ["torch"])
    timeout_seconds: int = 86400     # Modal function 上限 24h


@dataclass
class LightningConfig:
    enabled: bool = True
    teamspace: str = ""              # 必填：owner/teamspace
    machine: str = "T4"              # T4 $0.55/hr、L4 $0.79/hr
    image: str = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
    interruptible: bool = True       # 中斷型機器較便宜，靠 checkpoint 續訓
    max_checkpoint_bytes: int = 8_000_000  # base64 經 command 傳輸上限


@dataclass
class ColabConfig:
    # 官方 google-colab-cli 全自動（mode="cli"）；mode="notebook" 為半自動 fallback
    enabled: bool = True
    mode: str = "cli"                # cli | notebook
    gpu: str = "T4"                  # 免費層通常 T4；L4/G4/H100/A100 需付費額度
    gpu_fallbacks: list = field(default_factory=lambda: ["L4"])  # 容量拒絕時依序試
    new_retries: int = 3             # colab new 容量拒絕（503）重試次數（每種 GPU）
    retry_backoff_seconds: float = 20.0  # 重試退避基數（指數退避）
    auth: str = "oauth2"             # oauth2（首次瀏覽器同意）| adc（gcloud ADC）
    max_checkpoint_bytes: int = 8_000_000
    # Colab 無法全自動（見 README 條款說明）：產生 notebook + Drive 同步，
    # 使用者人工開啟 session。drive_root 是本機 Google Drive 同步資料夾路徑，
    # 留空則只產生 notebook、不做本機同步偵測。
    drive_root: str = ""
    drive_folder: str = "gpu-mcp"


@dataclass
class LocalConfig:
    enabled: bool = True
    python: str = ""                 # 留空用目前的 python
    max_concurrent: int = 1


@dataclass
class FailoverConfig:
    heartbeat_timeout_seconds: float = 900.0   # progress.json 超過此時間未更新視為 session 死亡
    max_attempts: int = 6                      # 單一 job 最多嘗試次數（含切換）
    retry_same_backend_on_error: int = 1       # 一般錯誤時同後端重試次數（額度耗盡不重試同後端）
    poll_interval_seconds: float = 30.0


@dataclass
class QuotaConfig:
    """額度感知排程：提交前查額度，跳過剩餘不足的後端。"""
    enabled: bool = True
    cache_ttl_seconds: float = 300.0     # 額度查詢快取（Kaggle/Modal/Lightning）
    default_estimated_hours: float = 1.0  # submit 未給預估時長時的預設
    safety_margin_hours: float = 0.25    # 剩餘需 >= 預估 + 此安全邊際才派送
    sort_by_reset: bool = True           # 快 reset 的額度先用（避免放到過期）
    colab_weekly_budget_hours: float = 0.0  # Colab 自訂週預算上限；0=不設（剩餘未知）


@dataclass
class Config:
    workspace: str = "~/.gpu-mcp"    # job 狀態、checkpoint、log 的真相來源目錄
    backend_order: list[str] = field(default_factory=lambda: ["kaggle", "colab", "modal", "lightning", "local"])  # 全自動鏈（Colab 用官方 CLI）
    kaggle: KaggleConfig = field(default_factory=KaggleConfig)
    modal: ModalConfig = field(default_factory=ModalConfig)
    lightning: LightningConfig = field(default_factory=LightningConfig)
    colab: ColabConfig = field(default_factory=ColabConfig)
    local: LocalConfig = field(default_factory=LocalConfig)
    failover: FailoverConfig = field(default_factory=FailoverConfig)
    quota: QuotaConfig = field(default_factory=QuotaConfig)

    @property
    def workspace_path(self) -> Path:
        return Path(os.path.expandvars(self.workspace)).expanduser()


def _apply(dc, data: dict):
    for k, v in (data or {}).items():
        if hasattr(dc, k):
            setattr(dc, k, v)
    return dc


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    p = Path(path).expanduser() if path else Path(
        os.environ.get("GPU_MCP_CONFIG", "~/.gpu-mcp/config.yaml")).expanduser()
    if p.exists():
        if yaml is None:
            raise RuntimeError("設定檔存在但未安裝 pyyaml：pip install pyyaml")
        data = yaml.safe_load(p.read_text()) or {}
        for key in ("workspace", "backend_order"):
            if key in data:
                setattr(cfg, key, data[key])
        _apply(cfg.kaggle, data.get("kaggle"))
        _apply(cfg.modal, data.get("modal"))
        _apply(cfg.lightning, data.get("lightning"))
        _apply(cfg.colab, data.get("colab"))
        _apply(cfg.local, data.get("local"))
        _apply(cfg.failover, data.get("failover"))
        _apply(cfg.quota, data.get("quota"))
    if os.environ.get("GPU_MCP_WORKSPACE"):
        cfg.workspace = os.environ["GPU_MCP_WORKSPACE"]
    return cfg
