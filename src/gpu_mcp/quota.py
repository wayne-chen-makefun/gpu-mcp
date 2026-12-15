"""額度查詢（QuotaProvider）與本地記帳（quota ledger）。

回答「不知道餘額怎麼切換」：切換分兩層——
1. 主動層（本模組）：提交前先查各後端剩餘額度，剩餘不足以跑完
   預估時長的後端直接跳過；有 reset 時間的額度快到期先用。
2. 反應式兜底（orchestrator）：查不到額度的後端（Colab 官方配額未公布、
   Modal/Lightning API 連不到）不跳過，靠 quota_exhausted / session_dead /
   heartbeat 逾時偵測後切換續訓。

各後端額度可查性（2026-12 實測）：
- Kaggle：官方 `kaggle quota --format json` 可查 GPU used/remaining/total/
  refreshAt → source="official"。
- Colab：無配額查詢 API，官方配額動態未公布 → 本地記帳每個 session 的
  開/關時間估算已用時數，source="estimated"；使用者可在 config 設
  colab_weekly_budget_hours 當作自訂預算上限，remaining = 預算 - 已用估算，
  未設則 remaining=None（不主動跳過，靠反應式兜底）。
- Modal / Lightning：嘗試官方 API 查 credit；無憑證或連不到（例如 VM
  proxy 擋）→ source="unknown" 並附原因，絕不假裝有數字。
- Local：無額度限制，remaining=None、source="official"。
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


@dataclass
class QuotaSnapshot:
    backend: str
    source: str                      # official | estimated | unknown
    remaining_hours: float | None = None   # None = 不知道/無限制（看 detail）
    used_hours: float | None = None
    total_hours: float | None = None
    reset_at: float | None = None    # epoch 秒；None = 不知道/不 reset
    detail: str = ""
    checked_at: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reset_at_iso"] = (
            datetime.fromtimestamp(self.reset_at, tz=timezone.utc).isoformat()
            if self.reset_at else None)
        return d

    def sufficient(self, needed_hours: float) -> bool | None:
        """剩餘是否夠跑 needed_hours；不知道回 None（不跳過，靠兜底）。"""
        if self.remaining_hours is None:
            return None
        return self.remaining_hours >= needed_hours


# ---------------------------------------------------------------- ledger
class QuotaLedger:
    """本地記帳：記錄每個雲端 session 的開/關時間，估算已用時數。

    檔案 quota-ledger.json 在 workspace 根目錄。ColabBackend 開 session 時
    record_open、stop/cancel 時 record_close；未關閉的 session 以「現在」
    計算已用時間。注意：記帳功能上線前已在跑的 session 不在帳內。
    """

    def __init__(self, workspace: Path):
        self.path = Path(workspace) / "quota-ledger.json"
        self._lock = threading.Lock()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except Exception:
                return {"sessions": []}
        return {"sessions": []}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)

    def record_open(self, backend: str, session: str, gpu: str = "",
                    job_id: str = "", now: float | None = None) -> None:
        with self._lock:
            data = self._load()
            # 同名 session 重開（重試）先關掉舊紀錄避免重複計
            for s in data["sessions"]:
                if s["backend"] == backend and s["session"] == session \
                        and s.get("closed_at") is None:
                    s["closed_at"] = now or time.time()
            data["sessions"].append({
                "backend": backend, "session": session, "gpu": gpu,
                "job_id": job_id, "opened_at": now or time.time(),
                "closed_at": None})
            self._save(data)

    def record_close(self, backend: str, session: str,
                     now: float | None = None) -> None:
        with self._lock:
            data = self._load()
            for s in reversed(data["sessions"]):
                if s["backend"] == backend and s["session"] == session \
                        and s.get("closed_at") is None:
                    s["closed_at"] = now or time.time()
                    break
            self._save(data)

    def used_hours(self, backend: str, window_seconds: float = 7 * 86400,
                   now: float | None = None) -> float:
        """最近 window 內該後端 session 總時數（含未關閉者計到現在）。"""
        now = now or time.time()
        since = now - window_seconds
        total = 0.0
        for s in self._load()["sessions"]:
            if s["backend"] != backend:
                continue
            start = max(s["opened_at"], since)
            end = s.get("closed_at") or now
            if end > start:
                total += (end - start) / 3600
        return total

    def open_sessions(self, backend: str) -> list[dict]:
        return [s for s in self._load()["sessions"]
                if s["backend"] == backend and s.get("closed_at") is None]


# ---------------------------------------------------------------- providers
class QuotaProvider:
    name = "base"

    def __init__(self, cache_ttl_seconds: float = 300.0):
        self.cache_ttl = cache_ttl_seconds
        self._cache: QuotaSnapshot | None = None

    def get_quota(self, force: bool = False) -> QuotaSnapshot:
        if not force and self._cache and \
                time.time() - self._cache.checked_at < self.cache_ttl:
            return self._cache
        snap = self._fetch()
        snap.checked_at = time.time()
        self._cache = snap
        return snap

    def _fetch(self) -> QuotaSnapshot:
        raise NotImplementedError


def _parse_hours(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"\s*([\d.]+)\s*h?", str(v))
    return float(m.group(1)) if m else None


def _parse_reset(v) -> float | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(
            str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def parse_kaggle_quota(stdout: str) -> QuotaSnapshot | None:
    """解析 `kaggle quota` 輸出（JSON 優先，退回表格文字）。"""
    stdout = stdout.strip()
    if not stdout:
        return None
    try:
        rows = json.loads(stdout)
        for row in rows:
            if str(row.get("resource", "")).upper() == "GPU":
                return QuotaSnapshot(
                    backend="kaggle", source="official",
                    remaining_hours=_parse_hours(row.get("remaining")),
                    used_hours=_parse_hours(row.get("used")),
                    total_hours=_parse_hours(row.get("total")),
                    reset_at=_parse_reset(row.get("refreshAt")),
                    detail="kaggle quota 官方查詢")
    except (json.JSONDecodeError, AttributeError):
        pass
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper() == "GPU":
            return QuotaSnapshot(
                backend="kaggle", source="official",
                used_hours=_parse_hours(parts[1]),
                remaining_hours=_parse_hours(parts[2]),
                total_hours=_parse_hours(parts[3]),
                reset_at=_parse_reset(parts[4]),
                detail="kaggle quota 官方查詢（文字表格）")
    return None


class KaggleQuotaProvider(QuotaProvider):
    name = "kaggle"

    def __init__(self, cli_runner: Callable[[], tuple[int, str, str]] | None = None,
                 cache_ttl_seconds: float = 300.0):
        super().__init__(cache_ttl_seconds)
        self._runner = cli_runner or self._default_runner

    @staticmethod
    def _default_runner() -> tuple[int, str, str]:
        import shutil
        import sys
        exe = shutil.which("kaggle")
        cmd = [exe] if exe else [sys.executable, "-m", "kaggle"]
        r = subprocess.run(cmd + ["quota", "--format", "json"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout, r.stderr

    def _fetch(self) -> QuotaSnapshot:
        try:
            rc, out, err = self._runner()
        except Exception as e:
            return QuotaSnapshot("kaggle", "unknown",
                                 detail=f"kaggle quota 查詢失敗: {e}")
        snap = parse_kaggle_quota(out) if rc == 0 else None
        if snap is None:
            return QuotaSnapshot(
                "kaggle", "unknown",
                detail=f"kaggle quota 無法解析（rc={rc}）: {(err or out)[-200:]}")
        return snap


class ColabQuotaProvider(QuotaProvider):
    name = "colab"

    def __init__(self, ledger: QuotaLedger,
                 weekly_budget_hours: float = 0.0,
                 cache_ttl_seconds: float = 60.0):
        super().__init__(cache_ttl_seconds)
        self.ledger = ledger
        self.weekly_budget_hours = weekly_budget_hours

    def _fetch(self) -> QuotaSnapshot:
        used = self.ledger.used_hours("colab")
        open_n = len(self.ledger.open_sessions("colab"))
        if self.weekly_budget_hours > 0:
            return QuotaSnapshot(
                "colab", "estimated",
                remaining_hours=max(0.0, self.weekly_budget_hours - used),
                used_hours=round(used, 3),
                total_hours=self.weekly_budget_hours,
                detail=(f"本地記帳估算（近 7 天 session 時數，進行中 {open_n} 個）；"
                        f"預算上限為使用者自訂 {self.weekly_budget_hours}h/週，"
                        "官方配額未公布、實際被擋時機可能不同"))
        return QuotaSnapshot(
            "colab", "estimated", remaining_hours=None,
            used_hours=round(used, 3),
            detail=(f"本地記帳估算已用（近 7 天，進行中 {open_n} 個 session）；"
                    "官方配額動態未公布、無查詢 API，剩餘未知，"
                    "靠反應式切換兜底；可在 config 設 "
                    "quota.colab_weekly_budget_hours 自訂預算上限"))


class UnknownQuotaProvider(QuotaProvider):
    """Modal / Lightning：嘗試官方 API 查 credit，查不到誠實回 unknown。"""

    def __init__(self, name: str,
                 probe: Callable[[], QuotaSnapshot] | None = None,
                 cache_ttl_seconds: float = 300.0):
        super().__init__(cache_ttl_seconds)
        self.name = name
        self._probe = probe

    def _fetch(self) -> QuotaSnapshot:
        if self._probe is None:
            return QuotaSnapshot(self.name, "unknown",
                                 detail="未設定額度查詢")
        try:
            return self._probe()
        except Exception as e:
            return QuotaSnapshot(self.name, "unknown",
                                 detail=f"官方 API 查詢失敗: {str(e)[-200:]}")


def _modal_probe() -> QuotaSnapshot:
    import os
    if not (os.environ.get("MODAL_TOKEN_ID")
            or Path("~/.modal.toml").expanduser().exists()):
        return QuotaSnapshot("modal", "unknown",
                             detail="缺 Modal 憑證（modal setup 或 "
                                    "MODAL_TOKEN_ID/SECRET），無法查 credit")
    # Modal 無公開的 credit 餘額查詢 CLI/API（2026-12 查證）；嘗試連 API
    # 確認可達性，連不到就誠實回 unknown，不編造餘額。
    r = subprocess.run(["modal", "profile", "current"],
                       capture_output=True, text=True, timeout=20)
    if r.returncode != 0:
        return QuotaSnapshot(
            "modal", "unknown",
            detail=f"Modal API 連不到或憑證無效: {(r.stderr or r.stdout)[-200:]}")
    return QuotaSnapshot(
        "modal", "unknown",
        detail="Modal 無公開 credit 餘額查詢 API；Starter $30/月 credit，"
               "實際餘額以 modal.com 帳單頁為準，靠反應式切換兜底")


def _lightning_probe(teamspace: str = "") -> QuotaSnapshot:
    import os
    if not (os.environ.get("LIGHTNING_API_KEY")
            or Path("~/.lightning").expanduser().exists()):
        return QuotaSnapshot("lightning", "unknown",
                             detail="缺 Lightning 憑證（lightning login 或 "
                                    "LIGHTNING_API_KEY），無法查 credit")
    if not teamspace:
        return QuotaSnapshot("lightning", "unknown",
                             detail="config 未填 lightning.teamspace，無法查 credit")
    # 嘗試用 SDK 讀 teamspace credits；連不到/無此欄位就回 unknown。
    code = (
        "from lightning_sdk import Teamspace\n"
        f"ts = Teamspace(name={teamspace.split('/')[-1]!r})\n"
        "credits = getattr(ts, 'credits', None)\n"
        "print(credits if credits is not None else 'NO_CREDIT_FIELD')\n")
    import sys
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=25)
    out = (r.stdout or "").strip()
    if r.returncode != 0:
        return QuotaSnapshot(
            "lightning", "unknown",
            detail=f"Lightning API 連不到或查詢失敗: {(r.stderr or out)[-200:]}")
    if out == "NO_CREDIT_FIELD" or not out:
        return QuotaSnapshot(
            "lightning", "unknown",
            detail="lightning-sdk 未提供 credit 餘額欄位；實際餘額以 "
                   "lightning.ai 帳號頁為準，靠反應式切換兜底")
    try:
        credits = float(out)
    except ValueError:
        return QuotaSnapshot("lightning", "unknown",
                             detail=f"credit 回應無法解析: {out[:100]}")
    # T4 約 $0.55/hr 換算時數（估算，標示 estimated）
    return QuotaSnapshot(
        "lightning", "estimated", remaining_hours=round(credits / 0.55, 2),
        detail=f"官方 credit ${credits} 以 T4 $0.55/hr 換算估算時數")


class LocalQuotaProvider(QuotaProvider):
    name = "local"

    def _fetch(self) -> QuotaSnapshot:
        return QuotaSnapshot("local", "official", remaining_hours=None,
                             detail="本機無額度限制")


def build_quota_providers(cfg, store) -> dict[str, QuotaProvider]:
    """依 config/store 組預設 providers（server 用；測試可自行注入 fake）。"""
    ttl = cfg.quota.cache_ttl_seconds
    return {
        "kaggle": KaggleQuotaProvider(cache_ttl_seconds=ttl),
        "colab": ColabQuotaProvider(
            store.quota_ledger(),
            weekly_budget_hours=cfg.quota.colab_weekly_budget_hours),
        "modal": UnknownQuotaProvider("modal", probe=_modal_probe,
                                      cache_ttl_seconds=ttl),
        "lightning": UnknownQuotaProvider(
            "lightning",
            probe=lambda: _lightning_probe(cfg.lightning.teamspace),
            cache_ttl_seconds=ttl),
        "local": LocalQuotaProvider(cache_ttl_seconds=ttl),
    }
