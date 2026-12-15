"""MCP server（stdio transport，官方 mcp SDK；相容 1.x FastMCP / 2.x MCPServer）。

工具：
  submit_training / get_status / get_logs / list_backends / get_quota /
  cancel_job / resume_job
"""
from __future__ import annotations

import json
from pathlib import Path

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .backends import (ColabBackend, KaggleBackend, LightningBackend,
                       LocalBackend, ModalBackend)
from .config import Config, load_config
from .orchestrator import Orchestrator
from .quota import build_quota_providers
from .store import JobStore


def build_orchestrator(cfg: Config) -> Orchestrator:
    store = JobStore(cfg.workspace_path)
    backends = {
        "kaggle": KaggleBackend(store, cfg.kaggle),
        "modal": ModalBackend(store, cfg.modal),
        "lightning": LightningBackend(store, cfg.lightning),
        "colab": ColabBackend(store, cfg.colab),
        "local": LocalBackend(store, cfg.local),
    }
    return Orchestrator(cfg, store, backends,
                        quota_providers=build_quota_providers(cfg, store))


def job_summary(orch: Orchestrator, job) -> dict:
    prog = orch.store.progress(job.id)
    ckpt = orch.store.latest_checkpoint(job)
    return {
        "job_id": job.id, "name": job.name, "state": job.state.value,
        "script": job.script_path, "require_gpu": job.require_gpu,
        "backend_order": job.backend_order,
        "current_backend": job.current_attempt.backend if job.current_attempt else None,
        "attempts": [{"backend": a.backend, "handle": a.handle,
                      "outcome": a.outcome, "message": a.message[-300:],
                      "resumed_from": a.resumed_from_checkpoint}
                     for a in job.attempts],
        "progress": {k: v for k, v in (prog or {}).items() if not k.startswith("_")},
        "latest_checkpoint": str(ckpt) if ckpt else None,
        "last_error": job.last_error,
    }


def create_server(cfg: Config | None = None):
    cfg = cfg or load_config()
    orch = build_orchestrator(cfg)
    mcp = _Server("gpu-mcp")

    @mcp.tool()
    def submit_training(script_path: str, name: str = "",
                        args: list[str] | None = None,
                        require_gpu: bool = True,
                        backend_order: list[str] | None = None,
                        estimated_hours: float | None = None,
                        resume_from: str | None = None) -> str:
        """提交訓練任務。script_path 為本機訓練腳本路徑，須遵守 checkpoint 約定
        （--checkpoint-dir / --resume-from / progress.json heartbeat，見 README）。
        後端依 backend_order（預設全自動鏈 kaggle→colab（官方 CLI）→modal→lightning→local）派送；
        提交前先查額度，剩餘不足 estimated_hours（預估訓練時長）+安全邊際的
        後端跳過、快 reset 的額度先用；查不到額度的後端靠額度耗盡/session
        中斷時自動切換並從 checkpoint 繼續（反應式兜底）。"""
        if not Path(script_path).expanduser().exists():
            return json.dumps({"error": f"script not found: {script_path}"})
        job = orch.submit_training(str(Path(script_path).expanduser()), name,
                                   args, require_gpu, backend_order,
                                   estimated_hours=estimated_hours, resume_from=resume_from)
        return json.dumps(job_summary(orch, job), ensure_ascii=False)

    @mcp.tool()
    def get_status(job_id: str = "") -> str:
        """查詢 job 狀態（留空列出全部）。會即時 poll 後端並推進切換邏輯。"""
        if job_id:
            job = orch.store.load(job_id)
            if not job:
                return json.dumps({"error": f"job not found: {job_id}"})
            orch.tick(job)
            return json.dumps(job_summary(orch, orch.store.load(job_id)),
                              ensure_ascii=False)
        orch.tick_all()
        return json.dumps([job_summary(orch, j) for j in orch.store.list_jobs()],
                          ensure_ascii=False)

    @mcp.tool()
    def get_logs(job_id: str, tail: int = 100) -> str:
        """取得 job 目前 attempt 的 log 尾段。"""
        job = orch.store.load(job_id)
        if not job or not job.current_attempt:
            return f"job not found or no attempt: {job_id}"
        a = job.current_attempt
        return orch.backends[a.backend].logs(job, a.handle, tail)

    @mcp.tool()
    def list_backends() -> str:
        """列出各後端可用狀態與配額資訊。"""
        quota = {s.backend: s.to_dict() for s in orch.get_quota()}
        out = []
        for name, backend in orch.backends.items():
            ok, why = backend.available()
            out.append({"backend": name, "available": ok, "detail": why,
                        **backend.quota_info(),
                        "quota": quota.get(name)})
        return json.dumps(out, ensure_ascii=False)

    @mcp.tool()
    def get_quota(force: bool = False) -> str:
        """查各後端剩餘 GPU 額度與 reset 時間。

        source=official 為官方查詢（Kaggle `kaggle quota`）；estimated 為
        本地記帳估算（Colab 無額度 API，依 session 開/關時間估算已用）；
        unknown 為查不到（Modal/Lightning 無憑證、API 連不到或無公開
        餘額 API），detail 附原因。remaining_hours=null 表示剩餘未知或
        無限制（local）。排程提交前會用這份額度跳過剩餘不足的後端。"""
        return json.dumps([s.to_dict() for s in orch.get_quota(force=force)],
                          ensure_ascii=False)

    @mcp.tool()
    def cancel_job(job_id: str) -> str:
        """取消 job。注意：Kaggle API 無取消 kernel 命令，遠端可能跑到結束
        並消耗配額；本機後端會真的終止 process。"""
        job = orch.cancel_job(job_id)
        if not job:
            return json.dumps({"error": f"job not found: {job_id}"})
        return json.dumps(job_summary(orch, job), ensure_ascii=False)

    @mcp.tool()
    def resume_job(job_id: str) -> str:
        """手動續訓 failed/cancelled 的 job，帶最新 checkpoint 重新派送。"""
        job = orch.resume_job(job_id)
        if not job:
            return json.dumps({"error": f"job not found: {job_id}"})
        return json.dumps(job_summary(orch, job), ensure_ascii=False)

    orch.start_background()
    return mcp


def main() -> None:
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
