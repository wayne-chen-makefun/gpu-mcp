"""Orchestrator：job 狀態機 + 額度感知排程 + 自動切換。

排程（主動層）：提交前查各後端額度（quota.QuotaProvider），剩餘不足
預估時長+安全邊際的後端跳過；快 reset 的額度先用。查不到額度
（unknown/剩餘未知）不跳過，靠下面的反應式切換兜底。

切換規則（反應式兜底）：
- 後端回報 quota_exhausted / session_dead → 同步 checkpoint 回本地，
  依優先序找下一個可用後端，帶最新 checkpoint 以 --resume-from 重新提交。
- 一般 error → 同後端重試 retry_same_backend_on_error 次，之後切換。
- heartbeat 逾時（progress.json 太久沒更新且後端仍稱 running）→ 視為
  session_dead 切換（Colab 免費層被回收、Kaggle 卡死等）。
- 超過 max_attempts 或無可用後端 → failed，保留 checkpoint 可手動 resume_job。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .backends.base import Backend, SubmitContext
from .backends.kaggle import QuotaExhausted
from .config import Config
from .models import TERMINAL, Attempt, BackendOutcome, Job, JobState
from .quota import QuotaProvider, QuotaSnapshot
from .store import JobStore


class Orchestrator:
    def __init__(self, cfg: Config, store: JobStore, backends: dict[str, Backend],
                 quota_providers: dict[str, QuotaProvider] | None = None):
        self.cfg = cfg
        self.store = store
        self.backends = backends
        self.quota_providers = quota_providers or {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- 額度 ---
    def get_quota(self, force: bool = False) -> list[QuotaSnapshot]:
        """各後端額度快照（依 cfg.backend_order 排序，其餘補在後面）。"""
        names = [n for n in self.cfg.backend_order if n in self.quota_providers]
        names += [n for n in self.quota_providers if n not in names]
        out = []
        for name in names:
            try:
                out.append(self.quota_providers[name].get_quota(force=force))
            except Exception as e:
                out.append(QuotaSnapshot(name, "unknown",
                                         detail=f"額度查詢錯誤: {e}"))
        return out

    def _quota_of(self, name: str) -> QuotaSnapshot | None:
        provider = self.quota_providers.get(name)
        if provider is None or not self.cfg.quota.enabled:
            return None
        try:
            return provider.get_quota()
        except Exception:
            return None

    # --- 提交 ---
    def submit_training(self, script_path: str, name: str = "",
                        args: list[str] | None = None, require_gpu: bool = True,
                        backend_order: list[str] | None = None,
                        estimated_hours: float | None = None,
                        resume_from: str | None = None) -> Job:
        job = Job(script_path=script_path, name=name or script_path,
                  args=args or [], require_gpu=require_gpu,
                  backend_order=backend_order or list(self.cfg.backend_order),
                  estimated_hours=(estimated_hours if estimated_hours is not None
                                   else self.cfg.quota.default_estimated_hours))
        self.store.save(job)
        if resume_from:
            import shutil
            src = Path(resume_from).expanduser()
            if src.exists():
                shutil.copy(src, self.store.checkpoint_dir(job.id) / src.name)
        self._dispatch(job)
        return job

    def _ranked_backends(self, job: Job, exclude: set[str]) -> tuple[list[str], list[str]]:
        """額度感知排序：回 (可派送後端依序, 跳過原因清單)。

        - available()=False 或在 exclude 內 → 不列入。
        - 剩餘額度已知且 < 預估時長+安全邊際 → 跳過（附原因含 reset 時間）。
        - 剩餘未知（Colab 未設預算/Modal/Lightning 查不到）→ 不跳過，
          靠反應式切換兜底。
        - sort_by_reset：有 reset 時間的額度快到期先用；未知者次之
          （維持原優先序）；無限制（local）最後。
        """
        needed = job.estimated_hours + self.cfg.quota.safety_margin_hours
        candidates: list[tuple[int, float, int, str]] = []
        skipped: list[str] = []
        for idx, name in enumerate(job.backend_order):
            if name in exclude or name not in self.backends:
                continue
            ok, why = self.backends[name].available()
            if not ok:
                skipped.append(f"{name}: {why}")
                continue
            if job.require_gpu and self.backends[name].has_gpu() is False:
                skipped.append(f"{name}: 實測無 GPU（require_gpu 不靜默跑 CPU）")
                continue
            snap = self._quota_of(name)
            if snap is not None and snap.sufficient(needed) is False:
                reset = (f"，reset {snap.to_dict()['reset_at_iso']}"
                         if snap.reset_at else "")
                skipped.append(
                    f"{name}: 剩餘 {snap.remaining_hours:.2f}h < 預估 "
                    f"{job.estimated_hours:.2f}h+邊際 "
                    f"{self.cfg.quota.safety_margin_hours:.2f}h"
                    f"（{snap.source}{reset}）")
                continue
            if not self.cfg.quota.sort_by_reset or snap is None:
                candidates.append((0, 0.0, idx, name))
            elif snap.reset_at is not None:
                candidates.append((0, snap.reset_at, idx, name))
            elif snap.remaining_hours is not None or snap.source != "official":
                candidates.append((1, 0.0, idx, name))   # 剩餘未知/估算
            else:
                candidates.append((2, 0.0, idx, name))   # 無限制（local）
        candidates.sort()
        return [c[3] for c in candidates], skipped

    def _next_backend(self, job: Job, exclude: set[str]) -> str | None:
        ranked, _ = self._ranked_backends(job, exclude)
        return ranked[0] if ranked else None

    def _dispatch(self, job: Job, exclude: set[str] | None = None) -> bool:
        """把 job 提交到優先序中下一個可用後端。成功回 True。"""
        if len(job.attempts) >= self.cfg.failover.max_attempts:
            job.state = JobState.FAILED
            job.last_error = f"超過最大嘗試次數 {self.cfg.failover.max_attempts}"
            self.store.save(job)
            return False
        ranked, skipped = self._ranked_backends(job, exclude or set())
        name = ranked[0] if ranked else None
        if name is None:
            job.state = JobState.FAILED
            job.last_error = "無可用後端（額度不足/未設定/忙碌）" + (
                "；" + "；".join(skipped) if skipped else "")
            self.store.save(job)
            return False
        backend = self.backends[name]
        resume = self.store.latest_checkpoint(job)
        ctx = SubmitContext(checkpoint_dir=self.store.checkpoint_dir(job.id),
                            resume_from=resume,
                            job_dir=self.store.job_dir(job.id))
        attempt = Attempt(backend=name,
                          resumed_from_checkpoint=str(resume) if resume else "")
        job.attempts.append(attempt)
        try:
            attempt.handle = backend.submit(job, ctx)
        except QuotaExhausted as e:
            attempt.outcome = BackendOutcome.QUOTA_EXHAUSTED.value
            attempt.message = str(e)[-500:]
            attempt.ended_at = time.time()
            self.store.save(job)
            return self._dispatch(job, exclude=(exclude or set()) | {name})
        except Exception as e:
            attempt.outcome = BackendOutcome.ERROR.value
            attempt.message = str(e)[-500:]
            attempt.ended_at = time.time()
            job.last_error = attempt.message
            self.store.save(job)
            return self._dispatch(job, exclude=(exclude or set()) | {name})
        job.state = (JobState.WAITING_MANUAL if not backend.fully_automated
                     else JobState.RUNNING)
        self.store.save(job)
        return True

    # --- 輪詢與切換 ---
    def tick(self, job: Job) -> Job:
        """推進一個 job 的狀態；供背景迴圈與測試呼叫。"""
        if job.state in TERMINAL or not job.current_attempt:
            return job
        attempt = job.current_attempt
        backend = self.backends[attempt.backend]
        result = backend.poll(job, attempt.handle)

        # heartbeat 逾時 → session 死亡（waiting_manual 尚未開始跑，不算）
        if result.outcome == BackendOutcome.RUNNING:
            prog = self.store.progress(job.id)
            started = attempt.started_at
            last_beat = prog["_mtime"] if prog else started
            if time.time() - last_beat > self.cfg.failover.heartbeat_timeout_seconds \
                    and time.time() - started > self.cfg.failover.heartbeat_timeout_seconds:
                result.outcome = BackendOutcome.SESSION_DEAD
                result.message = "heartbeat 逾時，判定 session 死亡"

        if result.outcome == BackendOutcome.RUNNING:
            job.state = JobState.RUNNING
            self.store.save(job)
            return job
        if result.outcome == BackendOutcome.WAITING_MANUAL:
            job.state = JobState.WAITING_MANUAL
            job.last_error = result.message
            self.store.save(job)
            return job

        # attempt 結束：先同步產出回本地，再決定去向
        attempt.outcome = result.outcome.value
        attempt.message = result.message
        attempt.ended_at = time.time()
        try:
            backend.fetch_outputs(job, attempt.handle)
        except Exception as e:
            job.last_error = f"fetch_outputs 失敗: {e}"
        if attempt.backend == "kaggle":
            self.store.record_usage(
                "kaggle", max(0.0, (attempt.ended_at - attempt.started_at) / 3600))

        # GPU 探針判定：require_gpu 但 worker 實測無 GPU 時，
        # 即使訓練「成功」跑完也不算完成——判定 gpu_unavailable 並切換。
        probe_path = self.store.job_dir(job.id) / "gpu_probe.json"
        if probe_path.exists():
            try:
                attempt.gpu_probe = json.loads(probe_path.read_text())
            except Exception:
                attempt.gpu_probe = {}
        if job.require_gpu and attempt.gpu_probe and \
                not attempt.gpu_probe.get("gpu_available"):
            result.outcome = BackendOutcome.GPU_UNAVAILABLE
            hint = ("；Kaggle 未電話驗證帳號會靜默降 CPU，請至 "
                    "kaggle.com → Settings → Phone Verification 驗證"
                    if attempt.backend == "kaggle" else "")
            result.message = (f"{attempt.backend} worker 實測無 GPU"
                              f"（probe: {attempt.gpu_probe}）{hint}")
            attempt.outcome = result.outcome.value
            attempt.message = result.message

        if result.outcome == BackendOutcome.COMPLETED:
            job.state = JobState.COMPLETED
            self.store.save(job)
            return job

        # 需要切換 / 重試
        job.last_error = result.message
        self.store.save(job)
        if result.outcome == BackendOutcome.ERROR:
            same = [a for a in job.attempts if a.backend == attempt.backend
                    and a.outcome == BackendOutcome.ERROR.value]
            if len(same) <= self.cfg.failover.retry_same_backend_on_error:
                return job if self._dispatch(job) else job
        # 切換時排除剛失敗的後端（額度耗盡/死亡/重試用盡皆然），
        # 其餘依優先序挑選（可回到先前用過的後端）
        # 額度耗盡的後端本 job 內不再回頭（配額不會立刻重置）；
        # session_dead/error 則只排除剛失敗者，可回到先前後端
        exclude = {attempt.backend} | {
            a.backend for a in job.attempts
            if a.outcome in (BackendOutcome.QUOTA_EXHAUSTED.value,
                             BackendOutcome.GPU_UNAVAILABLE.value)}
        self._dispatch(job, exclude=exclude)
        return job

    def tick_all(self) -> None:
        for job in self.store.list_jobs():
            if job.state not in TERMINAL:
                try:
                    self.tick(job)
                except Exception as e:  # 單一 job 錯誤不拖垮迴圈
                    job.last_error = f"tick error: {e}"
                    self.store.save(job)

    # --- 控制 ---
    def cancel_job(self, job_id: str) -> Job | None:
        job = self.store.load(job_id)
        if not job or job.state in TERMINAL:
            return job
        if job.current_attempt:
            self.backends[job.current_attempt.backend].cancel(
                job, job.current_attempt.handle)
            job.current_attempt.outcome = "cancelled"
            job.current_attempt.ended_at = time.time()
        job.state = JobState.CANCELLED
        self.store.save(job)
        return job

    def resume_job(self, job_id: str) -> Job | None:
        """手動續訓：failed/cancelled 的 job 帶最新 checkpoint 重新派送。"""
        job = self.store.load(job_id)
        if not job or job.state == JobState.COMPLETED:
            return job
        job.state = JobState.QUEUED
        self.store.save(job)
        self._dispatch(job)
        return job

    # --- 背景輪詢 ---
    def start_background(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        def loop():
            while not self._stop.wait(self.cfg.failover.poll_interval_seconds):
                self.tick_all()
        self._thread = threading.Thread(target=loop, daemon=True, name="gpu-mcp-poll")
        self._thread.start()

    def stop_background(self) -> None:
        self._stop.set()
