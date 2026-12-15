"""狀態機與自動切換邏輯測試（mock 後端）。"""
import json
import time
from pathlib import Path

import pytest

from gpu_mcp.backends.base import Backend, PollResult
from gpu_mcp.config import Config
from gpu_mcp.models import BackendOutcome, JobState
from gpu_mcp.orchestrator import Orchestrator
from gpu_mcp.store import JobStore


class FakeBackend(Backend):
    """依 script 佇列回報 poll 結果；submit 時記錄 resume checkpoint。"""

    def __init__(self, store, name, outcomes, avail=True):
        super().__init__(store)
        self.name = name
        self.outcomes = list(outcomes)
        self.avail = avail
        self.submits = []

    def available(self):
        return self.avail, "ok" if self.avail else "unavailable"

    def submit(self, job, ctx):
        self.submits.append(ctx.resume_from)
        return f"{self.name}-handle"

    def poll(self, job, handle):
        outcome = self.outcomes.pop(0) if self.outcomes else BackendOutcome.RUNNING
        return PollResult(outcome, f"{self.name}: {outcome.value}")

    def fetch_outputs(self, job, handle):
        # 模擬遠端同步回一個 checkpoint
        d = self.store.checkpoint_dir(job.id)
        (d / "checkpoint.json").write_text(json.dumps({"epoch": 5}))


@pytest.fixture
def setup(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    cfg.failover.heartbeat_timeout_seconds = 60
    store = JobStore(tmp_path)
    script = tmp_path / "train.py"
    script.write_text("# dummy")
    return cfg, store, str(script)


def make_orch(cfg, store, backends):
    return Orchestrator(cfg, store, backends)


def test_quota_exhausted_failover_with_resume(setup):
    cfg, store, script = setup
    kaggle = FakeBackend(store, "kaggle", [BackendOutcome.QUOTA_EXHAUSTED])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = make_orch(cfg, store, {"kaggle": kaggle, "local": local})

    job = orch.submit_training(script, backend_order=["kaggle", "local"])
    assert job.state == JobState.RUNNING
    assert kaggle.submits == [None]  # 第一次從頭

    orch.tick(job)  # kaggle 額度耗盡 → 切 local，帶 checkpoint resume
    job = store.load(job.id)
    assert job.attempts[0].outcome == "quota_exhausted"
    assert job.current_attempt.backend == "local"
    assert local.submits[0] is not None
    assert Path(local.submits[0]).name == "checkpoint.json"
    assert job.current_attempt.resumed_from_checkpoint.endswith("checkpoint.json")

    orch.tick(job)
    assert store.load(job.id).state == JobState.COMPLETED


def test_session_dead_failover(setup):
    cfg, store, script = setup
    colab = FakeBackend(store, "colab", [BackendOutcome.SESSION_DEAD])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = make_orch(cfg, store, {"colab": colab, "local": local})
    job = orch.submit_training(script, backend_order=["colab", "local"])
    assert job.state == JobState.RUNNING  # Colab 官方 CLI 全自動，不進 waiting_manual
    orch.tick(job)
    assert store.load(job.id).current_attempt.backend == "local"


def test_error_retries_same_backend_then_failover(setup):
    cfg, store, script = setup
    cfg.failover.retry_same_backend_on_error = 1
    kaggle = FakeBackend(store, "kaggle",
                         [BackendOutcome.ERROR, BackendOutcome.ERROR])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = make_orch(cfg, store, {"kaggle": kaggle, "local": local})
    job = orch.submit_training(script, backend_order=["kaggle", "local"])
    orch.tick(job)  # 第一次 error → 同後端重試
    assert store.load(job.id).current_attempt.backend == "kaggle"
    orch.tick(store.load(job.id))  # 第二次 error → 切換
    assert store.load(job.id).current_attempt.backend == "local"


def test_heartbeat_timeout_is_session_dead(setup):
    cfg, store, script = setup
    kaggle = FakeBackend(store, "kaggle", [BackendOutcome.RUNNING])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = make_orch(cfg, store, {"kaggle": kaggle, "local": local})
    job = orch.submit_training(script, backend_order=["kaggle", "local"])
    # 把 attempt 開始時間與 heartbeat 都推到逾時之前
    job.current_attempt.started_at = time.time() - 3600
    store.save(job)
    orch.tick(store.load(job.id))
    job = store.load(job.id)
    assert job.attempts[0].outcome == "session_dead"
    assert job.current_attempt.backend == "local"


def test_no_available_backend_fails(setup):
    cfg, store, script = setup
    kaggle = FakeBackend(store, "kaggle", [], avail=False)
    orch = make_orch(cfg, store, {"kaggle": kaggle})
    job = orch.submit_training(script, backend_order=["kaggle"])
    assert job.state == JobState.FAILED
    assert "無可用後端" in job.last_error


def test_max_attempts_cap(setup):
    cfg, store, script = setup
    cfg.failover.max_attempts = 2
    cfg.failover.retry_same_backend_on_error = 99
    flaky = FakeBackend(store, "local", [BackendOutcome.ERROR] * 10)
    orch = make_orch(cfg, store, {"local": flaky})
    job = orch.submit_training(script, backend_order=["local"])
    for _ in range(5):
        orch.tick(store.load(job.id))
    job = store.load(job.id)
    assert job.state == JobState.FAILED
    assert len(job.attempts) == 2


def test_cancel_and_resume(setup):
    cfg, store, script = setup
    local = FakeBackend(store, "local",
                        [BackendOutcome.RUNNING, BackendOutcome.COMPLETED])
    orch = make_orch(cfg, store, {"local": local})
    job = orch.submit_training(script, backend_order=["local"])
    orch.cancel_job(job.id)
    assert store.load(job.id).state == JobState.CANCELLED
    orch.resume_job(job.id)
    assert store.load(job.id).state == JobState.RUNNING
    orch.tick(store.load(job.id))  # RUNNING
    orch.tick(store.load(job.id))  # COMPLETED
    assert store.load(job.id).state == JobState.COMPLETED
