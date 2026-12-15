"""額度感知切換測試：quota 解析、本地記帳、排程跳過/排序/反應式兜底。"""
import json
import time

import pytest

from gpu_mcp.backends.base import Backend, PollResult
from gpu_mcp.config import Config
from gpu_mcp.models import BackendOutcome, JobState
from gpu_mcp.orchestrator import Orchestrator
from gpu_mcp.quota import (ColabQuotaProvider, KaggleQuotaProvider,
                           LocalQuotaProvider, QuotaLedger, QuotaProvider,
                           QuotaSnapshot, UnknownQuotaProvider,
                           parse_kaggle_quota)
from gpu_mcp.store import JobStore

KAGGLE_JSON = json.dumps([
    {"resource": "GPU", "used": "5.00h", "remaining": "25.00h",
     "total": "30.00h", "refreshAt": "2026-12-19T00:00:00+00:00"},
    {"resource": "TPU", "used": "0.00h", "remaining": "20.00h",
     "total": "20.00h", "refreshAt": "2026-12-19T00:00:00+00:00"},
])
KAGGLE_TEXT = (
    "resource  used   remaining  total   refreshAt\n"
    "--------  -----  ---------  ------  -------------------------\n"
    "GPU       0.00h  30.00h     30.00h  2026-12-19T00:00:00+00:00\n"
    "TPU       0.00h  20.00h     20.00h  2026-12-19T00:00:00+00:00\n")


# --- Kaggle 解析 ---
def test_parse_kaggle_json():
    snap = parse_kaggle_quota(KAGGLE_JSON)
    assert snap.source == "official"
    assert snap.remaining_hours == 25.0 and snap.used_hours == 5.0
    assert snap.total_hours == 30.0
    assert snap.to_dict()["reset_at_iso"] == "2026-12-19T00:00:00+00:00"


def test_parse_kaggle_text():
    snap = parse_kaggle_quota(KAGGLE_TEXT)
    assert snap.remaining_hours == 30.0 and snap.used_hours == 0.0


def test_kaggle_provider_unknown_on_failure():
    p = KaggleQuotaProvider(cli_runner=lambda: (1, "", "auth error"))
    snap = p.get_quota()
    assert snap.source == "unknown" and snap.remaining_hours is None
    assert "auth error" in snap.detail


def test_kaggle_provider_cache():
    calls = []
    def runner():
        calls.append(1)
        return 0, KAGGLE_JSON, ""
    p = KaggleQuotaProvider(cli_runner=runner, cache_ttl_seconds=300)
    p.get_quota(); p.get_quota()
    assert len(calls) == 1
    p.get_quota(force=True)
    assert len(calls) == 2


# --- 本地記帳 / Colab 估算 ---
def test_ledger_used_hours(tmp_path):
    ledger = QuotaLedger(tmp_path)
    now = time.time()
    ledger.record_open("colab", "s1", gpu="T4", now=now - 7200)
    ledger.record_close("colab", "s1", now=now - 3600)   # 1h 已關閉
    ledger.record_open("colab", "s2", gpu="T4", now=now - 1800)  # 0.5h 進行中
    ledger.record_open("colab", "old", now=now - 8 * 86400)
    ledger.record_close("colab", "old", now=now - 8 * 86400 + 3600)  # 窗口外
    assert ledger.used_hours("colab", now=now) == pytest.approx(1.5)
    assert len(ledger.open_sessions("colab")) == 1


def test_colab_quota_estimated_no_budget(tmp_path):
    ledger = QuotaLedger(tmp_path)
    now = time.time()
    ledger.record_open("colab", "s1", now=now - 3600)
    snap = ColabQuotaProvider(ledger).get_quota()
    assert snap.source == "estimated"
    assert snap.remaining_hours is None          # 官方未知，不假裝
    assert snap.used_hours == pytest.approx(1.0, abs=0.01)
    assert snap.sufficient(100) is None          # 不跳過，靠兜底


def test_colab_quota_with_budget(tmp_path):
    ledger = QuotaLedger(tmp_path)
    now = time.time()
    ledger.record_open("colab", "s1", now=now - 8 * 3600)
    snap = ColabQuotaProvider(ledger, weekly_budget_hours=10).get_quota()
    assert snap.remaining_hours == pytest.approx(2.0, abs=0.01)
    assert snap.sufficient(1.0) is True
    assert snap.sufficient(3.0) is False


def test_unknown_provider_no_credentials():
    snap = UnknownQuotaProvider("modal", probe=lambda: QuotaSnapshot(
        "modal", "unknown", detail="缺憑證")).get_quota()
    assert snap.source == "unknown" and snap.remaining_hours is None


# --- 排程 ---
class FakeBackend(Backend):
    def __init__(self, store, name, outcomes, avail=True):
        super().__init__(store)
        self.name = name
        self.outcomes = list(outcomes)
        self.avail = avail
        self.submits = 0

    def available(self):
        return self.avail, "ok" if self.avail else "unavailable"

    def submit(self, job, ctx):
        self.submits += 1
        return f"{self.name}-handle"

    def poll(self, job, handle):
        outcome = self.outcomes.pop(0) if self.outcomes else BackendOutcome.RUNNING
        return PollResult(outcome, outcome.value)

    def fetch_outputs(self, job, handle):
        d = self.store.checkpoint_dir(job.id)
        (d / "checkpoint.json").write_text(json.dumps({"epoch": 1}))


class FakeQuota(QuotaProvider):
    def __init__(self, snap):
        super().__init__(cache_ttl_seconds=0)
        self.snap = snap

    def _fetch(self):
        return self.snap


@pytest.fixture
def setup(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    store = JobStore(tmp_path)
    script = tmp_path / "train.py"
    script.write_text("# dummy")
    return cfg, store, str(script)


def snap(name, remaining, reset_at=None, source="official"):
    return QuotaSnapshot(name, source, remaining_hours=remaining,
                         reset_at=reset_at)


def test_skip_backend_with_insufficient_quota(setup):
    cfg, store, script = setup
    kaggle = FakeBackend(store, "kaggle", [BackendOutcome.COMPLETED])
    colab = FakeBackend(store, "colab", [BackendOutcome.COMPLETED])
    orch = Orchestrator(cfg, store, {"kaggle": kaggle, "colab": colab},
                        quota_providers={
                            "kaggle": FakeQuota(snap("kaggle", 0.5)),
                            "colab": FakeQuota(snap("colab", None,
                                                    source="estimated"))})
    job = orch.submit_training(script, backend_order=["kaggle", "colab"],
                               estimated_hours=4.0)
    assert kaggle.submits == 0            # 剩 0.5h < 預估 4h+邊際，跳過
    assert colab.submits == 1             # 剩餘未知不跳過
    assert job.current_attempt.backend == "colab"


def test_sort_by_reset_soonest_first(setup):
    cfg, store, script = setup
    now = time.time()
    a = FakeBackend(store, "a", [BackendOutcome.COMPLETED])
    b = FakeBackend(store, "b", [BackendOutcome.COMPLETED])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = Orchestrator(cfg, store, {"a": a, "b": b, "local": local},
                        quota_providers={
                            "a": FakeQuota(snap("a", 10, reset_at=now + 6 * 86400)),
                            "b": FakeQuota(snap("b", 10, reset_at=now + 86400)),
                            "local": LocalQuotaProvider()})
    job = orch.submit_training(script, backend_order=["a", "b", "local"],
                               estimated_hours=1.0)
    assert job.current_attempt.backend == "b"   # 快 reset 先用，local 最後


def test_unknown_quota_reactive_failover_still_works(setup):
    """查不到額度不跳過；被擋（quota_exhausted）後反應式切換兜底。"""
    cfg, store, script = setup
    colab = FakeBackend(store, "colab", [BackendOutcome.QUOTA_EXHAUSTED])
    local = FakeBackend(store, "local", [BackendOutcome.COMPLETED])
    orch = Orchestrator(cfg, store, {"colab": colab, "local": local},
                        quota_providers={
                            "colab": FakeQuota(snap("colab", None,
                                                    source="unknown")),
                            "local": LocalQuotaProvider()})
    job = orch.submit_training(script, backend_order=["colab", "local"],
                               estimated_hours=4.0)
    assert job.current_attempt.backend == "colab"
    orch.tick(job)   # quota_exhausted → 切 local 續訓
    assert job.current_attempt.backend == "local"
    orch.tick(job)
    assert job.state == JobState.COMPLETED


def test_all_insufficient_fails_with_reset_info(setup):
    cfg, store, script = setup
    kaggle = FakeBackend(store, "kaggle", [BackendOutcome.COMPLETED])
    reset = time.time() + 86400
    orch = Orchestrator(cfg, store, {"kaggle": kaggle},
                        quota_providers={
                            "kaggle": FakeQuota(snap("kaggle", 0.5,
                                                     reset_at=reset))})
    job = orch.submit_training(script, backend_order=["kaggle"],
                               estimated_hours=4.0)
    assert job.state == JobState.FAILED
    assert kaggle.submits == 0
    assert "剩餘 0.50h" in job.last_error and "reset" in job.last_error


def test_get_quota_all_backends(setup):
    cfg, store, script = setup
    orch = Orchestrator(cfg, store, {},
                        quota_providers={
                            "kaggle": FakeQuota(snap("kaggle", 30.0)),
                            "colab": FakeQuota(snap("colab", None,
                                                    source="estimated")),
                            "modal": FakeQuota(snap("modal", None,
                                                    source="unknown"))})
    out = {s.backend: s for s in orch.get_quota()}
    assert out["kaggle"].remaining_hours == 30.0
    assert out["colab"].source == "estimated"
    assert out["modal"].source == "unknown"
