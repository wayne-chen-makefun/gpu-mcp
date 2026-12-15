"""全自動鏈測試：新後端額度耗盡切換、預設鏈不進 waiting_manual。"""
import json

from gpu_mcp.backends.base import Backend, PollResult
from gpu_mcp.backends.lightning_backend import LightningBackend
from gpu_mcp.backends.modal_backend import ModalBackend
from gpu_mcp.config import Config, LightningConfig, ModalConfig
from gpu_mcp.models import BackendOutcome, JobState
from gpu_mcp.orchestrator import Orchestrator
from gpu_mcp.store import JobStore


class FakeBackend(Backend):
    def __init__(self, store, name, outcomes):
        super().__init__(store)
        self.name = name
        self.outcomes = list(outcomes)
        self.submits = []

    def submit(self, job, ctx):
        self.submits.append(ctx.resume_from)
        return f"{self.name}-handle"

    def poll(self, job, handle):
        outcome = self.outcomes.pop(0) if self.outcomes else BackendOutcome.RUNNING
        return PollResult(outcome, f"{self.name}: {outcome.value}")

    def fetch_outputs(self, job, handle):
        d = self.store.checkpoint_dir(job.id)
        (d / "checkpoint.json").write_text(json.dumps({"epoch": 5}))


def _orch(tmp_path, backends):
    cfg = Config(workspace=str(tmp_path))
    store = JobStore(cfg.workspace_path)
    for b in backends.values():
        b.store = store
    return Orchestrator(cfg, store, backends), store


def test_default_chain_is_fully_automated(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    assert cfg.backend_order == ["kaggle", "colab", "modal", "lightning", "local"]
    assert cfg.colab.enabled is True and cfg.colab.mode == "cli"  # 官方 CLI 全自動


def test_quota_failover_across_new_backends(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('hi')")
    backends = {
        "kaggle": FakeBackend(None, "kaggle", [BackendOutcome.QUOTA_EXHAUSTED]),
        "colab": FakeBackend(None, "colab", [BackendOutcome.QUOTA_EXHAUSTED]),
        "modal": FakeBackend(None, "modal", [BackendOutcome.QUOTA_EXHAUSTED]),
        "lightning": FakeBackend(None, "lightning", [BackendOutcome.COMPLETED]),
        "local": FakeBackend(None, "local", [BackendOutcome.COMPLETED]),
    }
    orch, store = _orch(tmp_path, backends)
    job = orch.submit_training(str(script))
    for _ in range(6):
        job = orch.tick(job)
        assert job.state != JobState.WAITING_MANUAL
        if job.state == JobState.COMPLETED:
            break
    assert job.state == JobState.COMPLETED
    assert [a.backend for a in job.attempts] == ["kaggle", "colab", "modal", "lightning"]
    # 切換時帶著 checkpoint 續訓
    assert backends["colab"].submits[0] is not None
    assert backends["modal"].submits[0] is not None
    assert backends["lightning"].submits[0] is not None


def test_new_backends_unavailable_without_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("LIGHTNING_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    store = JobStore(tmp_path)
    ok, why = ModalBackend(store, ModalConfig()).available()
    assert not ok and why
    ok, why = LightningBackend(store, LightningConfig()).available()
    assert not ok and "teamspace" in why or not ok


def test_lightning_checkpoint_size_guard(tmp_path):
    from gpu_mcp.backends.base import SubmitContext
    from gpu_mcp.models import Job
    store = JobStore(tmp_path)
    cfg = LightningConfig(teamspace="owner/ts", max_checkpoint_bytes=10)
    backend = LightningBackend(store, cfg)
    script = tmp_path / "train.py"
    script.write_text("print(1)")
    ckpt = tmp_path / "checkpoint.bin"
    ckpt.write_bytes(b"x" * 100)
    job = Job(script_path=str(script))
    ctx = SubmitContext(checkpoint_dir=tmp_path, resume_from=ckpt,
                        job_dir=tmp_path)
    try:
        backend.submit(job, ctx)
        raise AssertionError("should have raised")
    except RuntimeError as e:
        assert "上限" in str(e)


def test_colab_cli_backend_mock(tmp_path, monkeypatch):
    """mock 官方 colab CLI：new → exec 背景跑 → poll completed → download/stop。"""
    import subprocess as sp
    from gpu_mcp.backends import colab as colab_mod
    from gpu_mcp.backends.base import SubmitContext
    from gpu_mcp.backends.colab import ColabBackend
    from gpu_mcp.config import ColabConfig
    from gpu_mcp.models import Job

    calls = []

    def fake_run(cmd, timeout=600):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(colab_mod, "_run", fake_run)
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    store = JobStore(tmp_path)
    backend = ColabBackend(store, ColabConfig(mode="cli", gpu="T4"))
    assert backend.fully_automated
    ok, _ = backend.available()
    assert ok
    script = tmp_path / "train.py"
    script.write_text("print(1)")
    job = Job(script_path=str(script))
    store.save(job)
    ctx = SubmitContext(checkpoint_dir=store.checkpoint_dir(job.id),
                        resume_from=None, job_dir=store.job_dir(job.id))
    # exec 子程序換成立刻結束的真 process
    real_popen = sp.Popen
    monkeypatch.setattr(colab_mod.subprocess, "Popen",
                        lambda *a, **k: real_popen(["true"]))
    handle = backend.submit(job, ctx)
    assert handle == f"gpu-mcp-{job.id}"
    assert any(c[2] == "new" and "--gpu" in c for c in calls)
    backend._procs[job.id].wait()
    assert backend.poll(job, handle).outcome == BackendOutcome.COMPLETED
    backend.fetch_outputs(job, handle)
    assert any(c[2] == "download" for c in calls)
    assert any(c[2] == "stop" for c in calls)
