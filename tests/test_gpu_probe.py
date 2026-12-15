"""GPU 探針與 gpu_unavailable 切換測試（Kaggle 靜默降 CPU 回歸）。"""
import json
from pathlib import Path

from gpu_mcp.backends.base import Backend, PollResult, SubmitContext
from gpu_mcp.backends.kaggle import WRAPPER, WRAPPER_SCRIPT_DATASET
from gpu_mcp.backends.local import LocalBackend
from gpu_mcp.config import Config, LocalConfig
from gpu_mcp.gpu_probe import PROBE_SNIPPET, probe_gpu
from gpu_mcp.models import BackendOutcome, Job, JobState
from gpu_mcp.orchestrator import Orchestrator
from gpu_mcp.store import JobStore


def test_probe_structure():
    info = probe_gpu()
    assert isinstance(info["gpu_available"], bool)
    assert "nvidia_smi_devices" in info


def test_kaggle_wrappers_embed_probe_and_exit86():
    for tpl, kw in [(WRAPPER, dict(script_b64="eA==")),
                    (WRAPPER_SCRIPT_DATASET, {})]:
        code = tpl.format(job_id="j1", args=[], probe_snippet=PROBE_SNIPPET,
                          require_gpu=True, **kw)
        compile(code, "run.py", "exec")  # 語法正確
        assert "GPU_MCP_NO_GPU" in code and "gpu_probe.json" in code


def test_local_require_gpu_without_gpu_refused(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    backend = LocalBackend(store, LocalConfig())
    monkeypatch.setattr(backend, "_gpu_cache", False)
    import gpu_mcp.backends.local as local_mod
    monkeypatch.setattr(local_mod, "probe_and_write",
                        lambda p: {"gpu_available": False})
    job = Job(script_path="x.py", require_gpu=True)
    store.save(job)
    ctx = SubmitContext(store.checkpoint_dir(job.id), None, store.job_dir(job.id))
    try:
        backend.submit(job, ctx)
        assert False, "require_gpu 無 GPU 應拒絕，不可靜默跑 CPU"
    except Exception as e:
        assert "無 GPU" in str(e)


class CpuFakeBackend(Backend):
    """模擬 Kaggle 未驗證：跑完回 COMPLETED，但 probe 顯示無 GPU。"""
    name = "kaggle"

    def submit(self, job, ctx):
        (ctx.job_dir / "gpu_probe.json").write_text(json.dumps(
            {"gpu_available": False, "torch_version": "2.11.0+cpu"}))
        return "fake"

    def poll(self, job, handle):
        return PollResult(BackendOutcome.COMPLETED, "complete")


class OkFakeBackend(Backend):
    name = "colab"

    def submit(self, job, ctx):
        (ctx.job_dir / "gpu_probe.json").write_text(json.dumps(
            {"gpu_available": True,
             "nvidia_smi_devices": ["GPU 0: Tesla T4"]}))
        return "fake2"

    def poll(self, job, handle):
        return PollResult(BackendOutcome.COMPLETED, "complete")


def test_completed_on_cpu_is_not_success_and_switches(tmp_path):
    cfg = Config(workspace=str(tmp_path))
    store = JobStore(tmp_path)
    orch = Orchestrator(cfg, store,
                        {"kaggle": CpuFakeBackend(store),
                         "colab": OkFakeBackend(store)})
    script = tmp_path / "train.py"; script.write_text("print(1)")
    job = orch.submit_training(str(script), backend_order=["kaggle", "colab"],
                               require_gpu=True)
    orch.tick(job)  # kaggle CPU 跑完 → gpu_unavailable → 切 colab
    assert job.attempts[0].outcome == BackendOutcome.GPU_UNAVAILABLE.value
    assert "Phone Verification" in job.attempts[0].message
    assert job.current_attempt.backend == "colab"
    orch.tick(job)
    assert job.state == JobState.COMPLETED
    assert job.current_attempt.gpu_probe["gpu_available"] is True
