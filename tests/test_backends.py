"""後端測試：Local 真跑 resume、Colab notebook 產生、Kaggle metadata（mock CLI）。"""
import json
import subprocess
import sys
import time
from pathlib import Path

from gpu_mcp.backends.base import SubmitContext
from gpu_mcp.backends.colab import ColabBackend, build_notebook
from gpu_mcp.backends.kaggle import KaggleBackend
from gpu_mcp.backends.local import LocalBackend
from gpu_mcp.config import ColabConfig, KaggleConfig, LocalConfig
from gpu_mcp.models import BackendOutcome, Job
from gpu_mcp.store import JobStore

EXAMPLE = Path(__file__).parent.parent / "examples" / "train_example.py"


def _ctx(store, job, resume=None):
    return SubmitContext(checkpoint_dir=store.checkpoint_dir(job.id),
                         resume_from=resume, job_dir=store.job_dir(job.id))


def test_local_real_run_and_resume(tmp_path):
    store = JobStore(tmp_path)
    backend = LocalBackend(store, LocalConfig())
    job = Job(script_path=str(EXAMPLE), require_gpu=False, args=["--epochs", "3", "--epoch-seconds", "0.05"])
    store.save(job)
    handle = backend.submit(job, _ctx(store, job))
    for _ in range(100):
        if backend.poll(job, handle).outcome != BackendOutcome.RUNNING:
            break
        time.sleep(0.1)
    assert backend.poll(job, handle).outcome == BackendOutcome.COMPLETED
    ckpt = store.latest_checkpoint(job)
    assert ckpt is not None
    prog = store.progress(job.id)
    assert prog["done"] is True and prog["epoch"] == 3

    # resume：從 epoch 3 續跑到 5，不重頭
    job2 = Job(script_path=str(EXAMPLE), require_gpu=False, args=["--epochs", "5", "--epoch-seconds", "0.05"])
    store.save(job2)
    import shutil
    shutil.copy(ckpt, store.checkpoint_dir(job2.id) / ckpt.name)
    handle2 = backend.submit(job2, _ctx(store, job2,
                                        resume=store.latest_checkpoint(job2)))
    for _ in range(100):
        if backend.poll(job2, handle2).outcome != BackendOutcome.RUNNING:
            break
        time.sleep(0.1)
    assert backend.poll(job2, handle2).outcome == BackendOutcome.COMPLETED
    assert "resumed from epoch 3" in backend.logs(job2, handle2)
    assert store.progress(job2.id)["epoch"] == 5


def test_colab_notebook_and_waiting_manual(tmp_path):
    store = JobStore(tmp_path)
    backend = ColabBackend(store, ColabConfig(mode="notebook", drive_root=str(tmp_path / "drive")))
    (tmp_path / "drive").mkdir()
    job = Job(script_path=str(EXAMPLE))
    store.save(job)
    handle = backend.submit(job, _ctx(store, job))
    nb = json.loads(Path(handle).read_text())
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "drive.mount" in text and "--resume-from" in text
    assert nb["metadata"]["accelerator"] == "GPU"
    # 還沒人工開啟 → waiting_manual，且附人工步驟
    result = backend.poll(job, handle)
    assert result.outcome == BackendOutcome.WAITING_MANUAL
    assert "人工開啟" in result.message
    # 模擬 Drive 同步回 progress done → completed
    drive_job = tmp_path / "drive" / "gpu-mcp" / job.id
    (drive_job / "progress.json").write_text(json.dumps({"epoch": 20, "done": True}))
    assert backend.poll(job, handle).outcome == BackendOutcome.COMPLETED


def test_kaggle_submit_builds_kernel_metadata(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    cfg = KaggleConfig(username="tester")
    backend = KaggleBackend(store, cfg)
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("gpu_mcp.backends.kaggle._run", fake_run)
    monkeypatch.setattr(backend, "_cli", lambda: ["kaggle"])
    job = Job(script_path=str(EXAMPLE), require_gpu=True)
    store.save(job)
    handle = backend.submit(job, _ctx(store, job))
    assert handle == f"tester/gpu-mcp-{job.id}"
    meta = json.loads((store.job_dir(job.id) / "kaggle-kernel"
                       / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["is_private"] is True
    assert any("kernels" in c and "push" in c for c in calls)


def test_kaggle_quota_error_detection(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    backend = KaggleBackend(store, KaggleConfig(username="tester"))
    monkeypatch.setattr(backend, "_cli", lambda: ["kaggle"])
    monkeypatch.setattr(
        "gpu_mcp.backends.kaggle._run",
        lambda cmd, timeout=300: subprocess.CompletedProcess(
            cmd, 0, stdout="status: error - GPU quota exceeded", stderr=""))
    job = Job(script_path=str(EXAMPLE))
    store.save(job)
    result = backend.poll(job, "tester/x")
    assert result.outcome == BackendOutcome.QUOTA_EXHAUSTED


def test_kaggle_large_script_uses_dataset_not_inline(tmp_path, monkeypatch):
    """大腳本（>256KB）不可 base64 內嵌，否則 SaveKernel 回 400。"""
    store = JobStore(tmp_path)
    backend = KaggleBackend(store, KaggleConfig(username="tester"))
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        out = "ready" if "status" in cmd else "ok"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr("gpu_mcp.backends.kaggle._run", fake_run)
    monkeypatch.setattr(backend, "_cli", lambda: ["kaggle"])
    big = tmp_path / "big_train.py"
    big.write_text("BLOB = '" + "x" * 1_000_000 + "'\nprint('hi')\n")
    job = Job(script_path=str(big), require_gpu=True)
    store.save(job)
    handle = backend.submit(job, _ctx(store, job))
    assert handle == f"tester/gpu-mcp-{job.id}"
    kdir = store.job_dir(job.id) / "kaggle-kernel"
    run_py = (kdir / "run.py").read_text()
    assert len(run_py) < 10_000  # wrapper 本身必須小
    assert "/kaggle/input" in run_py
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == [f"tester/gpu-mcp-{job.id}-script"]
    assert any("datasets" in c and "create" in c for c in calls)
    staged = store.job_dir(job.id) / "kaggle-script-dataset" / "train.py"
    assert staged.stat().st_size == big.stat().st_size
