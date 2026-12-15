"""透過 MCP stdio 把環境建置任務提交到 Colab 後端並等完成。

backend_order=["colab", "local"]：優先 Colab 全自動鏈；
Colab 額度/連線失敗時 orchestrator 會切 local（報告會顯示 CPU，
屆時 ok=false 需重跑）。PATH 需含 .venv/bin，ColabBackend 以
shutil.which("colab") 找官方 CLI。
"""
import asyncio
import json
import os
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
SERVER = ROOT / ".venv" / "bin" / "gpu-mcp"


async def main() -> None:
    env = dict(os.environ)
    env["PATH"] = f"{ROOT / '.venv' / 'bin'}:{env.get('PATH', '')}"
    params = StdioServerParameters(command=str(SERVER), args=[], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            r = await s.call_tool("list_backends", {})
            print("list_backends:", r.content[0].text, flush=True)
            (HERE / "backends.json").write_text(r.content[0].text)

            r = await s.call_tool("submit_training", {
                "script_path": str(HERE / "setup_env.py"),
                "name": "colab-env-setup",
                "require_gpu": True,
                "backend_order": ["colab", "local"],
            })
            job = json.loads(r.content[0].text)
            print("submitted:", json.dumps(job, ensure_ascii=False), flush=True)
            job_id = job["job_id"]
            (HERE / "job.json").write_text(
                json.dumps(job, ensure_ascii=False, indent=2))

            t0 = time.time()
            while time.time() - t0 < 1800:
                r = await s.call_tool("get_status", {"job_id": job_id})
                st = json.loads(r.content[0].text)
                print(f"[{time.time()-t0:6.0f}s] state={st['state']} "
                      f"backend={st['current_backend']} "
                      f"progress={st['progress']} "
                      f"ckpt={st['latest_checkpoint']}", flush=True)
                if st["state"] in ("completed", "failed", "cancelled"):
                    (HERE / "final_status.json").write_text(
                        json.dumps(st, ensure_ascii=False, indent=2))
                    break
                await asyncio.sleep(15)

            r = await s.call_tool("get_logs", {"job_id": job_id, "tail": 120})
            print("--- logs ---\n", r.content[0].text, flush=True)
            (HERE / "job_logs.txt").write_text(r.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
