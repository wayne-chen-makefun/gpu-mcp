# gpu-mcp

讓 AI agent 透過 MCP 工具使用免費 GPU 資源訓練模型，**全自動**：提交後不需人工開 session，額度用完自動切換下一個服務、帶著最新 checkpoint 續訓。

**預設全自動鏈：Kaggle → Colab（官方 CLI）→ Modal → Lightning AI → 本機**（皆為官方 API/CLI、條款允許無頭自動化，提交後不需人工開 session）。Colab notebook 半自動方案保留為 fallback（`colab.mode: notebook`）。

## 免費 GPU 服務查證（2026-12）

| 服務 | 免費額度 | GPU | 信用卡 | 官方 API 自動化 | 採用 |
|---|---|---|---|---|---|
| **Kaggle** | 約 30 GPU 小時/週（浮動）、單次最長 12h | T4 x2 | 否（需手機驗證） | ✅ `kaggle kernels push/status/output` | ✅ 全自動鏈第 1 |
| **Modal** | Starter $0/月含 **$30 credit/月**（T4 約 $0.59/hr ≈ 50h/月） | T4/L4/A10/A100/H100… | **需綁付款方式**（超額才扣款，建議設 workspace budget 上限） | ✅ 官方 Python SDK `spawn()` + Volume | ✅ 全自動鏈第 2 |
| **Lightning AI** | 註冊送 5 credits、綁卡再 +25（1 credit=$1，一次性、12 個月到期；T4 $0.55/hr ≈ 9–54h） | T4/L4/A100/H100… | 否（綁卡多送額度） | ✅ 官方 `lightning-sdk` Jobs | ✅ 全自動鏈第 3 |
| Hugging Face Jobs | 無免費 credit（PRO $9/月含 $2）；ZeroGPU 免費 5 分鐘/日、僅 Gradio Space | T4 起 $0.40/hr | 需買 credit | ✅ 但非免費 | ❌ 非免費，不採用 |
| Paperspace Gradient | 免費 M4000 notebook、6h/session、5GB、公開專案 | M4000 8GB | 否 | ⚠️ 免費層為互動 notebook，無官方無頭訓練 API 保證、常排隊 | ❌ 不採用 |
| Saturn Cloud | $5 credit 起、之後 T4 $0.53/hr | T4 | 需付款方式 | ✅ Jobs API | ❌ 額度太小，不採用 |
| Deepnote | 免費層 CPU only | — | 否 | — | ❌ 無免費 GPU |
| SageMaker Studio Lab | 2026-07-30 起**停止新用戶註冊** | — | 否 | — | ❌ 已關閉 |
| Google Cloud 試用 | $300/90 天 | **試用期禁止加 GPU** | 需信用卡 | ✅ | ❌ 試用不能用 GPU |
| Oracle Always Free | ARM/AMD CPU 永久免費 | **無 GPU** | 需信用卡驗證 | ✅ | ❌ 無 GPU |
| **Colab** | 免費層配額動態未公布、session 最長約 12h、重度使用可能被暫擋 GPU 一天以上；付費 compute units 另計 | 免費通常 T4（CLI 支援 T4/L4/G4/H100/A100，高等級需付費額度） | 否 | ✅ **官方 google-colab-cli**（`colab new --gpu`/`exec`/`download`/`stop`，定位即 automated cloud pipelines；`--auth={oauth2,adc}`） | ✅ 全自動鏈第 2 |

> 結論：全自動靠 Kaggle（約 120h/月）+ Colab 免費層（動態配額）+ Modal（約 50h T4/月）+ Lightning（一次性約 54h）串接，額度耗盡自動切換續訓。
>
> **Colab CLI 免費層誠實限制**：官方 CLI 是 Google 自己推出的自動化路徑（session 由後端維持 liveness），但免費層配額仍動態、未公布、無保證——通常只給 T4、session 約 12h 上限、重度使用會被暫時擋 GPU；CLI 請求高等級 GPU 在免費帳號會回 400（無 entitlement）。本後端被擋/被回收時回報 quota_exhausted/session_dead 並切換續訓，不做多帳號規避或規避偵測。一次性 OAuth 登入需本人完成：`--auth=oauth2` 首次跳瀏覽器同意（token 存 OS keyring），或 `--auth=adc` 先跑 `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`（較適合 headless）。CLI 僅支援 Linux/macOS。

## 你需要本人申請的帳號/token（一次性）

1. **Kaggle**：註冊 + 手機驗證 → Settings → API → Create New Token，`kaggle.json` 放 `~/.kaggle/`。`pip install -e ".[kaggle]"`
2. **Colab**：`pip install -e ".[colab]"`（google-colab-cli）→ 一次性本人 OAuth 登入（`colab --auth=oauth2 sessions` 觸發瀏覽器同意；或 `--auth=adc` 先做 gcloud ADC，見上）。之後全自動。
3. **Modal**：modal.com 註冊 + 綁付款方式（建議同時設 workspace budget 上限防超額）→ `pip install -e ".[modal]"` → `modal setup`（或設 `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`）。
4. **Lightning AI**：lightning.ai 註冊（免卡送 5 credits；綁卡 +25）→ 建 teamspace，把 `owner/teamspace` 填進 config → `pip install -e ".[lightning]"` → `lightning login`（或設 `LIGHTNING_API_KEY`）。
5. 全部裝：`pip install -e ".[all]"`。任一後端未設定時 `available()` 會回報原因並自動跳過，不影響其他後端。

## 架構

```
AI agent (MCP client: Claude Code / 其他)
        │  stdio (MCP)
        ▼
┌─────────────────────────────────────────────────┐
│ gpu-mcp server                                  │
│  tools: submit_training / get_status / get_logs │
│         list_backends / get_quota               │
│         cancel_job / resume_job                 │
│                                                 │
│  Orchestrator（狀態機 + 自動切換）               │
│    queued → running（全自動鏈不進 waiting_manual）│
│             → completed / failed / cancelled    │
│    quota_exhausted / session_dead / heartbeat   │
│    逾時 → 同步 checkpoint → 切下一個後端續訓     │
│                                                 │
│  Backends                                       │
│    KaggleBackend    kernels push/status/output  │
│    ModalBackend     SDK spawn + Volume          │
│    LightningBackend lightning-sdk Jobs          │
│    ColabBackend     官方 CLI new/exec/stop      │
│    LocalBackend     subprocess                  │
└──────────────┬──────────────────────────────────┘
               ▼
   ~/.gpu-mcp/（真相來源）
     jobs/<id>/job.json        狀態機
     jobs/<id>/checkpoints/    最新 checkpoint（跨後端同步）
     jobs/<id>/progress.json   heartbeat
     quota.json                本地配額估算
```

切換邏輯（額度感知排程 + 反應式兜底）：

**主動層——提交前先查額度**（`get_quota` 工具也可隨時查）：

| 後端 | 額度可查性 | source |
|---|---|---|
| Kaggle | 官方 `kaggle quota --format json`：GPU used/remaining/total/refreshAt | `official` |
| Colab | 無查詢 API、官方配額動態未公布 → 本地記帳每個 session 開/關時間（`quota-ledger.json`）估算近 7 天已用；可設 `quota.colab_weekly_budget_hours` 自訂週預算上限，remaining = 預算 − 已用估算 | `estimated` |
| Modal | 無公開 credit 餘額查詢 API；嘗試連 API 確認可達性，查不到誠實回 unknown + 原因 | `unknown` |
| Lightning | 嘗試 SDK 讀 teamspace credits（換算 T4 時數）；無憑證/連不到/無欄位回 unknown + 原因 | `estimated`/`unknown` |
| Local | 無額度限制 | `official` |

- 剩餘額度已知且 < 預估時長（`submit_training` 的 `estimated_hours`）+ 安全邊際（`quota.safety_margin_hours`）的後端**直接跳過**，不浪費一次失敗提交；全部不足時 job `failed` 並在錯誤訊息附各後端剩餘與 reset 時間。
- `quota.sort_by_reset`（預設開）：有 reset 時間的額度**快到期先用**，剩餘未知者次之（維持原優先序），無限制的 local 最後。
- 剩餘未知（Colab 未設預算、Modal/Lightning 查不到）**不跳過**，靠下面的反應式切換兜底——查不到就不假裝知道。

**反應式兜底——跑到一半被擋才切：**

- 後端回報 `quota_exhausted`（Kaggle/Colab quota 錯誤訊息）或 `session_dead`（process 消失、heartbeat 超過 `heartbeat_timeout_seconds` 未更新）→ 先把遠端 checkpoint 同步回本地，再依額度感知排序派送下一個可用後端，以 `--resume-from <最新 checkpoint>` 續訓。
- 一般錯誤先同後端重試（`retry_same_backend_on_error`），再切換。
- 超過 `max_attempts` 或無可用後端 → `failed`，checkpoint 保留，可用 `resume_job` 手動續訓（例如 Kaggle 配額下週重置後）。

Colab 記帳限制：只記 gpu-mcp 自己開的 session（開 session 時 record_open、stop/cancel 時 record_close）；功能上線前已在跑的 session、或在 Colab 網頁手動開的 session 不在帳內，估算會低估已用。

## 訓練腳本約定

你的訓練腳本必須支援（範例見 `examples/train_example.py`，有 torch 跑真模型、無 torch 用純 Python 模擬，resume 語意相同）：

```bash
python train.py --checkpoint-dir <dir> [--resume-from <file>] [你的參數...]
```

- 定期把 checkpoint 存到 `--checkpoint-dir`（檔名以 `checkpoint` 開頭，建議 atomic write：先寫 tmp 再 rename，避免中斷寫壞）。
- 定期更新環境變數 `GPU_MCP_PROGRESS_FILE` 指向的 `progress.json`：`{"epoch": n, "loss": x, "done": false}`，訓練完成時 `done: true`。這是 heartbeat，逾時未更新會被判定 session 死亡並切換。
- 若給了 `--resume-from`，從該 checkpoint 的進度繼續，不要重頭訓練。

## 安裝

```bash
cd ~/workspace/projects/gpu-mcp
python3 -m venv .venv
.venv/bin/pip install -e ".[all]"        # mcp SDK + kaggle/modal/lightning/colab CLI
mkdir -p ~/.gpu-mcp
cp config.example.yaml ~/.gpu-mcp/config.yaml   # 依需求修改
```

### Kaggle API token（你本人設定，勿寫進程式碼）

1. 到 kaggle.com 登入 → 右上頭像 → Settings → API → **Create New Token**，下載 `kaggle.json`。
2. 放到 `~/.kaggle/kaggle.json` 並 `chmod 600 ~/.kaggle/kaggle.json`（或改用環境變數 `KAGGLE_USERNAME` / `KAGGLE_KEY`）。
3. 確認帳號已完成手機驗證（GPU 與 internet 的前提）。
4. 驗證：`.venv/bin/kaggle kernels list --mine` 能跑、`kaggle quota`（新版 CLI）看剩餘時數。

### Colab（官方 CLI，全自動）

`pip install -e ".[colab]"` 後做一次性本人 OAuth 登入（`colab --auth=oauth2 sessions` 觸發瀏覽器同意；headless 建議 `--auth=adc` + gcloud ADC，指令見上方查證表下註）。之後後端自動 `colab new --gpu T4` → `exec` wrapper（帶 --resume-from）→ `download` checkpoint/progress → `stop` 釋放。notebook 半自動方案保留為 fallback：config 設 `colab.mode: notebook` 並填 `drive_root`。

## MCP client 設定範例

Claude Code（`~/.claude.json` 或專案 `.mcp.json`）：

```json
{
  "mcpServers": {
    "gpu-mcp": {
      "command": "/path/to/gpu-mcp/.venv/bin/gpu-mcp",
      "env": { "GPU_MCP_CONFIG": "~/.gpu-mcp/config.yaml" }
    }
  }
}
```

其他 MCP client 同理：command 指向 venv 的 `gpu-mcp`（或 `python -m gpu_mcp`，需 `PYTHONPATH=src` 或已 `pip install -e .`），transport 為 stdio。

## 範例流程

對 AI agent 說：「用 gpu-mcp 跑 examples/train_example.py，epochs 100」

1. agent 呼叫 `list_backends` 確認 Kaggle 配額。
2. `submit_training(script_path=..., args=["--epochs","100"])` → 派送 Kaggle，kernel 以 T4 GPU 執行。
3. agent 定期 `get_status(job_id)` 看 epoch/loss；Kaggle 配額耗盡或 kernel 中斷時，server 自動把 checkpoint 拉回、依全自動鏈切到 Colab（官方 CLI）→ Modal → Lightning → 本機續訓，全程不需人工。
4. `get_logs(job_id)` 看 log；完成後 checkpoint 在 `~/.gpu-mcp/jobs/<id>/checkpoints/`。

## 訓練環境建置（Colab，實測 2026-12-15）

Colab VM 是用完即棄的，環境不需常駐保留；每次訓練前跑冪等的建置腳本即可一鍵重建：

```bash
.venv/bin/python examples/env-setup/run_via_mcp.py
# = MCP submit_training(setup_env.py, backend_order=["colab","local"])
```

`examples/env-setup/setup_env.py` 會檢查 GPU/Python/套件版本、缺的才 pip install（torch 內建不重裝）、跑 GPU smoke test（MLP 200 steps），產出 `env_report.json`（另存 `checkpoint_env_report.json` 以便 ColabBackend 同步回本地）與 `checkpoint.pt`；job 完成後 session 自動 `stop` 釋放，不燒配額。實測環境（job `08d273408601`，約 33 秒完成）：

| 項目 | 實測 |
|---|---|
| GPU | Tesla T4 15,360 MiB，driver 580.82.07，capability 7.5 |
| Python | 3.13.18 |
| torch / torchvision | 2.14.1+cu130 / 0.29.1+cu130，CUDA 13.0 可用 |
| sklearn / pandas / numpy | 1.6.1 / 2.2.3 / 2.4.6（皆內建，無需安裝） |
| smoke test | loss 0.6923 → 0.0004（200 steps，0.68 秒），GPU 記憶體 allocated 17.5 MB |

注意：`colab download` 只支援單檔，ColabBackend 已改為先 `ls` 遠端 checkpoint 目錄再逐檔下載 `checkpoint*`；訓練產出請以 `checkpoint` 開頭命名才會同步回本地。MCP client 啟動 server 時 PATH 需含 `.venv/bin`，後端才找得到 `colab` CLI。

## GPU 實測探針（2026-12-16 修正：不再靜默跑 CPU）

後端宣稱給 GPU 不算數。每個後端的 wrapper 在訓練前先實測
（`nvidia-smi -L` + `/dev/nvidia*` + `torch.cuda.is_available()`），
結果寫 `gpu_probe.json` 並記入 job 的 attempt；`require_gpu=true`
且實測無 GPU 時 wrapper 以 exit code 86 結束，orchestrator 判定
`gpu_unavailable`、本 job 內排除該後端並切換下一個，全部拿不到
則 job failed 並附各後端原因——**絕不靜默用 CPU 跑完回報成功**。

| 後端 | GPU 取得狀態（實測） | 阻擋原因 / 需本人一步 |
|---|---|---|
| Kaggle | ⚠️ metadata 正確（`enable_gpu=true`、`machine_shape=NvidiaTeslaT4`、`--accelerator`）但 worker 開 CPU image（torch +cpu），quota 不消耗 | **帳號未電話驗證**：Kaggle 對未驗證帳號靜默降 CPU（GPU 與 internet 都被擋）。需本人至 kaggle.com → Settings → Phone Verification 完成簡訊驗證，之後自動生效 |
| Colab | ✅ 曾實測 T4（2026-12-15）；免費層容量拒絕（503）常見 | 已加指數退避重試（`colab.new_retries`）+ accelerator fallback（`colab.gpu_fallbacks`，預設 T4→L4）；全失敗回報 quota_exhausted 切換 |
| Modal / Lightning | ⚠️ 憑證已建但此 VM 連不到 API | 網路/proxy 限制，非 code 問題 |
| Local | 依本機硬體實測 | 無 GPU 時 require_gpu job 直接跳過/拒絕，不靜默跑 CPU |


## 已知限制（誠實標示）

- **Kaggle 無法取消 kernel**：API 沒有取消命令，`cancel_job` 只停止本地追蹤，遠端可能跑到結束並消耗配額；要真的停請到 Kaggle 網頁手動停止。
- Kaggle checkpoint 同步靠 private dataset 上傳/下載，大 checkpoint（>數 GB）會慢且受 dataset 大小限制。
- 配額數字：Kaggle 為官方 `kaggle quota` 查詢；Colab 為本地記帳估算（官方配額未公布，實際被擋時機可能與估算不同）；Modal/Lightning 查不到時回 unknown，不編造數字。
- Colab cli 模式用官方 CLI 全自動（一次性 OAuth 需本人登入）；notebook fallback 模式才需人工開啟 session。
- 訓練腳本不遵守 checkpoint/heartbeat 約定的話，切換後只能重頭訓練。

## 測試

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

涵蓋：額度耗盡→切換→帶 checkpoint resume、session 死亡切換、錯誤重試、heartbeat 逾時、無可用後端、max_attempts 上限、cancel/resume、本機真跑與 resume、Colab notebook 產生與 waiting_manual、Kaggle kernel metadata 與 quota 錯誤偵測（mock CLI）、GPU 探針與 gpu_unavailable 切換（CPU 跑完不算成功）。
