# PROGRESS.md｜跨工作區／跨設備交接摘要

> 最後更新：2026-12-14（台灣時間）｜最近執行設備：**1、HT Office PC**｜可切換設備：1、HT Office PC／2、HT 筆電

---

## 1. 核心目標

以 W5「台股盤後快訊」為基礎，於 `TAICA_1151_Finnal` 完成期末專案 `tw-invest-assistant`，整合三大模組（台灣 50 五年資料重訓 Softmax 預測、2026 Q3 法說會附頁碼 RAG、ETF 試算白名單 Agent）與靜態保底展示（截止：2026-12-21 23:59）。全程遵守 `SPEC.md`：不改前期作業、金鑰不進程式碼、誠實揭露、僅供課程作業非投資建議。

---

## 2. 已確立的技術架構／定案參數

| 面向 | 定案規格／參數 |
|---|---|
| 專案根目錄（相對定位） | `TAICA_1151_Finnal/`（以 `__file__` 相對解析，禁止絕對路徑） |
| 雙設備環境 | HT Office PC（Python 3.11.9：`numpy 2.4.6`、`pandas 3.1.2`、`scikit-learn 1.9.1`、`requests 2.33.0`）／HT 筆電（`pip install -r requirements.txt`） |
| 股票池來源 | `real_data.json`（與 W5 一致，台灣 50 候選 50 檔，禁止硬編碼） |
| FinMind 資料集（3 組） | `TaiwanStockPrice`、`TaiwanStockInstitutionalInvestorsBuySell`、`TaiwanStockMarginPurchaseShortSale` |
| FinMind 驗證與節流 | 環境變數 `FINMIND_TOKEN` + HTTP `Authorization: Bearer`；滾動上限 `<= 500 次/小時`、間隔 `1.0s`；遇 4xx/403 立即停止不重試 |
| 抓取日期區間 | 近 5 年＋65 日曆天暖機（實抓：`2021-10-07` ～ `2026-12-10`） |
| 特徵定義（20 × 8 = 160 維） | `FEATS = ("nc", "amp", "vr", "s5", "s20", "fo", "tr", "mg")`，`WIN = 20`，`FIRST_VALID_T = 39` |
| 缺值規則（沿用 W5） | 移除 `Trading_Volume <= 0`（停牌日）與價量 NaN／`close <= 0`；法人與融資缺漏補 `0.0`；160 維皆須 `np.isfinite` |
| 標籤規則（沿用 W5） | 未來 `HORIZON = 5` 交易日收盤價 `(C_{t+k} - C_t) / C_t`：`> +0.03` → `0 (up)`、`< -0.03` → `2 (down)`、其餘 → `1 (flat)`；收盤價定義下無同日雙觸及；5 日內跨日雙觸及採先觸及優先 |
| P3 切分與超參數（已定案並完成） | 以基準日切分：訓練 958 日（`2021-12-02`～`2025-11-13`，47,867 筆）／空白 10 日（`2025-11-14`～`2025-11-27`，500 筆）／驗證 245 日（`2025-11-28`～`2026-12-03`，12,249 筆）；標準化僅用訓練集；`LogisticRegression(solver="lbfgs", max_iter=1000, class_weight=None)`；`C ∈ {0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.005}` 最佳 **`C = 0.00005`**（W5 稱 λ，C 越小懲罰越強） |
| 隨機種子 | `seed = 42` |
| W5 舊基準（僅供比較） | `λ = 0.0002`、驗證準確率 `49.1%`（多數類 `44.5%`）、log-loss `0.948`（基準 `1.083`） |
| 模組二 RAG 定案 | PDF 置於 `rag/pdfs/`（必做 `2330`、`2454`、`3231`；加分 `6669`）、chunk 1000 / overlap 200、FAISS、`aisuite[groq]`（Colab Secret `Groq`） |
| 模組三 Agent 定案 | `openai/gpt-oss-20b`（`reasoning_effort=low`、max 2048）、JSON 白名單驗證（禁止 `eval`/`exec`）、8 檔 ETF（基準日 `2026/10/27`） |
| 不做的事 | 不改 W5/W7/W8 原檔、不做 50 檔 RAG、不用 FastAPI/Streamlit、不提供買賣建議 |

---

## 3. 目前的進度與產出

### 任務狀態總覽

| 模組 | 任務 | 狀態 | 關鍵產出／數據 |
|---|---|---|---|
| 模組一 | **P1 資料抓取** | 已完成並實機驗收 | `pipeline/fetch_finmind.py`、`docs/p1_fetch_summary.md`、`data/raw/` 150/150 CSV（缺漏率 0.00%、Price 中位數 1,257 日、重跑 0 請求） |
| 模組一 | **P2 特徵與標籤** | 已完成並驗收 | `pipeline/train_softmax.py`（前半）、`requirements.txt`、`docs/p2_feature_label_audit.md`（60,616 筆樣本；up 31.60% / flat 40.97% / down 27.43%；W5 50 檔比對最大誤差 `5.000e-07`；移除停牌零成交 6 列） |
| 模組一 | **P3 切分與訓練** | 已完成並通過自動核對 | `pipeline/train_softmax.py`（後半）、`data/model_weights.json`、`data/train_report.json`、`docs/p3_train_report.md`（最佳 `C=5e-05`；val_acc `47.66%` vs 基準 `40.88%`；val_ll `0.9382` vs 訓練先驗 `1.1691`；0 洩漏；NumPy vs sklearn 誤差 `0.000e+00`） |
| 模組一 | **P4 驗證報告與網頁更新** | 已完成並通過驗收（模組一全數完工） | `index.html`、`real_data.json`、`.github/workflows/daily.yml`（排程維持註解）、`pipeline/update_web_model.py`、`pipeline/verify_browser_softmax.py`（JS vs Python 最大誤差 `3.331e-16`；`update_daily.py` 離線全流程通過；瀏覽器實測零錯誤） |
| 模組二 | **R1 建索引** | 已完成並通過實機驗收 | `rag/pdfs/` 14 份合規 PDF（168 頁、460 切塊、0 掃描警告）、`rag/build_index.py`、`requirements-rag.txt`、`docs/sources.md`、`docs/r1_index_report.md`、`rag/index/`（`google/embeddinggemma-300m`、`dim=768`、`faiss.index` + `chunks.jsonl` + `index_meta.json` + `rag_index.zip` 1.42 MB；中英跨語言初測 4 家皆命中 Top-2） |
| 模組二 | **R2 法說會問答** | 待執行（下一個任務） | `rag/qa.py`（載入標籤一致檢查、公司過濾 4 段／跨公司每家 2 段、固定出處格式與「文件中沒提到」、`aisuite[groq]` + Secret `Groq` + 429 重試 3 次） |
| 模組二 | **R3 驗收題組** | 未開始 | `rag/eval_questions.md` |
| 模組三 | **A1–A3 ETF Agent** | 未開始 | `agent/etf_data.json`、`agent/tools.py`、`agent/agent.py` |
| 整合 | **I1–I2 網頁整合與靜態保底** | 未開始 | `index.html`、`static_demo/` |

### 已完成關鍵檔案路徑

- `pipeline/fetch_finmind.py`：P1 抓取腳本（支援斷點續抓、500/hr 節流、4xx/403 立即中止、自動產出 Markdown 摘要）。
- `pipeline/train_softmax.py`：P2＋P3 完整管線（`--stage p2|p3|all`，含時間序列切分、標準化、6 組 C 搜尋與輸出）。
- `data/model_weights.json`：P3 最佳模型權重（`C=5e-05`、`classes=["up","flat","down"]`、`mean`/`std`/`coef`/`intercept` 與訓練期間）。
- `data/train_report.json` / `docs/p3_train_report.md`：P3 完整驗證報告、混淆矩陣、P(上漲) 門檻表與 W5 並列比較。
- `requirements.txt`：模組一跨設備套件清單。
- `docs/p1_fetch_summary.md`：P1 50 檔實抓結果摘要表。
- `docs/p2_feature_label_audit.md`：P2 缺值統計、三類別比例、W5 核對與隨機 5 筆樣本手算過程。
- `pipeline/update_web_model.py`：P4 權重同步腳本（將 P3 權重與驗證報告寫入 `real_data.json` 與 `index.html` 內嵌快照）。
- `pipeline/verify_browser_softmax.py`：P4 綜合驗收腳本（Node/V8 執行 `index.html` `inf(x)` 比對 Python `< 1e-6`、`update_daily.py` 離線全流程驗證、`daily.yml` 排程註解檢查）。
- `index.html`、`real_data.json`：已更新 5 年重訓權重（`C=5e-05`、`asof=2026-12-10`）、混淆矩陣、`P(上漲)` 門檻表、W5 並列比較表與誠實限制說明。
- `rag/build_index.py`、`requirements-rag.txt`：R1 法說會建索引腳本（4 位數檔名強制檢核、掃描型 PDF 警告、1000/200 切塊、EmbeddingGemma + FAISS + zip 打包）。
- `docs/sources.md`、`docs/r1_index_report.md`：14 份法說會 PDF 來源與頁數／切塊統計表（2330: 5 份 139 塊、2454: 4 份 105 塊、3231: 3 份 13 塊、6669: 2 份 203 塊）。

---

## 4. 下一個 Session 要立即解決的任務

1. **進入模組二任務 R2（法說會問答 `rag/qa.py`，供 Gradio 使用）**：
   - 載入 `rag/index/` 後自動驗證每筆 chunk 的 `company` 標籤與 `source_file` 檔名前綴一致（不一致即中止，防 W7 標籤放反）。
   - 檢索策略：問題含公司名或代號 → 只檢索該公司取 4 段；未提及 → 每家公司各取 2 段。
   - 回答必附出處 `（出處：公司，檔名，PDF 第 N 頁）`；資料不足固定答「文件中沒提到」，不得以模型自身知識補答。
   - LLM 使用 Groq via `aisuite[groq]`（不裝 `[all]`；Colab Secret 名稱 `Groq` 對應 `GROQ_API_KEY`），429 重試最多 3 次且間隔遞增。
   - 並附「僅供課程作業，非投資建議」。
2. **後續 R3（`rag/eval_questions.md`）**：設計必做題組（含中文問 2454 英文、跨公司比較、無答案題）並人工抽核 ≥ 5 題頁碼出處。
3. **跨設備提醒（若下個 Session 換到 HT 筆電）**：
   - 確認 Google 雲端硬碟亮綠勾（`rag/index/` 與 `rag_index.zip` 已自動同步）、依需求執行 `pip install -r requirements.txt` / `requirements-rag.txt` 後開新對話讀 `AGENTS.md`、`PROGRESS.md`、`log.md`。

*僅供課程作業，非投資建議。*
