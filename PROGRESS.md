# PROGRESS.md｜跨工作區／跨設備交接摘要

> 最後更新：2026-12-15（台灣時間）｜最近執行設備：**1、HT Office PC**｜可切換設備：1、HT Office PC／2、HT 筆電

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
| 模組二 | **R2 法說會問答** | 已完成並由使用者實機測試 | `rag/qa.py`（支援單行與互動模式、啟動驗證 460 筆標籤、公司路由、出處格式、429 重試 3 次、`gradio_answer`）、`requirements-rag.txt` |
| 模組二 | **R3 驗收題組** | 已完成實機 10 題 LLM 評估（待人工抽核勾選） | `rag/run_eval.py`、`rag/eval_questions.md`（10 題 `groq:openai/gpt-oss-20b` 實測完成；有答案自動判定 4/8、無答案拒答 2/2，並記錄跨語言偏置觀察） |
| 模組三 | **A1 ETF 工具庫** | 已完成並通過驗收 | `agent/etf_data.json`（8 檔 ETF，基準日 `2026-10-27`）、`agent/tools.py`（必做 `dca_simulate`、`get_etf_info`、`clarify`＋加分 `compare_fee`、`dividend_estimate`；禁止 `eval`/`exec`；3 組手算誤差 ≤ `1.82e-12`；14 種異常全走 `clarify`） |
| 模組三 | **A2 ETF 試算 Agent** | 已完成並通過實機 10/10 驗收 | `agent/__init__.py`、`agent/agent.py`、`agent/routing_eval_report.md`（實機 `groq:openai/gpt-oss-20b` 路由通過率 **10/10 = 100%** ≥ 8/9、越權拒答 **2/2** 且自動附合法客觀改問建議、429 重試 0 次、AST 零 `eval`/`exec`） |
| 模組三 | **A3 併入 Gradio** | 已完成並通過實機寫入與驗收（20 檔 ETF 含息歷史報酬率已寫入） | `app.py`、`notebooks/FINAL_tw_invest_gradio.ipynb`、`pipeline/fetch_etf_returns.py`、`agent/etf_data.json`（20 檔 ETF：`returns_asof=2026-12-15`，修正 FinMind 除息日 `spread=0` 問題，0050/006208 2026 報酬誤差縮小至 0.14%）、`rag/__init__.py`、`requirements-rag.txt`、`README.md` |
| 整合 | **I1 網頁整合** | 已完成並優化動線通過驗收 | `index.html`（AI 互動入口 3 顆按鈕固定常駐於雙頁籤上方，切換至 I2 不會消失；下方固定「資料來源與系統限制」；零金鑰外洩、JS 語法與 `verify_browser_softmax.py` 誤差 `3.331e-16` 全數通過） |
| 整合 | **I2 靜態保底** | 已完成並通過驗收（SPEC 全數 12 項任務完工） | `static_demo/demo_results.json`、`index.html`（雙分頁切換「分頁 1｜盤後快訊與 5 年預測」／「分頁 2｜示範結果：3 組 RAG＋3 組 ETF」＋底部返回按鈕，內嵌 `<script id="sd">` 離線快照；關掉 Colab 與 `file://` 離線開啟皆正常顯示） |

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
- `rag/qa.py`：R2 法說會 RAG 問答模組（`RAGIndex`、`RAGQAEngine`、`gradio_answer`、CLI；支援目錄或 `rag_index.zip` 載入、強制標籤一致檢查、公司路由、固定出處格式、「文件中沒提到」拒答、`aisuite[groq]` + 429 重試 3 次）。
- `rag/run_eval.py`、`rag/eval_questions.md`：R3 10 題法說會驗收題組、檢索／LLM 批次評估腳本與跨語言偏置分析報告。
- `agent/etf_data.json`、`agent/tools.py`、`agent/__init__.py`：A1 8 檔 ETF 基準資料（2026/10/27）與 5 項白名單試算工具（嚴格 Schema 驗證，無 `eval`/`exec`；`__init__.py` 防止與本機 `site-packages/agent` 衝突）。
- `agent/agent.py`、`agent/routing_eval_report.md`：A2 ETF 試算 Agent（Router LLM 產 JSON → Python `json.loads` 與 `execute_tool_call` 白名單驗證執行 → Responder LLM 整理回答；實機 10/10 通過、越權拒答 2/2 並附合法客觀改問範例）。
- `app.py`、`notebooks/FINAL_tw_invest_gradio.ipynb`、`rag/__init__.py`、`README.md`：A3 四分頁文青雜誌風格 Gradio 整合應用（`01｜法說會 RAG`、`02｜ETF 試算`、`03｜技術與名詞`、`04｜課程脈絡與助教專區`）與 Colab 公開連結啟動筆記本。
- `pipeline/fetch_etf_returns.py`：20 檔白名單 ETF（10 檔被動式含 `009816`/`00929`＋10 檔主動式 `00980A～00989A`）FinMind 免費資料集含息＋分割還原報酬自動計算腳本。
- `static_demo/demo_results.json`、`index.html`：I1–I2 純前端主網頁整合（Colab Gradio 按鈕、資料來源與系統限制、離線保底「示範結果」頁籤與 3 組 RAG＋3 組 ETF 預跑結果）。

---

## 4. 下一個 Session 要立即解決的任務（收尾與加分項目）

1. **回頭調整 `app.py`（Gradio 文青雜誌風 4 分頁網頁）尚有待修改的細節**（依使用者先前交代提醒）。
2. **GitHub Pages 上線、Colab 公開連結填寫與 1 分鐘 YouTube 介紹影片**：
   - `git push` 至 GitHub 並確認 GitHub Pages 開啟正常（`index.html` 上方固定 I1 入口、兩分頁與離線示範正常顯示）。
   - 於 Colab 啟動 `notebooks/FINAL_tw_invest_gradio.ipynb`，取得 `https://xxxx.gradio.live` 後填入 `index.html` 的 `GRADIO_LIVE_URL`。
   - 依需求補齊 `ai_log/` 內各模組之截圖與「我的理解」，以及確認是否取消 `.github/workflows/daily.yml` 每日排程註解。
3. **跨設備提醒（若下個 Session 換到 HT 筆電）**：
   - 確認 Google 雲端硬碟亮綠勾、依需求安裝 `requirements.txt` / `requirements-rag.txt` 後開新對話讀 `AGENTS.md`、`PROGRESS.md`、`log.md`。

*僅供課程作業，非投資建議。*
