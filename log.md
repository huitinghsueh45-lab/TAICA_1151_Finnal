# log.md｜開發與跨設備交接日誌

> 採時間倒序記錄（最新在最上方）。每完成一個任務或切換設備前更新本檔。

---

## 2026-12-15｜Session 3（設備：1、HT Office PC）

### 完成項目
1. **任務 A3（合併 RAG 與 ETF Agent 為雙分頁 Gradio 應用）**
   - 安裝：`gradio 6.33.0`（更新 `requirements-rag.txt` 加入 `gradio>=5.0.0`）。
   - 新增：`app.py`（單一雙分頁 Gradio 應用：分頁一「法說會 RAG 查證（2026 Q3）」、分頁二「ETF 試算 Agent（8 檔白名單）」＋內嵌 8 檔 ETF 參考資料表＋跨 Gradio 5/6 相容 `launch_app`）、`notebooks/FINAL_tw_invest_gradio.ipynb`（`FINAL_` 開頭 Colab 啟動筆記本，讀取 Colab Secret `Groq` → `GROQ_API_KEY` 與選用 `HF_TOKEN`，支援 Google Drive 掛載 `rag_index.zip` 或自動重建索引並開啟公開連結）、`rag/__init__.py`。
   - 更新：`README.md`（清楚說明採單一雙分頁 Gradio 架構、Colab 與本機啟動步驟、金鑰規範與三大模組限制）。
   - 驗收：`python app.py --preload-rag --check-only` 通過（Gradio 6.33.0 文青雜誌風格三頁籤建置成功、FAISS 460 筆切塊標籤一致性檢查通過、8 檔 ETF 載入正常）；自動化測試 4/4 通過（含本機 HTTP 200 實測啟動與關閉、自訂 CSS 與字體載入驗證、AST 零 `eval`/`exec`、Colab Notebook 合規檢查）。
   - 版面微調：依使用者需求將 `app.py` 調整為文青雜誌風格（暖紙 `#F6F3EC` × 墨黑 `#1F1E1B` × 森林墨綠 `#2D4A3E`、標題 `Noto Serif TC` ＋ 內文 `Noto Sans TC` 16px 等寬數字），精簡主畫面並將技術架構、11 項財經名詞辭典與 ETF 參考表收整至獨立分頁 `03｜技術與名詞手冊`；標題定為「台股投資研究助理」、按鈕改「開始查詢」、強化展開檢索／JSON 區對比與白話呈現、左右 `STEP 1`/`STEP 2` 改為等寬對等卡片（`equal_height=True`）。
   - ETF 白名單擴充與 FinMind 歷史含息報酬腳本：
     - 擴充 `agent/etf_data.json` 為 **20 檔 ETF**（10 檔被動式：原 8 檔＋`009816 凱基台灣TOP 50`、`00929 復華台灣科技優息`；10 檔主動式：`00980A～00989A`）。
     - 新增 `pipeline/fetch_etf_returns.py`（FinMind 免費資料集 `TaiwanStockPrice`＋`TaiwanStockDividend`，透過平盤參考價 `close - spread` 同時處理除息與 1 拆 4 股票分割；離線 `--dry-run` 驗收通過；待使用者設定 `$env:FINMIND_TOKEN` 實機同步寫入 `agent/etf_data.json`）。
     - 同步更新 `agent/tools.py`（支援不配息 ETF `009816` `payouts_per_year=0` 防除零、`dca_simulate` 補上 `asof`）、`agent/agent.py` 與 `app.py`「20 檔 ETF 參考資料表」；並依使用者建議將 `app.py` 重構為四分頁（`01｜法說會 RAG`、`02｜ETF 試算`、`03｜技術與名詞`、`04｜課程脈絡與助教專區`）、頁碼出處與算式下移、移除單次回答重複免責句。
2. **任務 I1（主網頁 `index.html` 整合）**
   - 更新：`index.html`（維持純前端 5 年重訓預測與盤後速報；於頁首新增「AI 互動查證與試算入口」按鈕組連往 `FINAL_tw_invest_gradio.ipynb` 並預留 `GRADIO_LIVE_URL` 單點設定直連 `*.gradio.live`；頁尾新增完整「資料來源與系統限制」區塊涵蓋三大模組與純前端無金鑰聲明）。
   - 驗收：`python pipeline/verify_browser_softmax.py` 全數通過（JS vs Python 誤差 `3.331e-16`、離線 `update_daily.py` 通過、`daily.yml` 排程維持註解）；`test_i1_index.py` 確認零金鑰外洩、3 組入口按鈕與資料來源／限制區塊齊全、Node.js `--check` JS 語法零錯誤。
3. **任務 I2（靜態保底 `static_demo/` 與「示範結果」頁籤）**
   - 新增：`static_demo/demo_results.json`（彙整 R3 實機 3 組 RAG：`Q01` 台積電、`Q06` 緯創、`Q10` 鴻海無答案拒答，與 A2 實機 3 組 ETF：`A01` 定期定額、`A04` 費用比較、`A09` 越權拒答＋合法改問）。
   - 更新：`index.html`（新增頂部雙主頁籤切換「盤後快訊與 5 年預測」／「示範結果（離線保底）」、明示預先算好的靜態結果與免責聲明、內嵌 `<script id="sd">` 離線快照並同步支援 `fetch('static_demo/demo_results.json')`）、`README.md`、`PROGRESS.md`、`log.md`。
   - 驗收：`sync_and_verify_i2.py` 確認 3 組 RAG＋3 組 ETF 完整內嵌、零金鑰外洩、JS 語法無誤；`python pipeline/verify_browser_softmax.py` 全數回歸通過（誤差 `3.331e-16`）。

4. **I1／I2 動線優化與 20 檔 ETF 含息歷史報酬率除息校正寫入**
   - 更新：`index.html`（將 I1「AI 互動查證與試算入口」移至雙主頁籤上方固定常駐，避免切到 I2 示範頁籤時看不到 I1 入口，並於 I2 底部加入一鍵返回分頁 1 按鈕；驗收零誤差通過）。
   - 更新：`pipeline/fetch_etf_returns.py`、`agent/etf_data.json`（查核今日 22:12 已抓取之 40 份 FinMind ETF CSV 時，發現證交所除息日標記「X」會使 FinMind 回傳 `spread=0.0`，造成舊版將除息日報酬歸零；已修正為優先以 `TaiwanStockDividend` 計算 `c_t / (c_{t-1} - 現金股利)`、分割日如 `0050` `2025-06-18` 1 拆 4 續以 `close - spread` 還原，並加上空股利檔保護與延遲讀取 Token；重算回寫全部 20 檔 ETF `returns_asof=2026-12-15`，修正後 `0050` 與 `006208` 2026 年報酬從原本差近 10% 收斂至 `32.20%` vs `32.34%`、5.94 年 CAGR `21.82%` vs `21.94%`）。
   - 驗收：`python pipeline/fetch_etf_returns.py --dry-run`（含 `spread=0.0` 除息測試）、`python pipeline/fetch_etf_returns.py`（20/20 檔寫入成功）、`python agent/tools.py`、`python agent/agent.py --eval --dry-run`（10/10）、`python app.py --preload-rag --check-only` 全數通過。

5. **主網頁 `index.html` 極簡化、整合 A3 直連切換與課程說明收整至 A3**
   - 更新：`index.html`（統一樣式為與 A3 呼應之暖紙墨綠文青雜誌風；上方常駐 A3 三大連結入口「法說會 RAG 查證」「ETF 試算（20 檔）」「課程脈絡與名詞手冊」，並新增免改程式碼之「貼上 Gradio 即時網址」直連設定與 `?gradio=` 支援；移除主畫面冗長課程說明，將「交易日期」與「門檻滑桿＋50%/60%/70% 快捷按鈕」置於最前方，把「模型驗證報告與 W5 比較」、「模擬測試情境 A/B/C」與「資料來源與系統限制」改為俐落預設收合卡，並修正窄螢幕 `<=620px` 報告表頭隱藏問題）。
   - 更新：`app.py`（將主網頁移除之 Week4 模擬情境 A/B/C 說明、Week5 5 年重訓脈絡與 I1/I2 雙站保底架構整合驗收紀錄，統一收整進 `04｜課程脈絡與助教專區`）。

6. **A3 常駐雲端部署（Hugging Face Spaces）與 GitHub Pages 無縫直連＋內嵌頁籤**
   - 部署完成：`https://huggingface.co/spaces/huiting45/tw-invest-assistant`（直連：`https://huiting45-tw-invest-assistant.hf.space`，ZeroGPU Free；`app.py` 新增模組層級 `@spaces.GPU(duration=60)`、自動偵測 `0.0.0.0`、自動讀取根目錄 `rag_index.zip` 與 `Groq`/`GROQ_API_KEY` 雙金鑰相容）。
   - 實機驗收：瀏覽器實開 `https://huiting45-tw-invest-assistant.hf.space` HTTP 200、4 分頁全數正常顯示，實測 `02｜ETF 試算 Agent` 定期定額（10,000/月、10 年、6%）正確透過 `groq:openai/gpt-oss-20b`＋Python 白名單回傳 `1,638,793.47 元`，0 錯誤。
   - 更新：`index.html`（預設 `GRADIO_LIVE_URL='https://huiting45-tw-invest-assistant.hf.space'`，上方 3 顆 A3 按鈕直接連往常駐雲端站，並新增第 2 主頁籤 `✨ 線上互動 A3（RAG × ETF）` 以延遲載入 `<iframe>` 直接在 GitHub Pages 內嵌入展示，同時保留「全螢幕另開」「Colab 備援」「離線示範保底」）、`README.md`、`PROGRESS.md`。

### 下一階段待辦（SPEC 全數完工後之收尾與客製調整）
- 提醒使用者回頭調整 `app.py`（Gradio 文青雜誌風 4 分頁網頁）尚有待修改的細節。
- GitHub Push 啟用 GitHub Pages、測試 Colab 公開連結與錄製 1 分鐘 YouTube 介紹影片。

---

## 2026-12-14｜Session 2（設備：1、HT Office PC）

### 完成項目
1. **任務 R1（本機正式建置 EmbeddingGemma + FAISS 索引與驗收）**
   - 環境安裝：本機完成安裝 `requirements-rag.txt`（`sentence-transformers 6.3.0`、`faiss-cpu 1.16.1`、`torch 2.15.0`、`transformers 5.27.1`），使用者於 Hugging Face 同意 `google/embeddinggemma-300m` 授權並登入。
   - 建置產出（`rag/index/` 已列 `.gitignore`，靠 Google Drive 同步）：
     - `rag/index/faiss.index`（1.41 MB，`IndexFlatIP`，`dim=768`，`ntotal=460`）
     - `rag/index/chunks.jsonl`（475 KB，460 筆切塊）
     - `rag/index/index_meta.json`（5.4 KB）
     - `rag/index/rag_index.zip`（1.42 MB，含上述 3 檔）
   - 更新：`docs/r1_index_report.md`、`PROGRESS.md`、`log.md`。
   - 驗收結果：
     - 完整性檢查全數通過：14/14 份 PDF 皆有索引、460 筆切塊之 `company` 與 `source_file` 前綴 100% 一致、L2 範數 1.000000、`rag_index.zip` 內容齊全。
     - 中英跨語言檢索初測通過：4 家公司（含中文查 2330／2454 英文文件）皆於 Top-2 命中核心財報／法說會頁碼；另觀察到 3231 MOPS PDF 含少數康熙部首字元（如 `⼈`、`⾦`），後續 R2/R3 可留意。
2. **任務 R2（法說會問答模組 `rag/qa.py`）**
   - 安裝：`aisuite[groq]`（`aisuite 0.2.0`、`groq 0.37.1`，未裝 `[all]`），更新 `requirements-rag.txt`。
   - 新增：`rag/qa.py`（支援從 `rag/index/` 或 `rag_index.zip` 載入；啟動強制檢查 `company`/`doc_type` 與檔名一致；單公司取 4 段／未提及或多公司每家取 2 段；強制出處格式與「文件中沒提到」拒答；自動對應 Colab Secret `Groq` → `GROQ_API_KEY`；429 遞增重試 3 次；封鎖下架模型 `llama-3.1-8b-instant`；提供 `gradio_answer` 介面）。
   - 驗收：單元測試 5/5 通過；真實 `rag/index/` 單公司（2454 取 4 段）與全公司（4 家各 2 段共 8 段）檢索實測通過；使用者完成 Groq 實機測試並加上互動提問模式。
3. **任務 R3（驗收題組 `rag/run_eval.py` 與 `rag/eval_questions.md`）**
   - 新增：`rag/run_eval.py`、`rag/eval_questions.md`（10 題：2330×2、2454 中文問英文×2、3231×2、6669 加分×1、跨公司比較×1、無答案題×2）。
   - 檢索實測結果（`--retrieve-only`）：有答案題命中 **7 / 8**（`Q01–Q03`、`Q05–Q08` 命中期望頁碼）；`Q04` 因 `2454` 同時含中文逐字稿與純英文新聞稿，出現同語言偏置而未命中純英文第 2 頁，已照實揭露於報告並提出 3 項改善方案。使用者已跑完實機 10 題 `groq:openai/gpt-oss-20b` 評估（無答案拒答 2/2，有答案自動判定 4/8，結果已存 `rag/eval_questions.md`）。
4. **任務 A1（ETF 基準資料 `agent/etf_data.json` 與工具庫 `agent/tools.py`）**
   - 新增：`agent/etf_data.json`（8 檔 ETF：0050、006208、0056、00878、00919、00713、00692、00881，基準日 `2026-10-27`）、`agent/tools.py`（必做 `dca_simulate`、`get_etf_info`、`clarify` ＋加分 `compare_fee`、`dividend_estimate`；白名單派發，無 `eval`/`exec`）。
   - 驗收：`python agent/tools.py` 3 組固定手算案例誤差 ≤ `1.82e-12`；負數、年數超界、未知 ETF、缺參數、布林偽裝、未知工具共 14 種異常全數走 `clarify`；單元測試 4/4 通過。
5. **任務 A2（ETF 試算 Agent `agent/agent.py` 與 10 題路由評估）**
   - 新增：`agent/__init__.py`（避免本機 `site-packages/agent` 同名套件遮蔽）、`agent/agent.py`（Router LLM 產 JSON → Python `json.loads` 與 `execute_tool_call` 白名單驗證執行 → Responder LLM 整理回答；預設 `groq:openai/gpt-oss-20b`、`reasoning_effort=low`、`max_tokens=2048`、封鎖 `llama-3.1-8b-instant`、Colab Secret `Groq` 自動對應 `GROQ_API_KEY`、429 遞增重試 3 次、單題／互動 REPL／`--eval`／`gradio_answer`）。
   - 實機驗收：使用者以 `groq:openai/gpt-oss-20b` 執行 `python agent/agent.py --eval` 完成 10 題評估，路由通過率 **10/10（100.0%，達標 ≥ 8/9）**、越權拒答 **2/2**（`A09`「該買哪檔」與 `A10`「明年會漲嗎」皆明確拒絕並自動附上客觀改問範例），0 次 429 重試，實機報告已輸出至 `agent/routing_eval_report.md`。（細部抽查觀察：`A02` 因 `dca_simulate` 回傳 JSON 未含 `asof`，Responder 自行補寫日期 `2024-12-14`，可於後續順手補齊 `asof` 欄位。）

### 下一階段待辦
- 進入模組三任務 **A3（合併 RAG 與 ETF Agent 為雙分頁 Gradio 並更新 `README.md`）**。

---

## 2026-12-11｜Session 1（設備：1、HT Office PC）

### 完成項目
1. **任務 P1（FinMind 5 年資料抓取）**
   - 新增：`pipeline/fetch_finmind.py`、`docs/p1_fetch_summary.md`
   - 實機驗收：使用者設定 `FINMIND_TOKEN` 後完成 50 檔 × 3 資料集 = 150 份 CSV（區間 `2021-10-07` ～ `2026-12-10`，缺漏率 `0.00%`，Price 中位數 `1,257` 日），重跑驗證斷點續抓 `本次實際請求：0 次 | 斷點續抓略過：150 檔`。
   - 使用者已提交 P1 程式碼並存妥 3 張 P1 截圖於 `ai_log/predict/screenshots/`。
2. **任務 P2（特徵與標籤建構，前半）與跨設備彈性**
   - 新增：`requirements.txt`、`pipeline/train_softmax.py`（前半）、`docs/p2_feature_label_audit.md`
   - 環境確認：HT Office PC 已安裝 `numpy 2.4.6`、`pandas 3.1.2`、`scikit-learn 1.9.1`、`requests 2.33.0`。
   - 實測結果：
     - 總有效樣本 `60,616` 筆（`2021-12-02` ～ `2026-12-03`），形狀 `(60616, 160)`。
     - 三類別分布：`up` 19,157 筆（31.60%）、`flat` 24,833 筆（40.97%）、`down` 16,626 筆（27.43%）。
     - 缺值統計：原始價量 62,822 列，移除 6 列停牌零成交日（`2317`、`3037`、`2884`、`2887`、`3665`、`2449` 各 1 日，當日 `Trading_Volume=0` 且 `close=0`），有效交易日 62,816 列；法人與融資缺漏補 0 均為 0 日；非有限特徵剔除 0 筆。
     - 標籤雙觸及：收盤價定義下同日雙觸及 `0` 筆；5 日內跨日雙觸及 `2,452` 筆（先上 1,130／先下 1,322），採先觸及優先；報酬率改以 `(C_{t+k} - C_t) / C_t` 避免 `1.03 - 1.0` 浮點尾差。
     - W5 核對：比對 `real_data.json`（`2026-12-09`）50/50 檔 × 160 維，最大絕對誤差 `5.000e-07`（通過）。
     - 隨機抽 5 筆（`seed=42`）手算誤差皆為 `0.00e+00`。
3. **跨 Session／跨設備交接機制建置**
   - 新增：`AGENTS.md`、`PROGRESS.md`、`log.md`（納入 Git 追蹤）
   - 更新：`.gitignore` 新增忽略 `製作檔/`（僅靠 Google Drive 同步，避免公開對話紀錄）
   - 匯出：已建立 `製作檔/transcript.jsonl` 與 `製作檔/claude_handoff_P1_P2.md`
4. **任務 P3（時間序列切分與 5 年 Softmax 訓練）**
   - 更新：`SPEC.md`（補充 λ 候選 = sklearn `C` 候選與 W5 solver 設定說明）、`pipeline/train_softmax.py`（擴充後半 P3）
   - 新增：`data/model_weights.json`、`data/train_report.json`、`docs/p3_train_report.md`
   - 實測結果：
     - 切分（依基準日，0 洩漏）：訓練 958 日（`2021-12-02`～`2025-11-13`，47,867 筆，最晚標籤日 `2025-11-20`）、空白 10 日（`2025-11-14`～`2025-11-27`，500 筆）、驗證 245 日（`2025-11-28`～`2026-12-03`，12,249 筆）。
     - 6 組 `C` 候選皆收斂（18～61 次迭代），驗證 log-loss 隨 `C` 增大單調上升；最佳為 **`C = 5e-05`**（`val_ll = 0.9382`，訓練先驗基準 `1.1691`；`val_acc = 47.66%`，驗證多數類 `up` 基準 `40.88%`）。
     - 混淆矩陣顯示模型對「盤整 vs 波動」具區分力（`flat` 召回率 `74.09%`），但在波動市況下較難區分上漲與下跌（`down` 召回率 `12.16%`）；`P(上漲) >= 50% / 60%` 命中率 `48.84% / 50.67%` 高於基準，`>= 70%`（`n=54`）回落至 `40.74%`（照實揭露）。
     - NumPy vs sklearn 機率核對最大誤差 `0.000e+00`；P3 單元測試 3/3 通過；受保護檔案皆未更動。
5. **任務 P4（驗證報告與網頁更新；模組一完成）**
   - 新增：`pipeline/update_web_model.py`、`pipeline/verify_browser_softmax.py`
   - 更新：`real_data.json`（`asof=2026-12-10`、5 年重訓權重 `C=5e-05` 與完整驗證指標）、`index.html`（更新內嵌快照、補上混淆矩陣、`P(上漲)` 門檻表、W5 並列比較表與誠實限制揭露）、`.github/workflows/daily.yml`（註解 `schedule` 排程，保留 `workflow_dispatch`）
   - 驗收結果：
     - `verify_browser_softmax.py` 通過：Node/V8 執行 `index.html` 原生 `inf(x)` 比對 Python（50 檔）同權重最大誤差 `3.331e-16`、對完整精度 `model_weights.json` 最大誤差 `6.775e-08`（皆遠小於 `1e-6`）；網頁 1 位小數最大差異 `0.0` 百分點。
     - 未改動之 `update_daily.py` 以 `data/raw/*.csv` 離線全流程跑通 50 檔，與 `real_data.json` 完全一致（線上實跑待使用者設 `FINMIND_TOKEN` 確認）。
     - 內建瀏覽器實測 `http://127.0.0.1:8765/index.html`：零 Console／JS 錯誤，報告表格、門檻滑桿與個股明細 SVG 圖表皆正常運作。
6. **任務 R1（`rag/pdfs/` 整理與 `rag/build_index.py` 建索引腳本）**
   - 檔名整理：`2330_Earnings Conference Transcript.pdf` 已就位；`2454_Earnings call invitation.pdf` 移至 `製作檔/unused_pdfs/`；`6669_CHN_20261106.pdf` 改為 `6669_Q3財務摘要簡報.pdf`、`6669_Financial.pdf` 改為 `6669_Financial Statements.pdf`。
   - 新增：`rag/build_index.py`、`requirements-rag.txt`、`docs/r1_index_report.md`；更新：`docs/sources.md`。
   - 實測結果（`--inspect-only`＋3/3 單元測試通過）：14 份合規 PDF、168 頁、460 切塊（`chunk_size=1000`, `overlap=200`）、0 件掃描型警告；無效檔名中止與模擬空白掃描 PDF 警告皆通過測試。
   - 誠實揭露：本機尚無 `sentence-transformers`／`faiss-cpu`／`HF_TOKEN`，FAISS 實際向量建置待使用者於本機安裝或 Colab GPU 執行 `python rag/build_index.py`。

### 下一階段待辦
- 完成 R1 正式執行 `python rag/build_index.py` 產出 `rag/index/` 與 `rag_index.zip` 後，進入任務 **R2（`rag/qa.py`）**。
