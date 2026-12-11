# log.md｜開發與跨設備交接日誌

> 採時間倒序記錄（最新在最上方）。每完成一個任務或切換設備前更新本檔。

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

### 尚未提交（untracked / modified）檔案快照
- 修改：`.gitignore`、`SPEC.md`、`index.html`、`real_data.json`、`.github/workflows/daily.yml`
- 新增：`AGENTS.md`、`PROGRESS.md`、`log.md`、`requirements.txt`、`pipeline/train_softmax.py`、`pipeline/update_web_model.py`、`pipeline/verify_browser_softmax.py`、`docs/p2_feature_label_audit.md`、`docs/p3_train_report.md`、`data/model_weights.json`、`data/train_report.json`
- 其他：`ai_log/predict/screenshots/`（3 張 P1 截圖）、`rag/pdfs/`（R1 前待整頓檔名與檔案）

### 下一階段待辦
- 整理 `rag/pdfs/` 檔名後，進入模組二任務 **R1（法說會 RAG 建索引 `rag/build_index.py`）**。
