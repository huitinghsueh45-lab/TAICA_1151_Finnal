# AGENTS.md｜跨 Session／跨設備 AI 協作入口規範

> 專案：`tw-invest-assistant`（`TAICA_1151_Finnal`）  
> 需求唯一依據：`SPEC.md`（若本檔與對話衝突，以 `SPEC.md` 為準）

---

## 1. 新 Session／換電腦啟動必讀順序

1. `AGENTS.md`（本檔：全域紅線與工作規則）
2. `PROGRESS.md`（目前進度、定案參數、已產出檔案與下一步立即任務）
3. `log.md`（歷次 Session 異動與驗收紀錄）
4. `SPEC.md`（執行當前任務前必重讀第 0 節與該任務規格）
5. 若需追溯舊對話細節，再查閱已同步的 `製作檔/transcript.jsonl`（若已匯出）

---

## 2. 不可違反之全域規則（承接 `SPEC.md` 第 0 節）

1. **不得改動前期作業**：不得對 W5 repo（`tw-stock-report`）、W7／W8 原 Colab 寫入；只在本 repo 與 `FINAL_` 開頭的 Colab 複本工作。
2. **金鑰不進程式碼／網頁／log**：
   - 本機 FinMind Token 僅從環境變數 `FINMIND_TOKEN` 讀取（每台設備獨立設定）。
   - Colab Groq 金鑰的 Secret 名稱為 `Groq`，須對應：`os.environ["GROQ_API_KEY"] = userdata.get('Groq')`。
3. **每次只交付一個任務**：依 `SPEC.md` 第 5 節順序（`P1→P2→P3→P4` → `R1→R2→R3` → `A1→A2→A3` → `I1→I2`），未經要求不提前修改下一階段或受保護檔案（如 P1–P3 期間不動 `index.html`、`real_data.json`、`update_daily.py`、`.github/workflows/`）。
4. **交付必備輸出**：變更檔案清單、執行方式、驗收結果，以及「紀錄提醒」（Prompt 摘要、應截圖畫面、使用者自寫「我的理解」重點；AI **不得代寫「我的理解」**）。
5. **用詞與誠實揭露**：維持 W4 白名單風格並附「僅供課程作業，非投資建議」；結果不如預期時照實揭露，不為好看調參、挑樣本或改標籤。
6. **外部 API 錯誤處理**：FinMind 遇 4xx／403 立即停止並回報，嚴禁重試；Groq 遇 429 最多重試 3 次（間隔遞增）。

---

## 3. 雙設備開發規範（HT Office PC ↔ HT 筆電）

- **路徑**：程式內一律以 `Path(__file__).resolve().parent.parent` 解析專案根目錄，禁止寫死磁碟機或絕對路徑（例如 `F:\...`）。
- **環境一致性**：共用根目錄 `requirements.txt`；所有檔案讀寫指定 `encoding="utf-8"`；抽樣與訓練固定隨機種子（預設 `seed=42`）。
- **切換前檢查**：
  1. 本輪收工前更新 `PROGRESS.md` 與 `log.md`。
  2. 視需要將本機最新 `transcript.jsonl` 複製更新至 `製作檔/transcript.jsonl`（`製作檔/` 已列入 `.gitignore`，僅靠 Google Drive 同步，不推上 GitHub）。
  3. 完成必要的 `git commit`（`AGENTS.md`、`PROGRESS.md`、`log.md` 納入 Git；`data/raw/` 與 `製作檔/` 已忽略）。
  4. 確認 Google 雲端硬碟同步完成（亮綠勾）再關機或切換至另一台設備。
- **切換後檢查**：
  1. 確認目標資料夾同步完成（亮綠勾）。
  2. 首次在該設備執行前跑一次 `pip install -r requirements.txt`。
  3. 用 Antigravity 開啟專案資料夾、開新對話並指示先閱讀 `AGENTS.md`、`PROGRESS.md`、`log.md`。
