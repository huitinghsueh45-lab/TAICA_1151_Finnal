# tw-invest-assistant｜台股盤後快訊＋法說會查證＋ETF 試算

生成式 AI 課程期末專案（興大科管博　薛慧婷　8113026207）。  
本專案以 W5「台股盤後快訊」為基礎擴充，**前期作業的 repo（`tw-stock-report`）、網頁與 W7／W8 原 Colab 皆未改動**；所有 Colab 檔案皆採 `FINAL_` 開頭複本。

### 線上展示入口（免安裝環境、零前端金鑰）
- **主網頁（GitHub Pages，純前端＋內嵌互動頁籤＋離線保底）**：https://huitinghsueh45-lab.github.io/TAICA_1151_Finnal/
- **互動版 A3（Hugging Face Spaces，Gradio 4 分頁常駐雲端站）**：https://huggingface.co/spaces/huiting45/tw-invest-assistant （直連：https://huiting45-tw-invest-assistant.hf.space）
- **Colab 啟動備援筆記本**：`notebooks/FINAL_tw_invest_gradio.ipynb`

---

## 三大模組總覽

1. **模組一｜5 年重訓 Softmax 預測（P1–P4）**
   - 以 FinMind 近 5 年（含暖機）台灣 50 候選 50 檔資料重訓 Softmax 迴歸（`C = 5e-05`），時間序列切分並保留 10 個交易日空白防止洩漏，已更新 `real_data.json` 與 `index.html` 盤後快訊網頁（瀏覽器端 `inf(x)` 與 Python 誤差 `< 1e-6`）。
2. **模組二｜2026 Q3 法說會 RAG 查證（R1–R3）**
   - 收錄 2330 台積電、2454 聯發科、3231 緯創（加分：6669 緯穎）共 14 份 2026 Q3 法說會與財報 PDF（460 切塊，EmbeddingGemma + FAISS）。
   - 載入索引時強制驗證 `company` 標籤與檔名一致；單公司取 4 段、跨公司／未指定公司每家取 2 段；回答必附 `（出處：公司，檔名，PDF 第 N 頁）`，文件未記載固定答「文件中沒提到」。
3. **模組三｜ETF 試算白名單 Agent（A1–A3）**
   - 流程：**LLM 產出單一工具 JSON → Python 白名單與 Schema 驗證執行（禁止 `eval`/`exec`）→ LLM 整理回答**。
   - 涵蓋 20 檔白名單 ETF（10 檔被動式：`0050、006208、009816、0056、00878、00919、00929、00713、00692、00881`＋10 檔主動式：`00980A～00989A`，規格基準日 `2026/10/27`）與 5 項工具（必做 `dca_simulate`、`get_etf_info`、`clarify`；加分 `compare_fee`、`dividend_estimate`），並提供 `pipeline/fetch_etf_returns.py` 透過 FinMind 免費資料集自動計算含息＋分割還原歷史報酬率。
   - 使用 Groq `openai/gpt-oss-20b`（`reasoning_effort=low`、`max_tokens=2048`，禁止已下架之 `llama-3.1-8b-instant`），遇 429 最多重試 3 次；實機 10 題路由評估通過率 **10/10（100%）**，越權問題（「該買哪檔／明年會漲嗎」）一律拒答並自動提供合法客觀改問範例。
4. **整合與靜態保底（I1–I2）**
   - `index.html` 維持純前端 GitHub Pages（預測與盤後速報，零 API 金鑰），整合 Colab Gradio 入口按鈕與「資料來源與系統限制」區塊。
   - 預先跑好 3 組真實法說會 RAG 問答與 3 組真實 ETF 試算存於 `static_demo/demo_results.json`（並內嵌離線快照），於主網頁新增「**示範結果（離線保底）**」頁籤，確保關閉 Colab 時展示與 1 分鐘影片仍可完整運作。

---

## A3 Gradio 整合架構說明

依 `SPEC.md` 第 3 節 A3 規劃，本專案選擇 **「合併為單一整合 Gradio 應用（文青雜誌風格 4 分頁）」**，由根目錄 `app.py` 統一整合模組二與模組三，並已常駐部署於 Hugging Face Spaces（ZeroGPU Free）：

- **分頁 01：`法說會 RAG 查證`**（2026 Q3 四家公司 14 份 PDF，呼叫 `rag/qa.py`）
- **分頁 02：`ETF 試算 Agent`**（20 檔白名單 ETF，呼叫 `agent/agent.py` 與 `agent/tools.py`）
- **分頁 03：`技術與名詞`**（操作指引、財經名詞辭典、20 檔 ETF 含息歷史報酬參考表）
- **分頁 04：`課程脈絡與助教專區`**（系統架構、Week3–8 課程整合脈絡與助教驗收特例）

此設計透過單一常駐網址（`https://huiting45-tw-invest-assistant.hf.space`）直接串接並內嵌至 GitHub Pages 主網頁 `index.html`，同時保留 Colab 啟動與離線示範雙重保底。

### 啟動方式一：Google Colab（產生公開連結，推薦展示用）

1. 開啟 `notebooks/FINAL_tw_invest_gradio.ipynb`。
2. 於 Colab 左側「鑰匙（Secrets）」新增：
   - `Groq`（必填）：您的 Groq API Key（程式自動對應至 `os.environ["GROQ_API_KEY"] = userdata.get("Groq")`）。
   - `HF_TOKEN`（使用法說會 RAG 分頁時必填）：已同意 `google/embeddinggemma-300m` 授權的 Hugging Face Token。
3. 依序執行 Cell 1～5，複製輸出之 `https://xxxx.gradio.live` 公開連結即可使用。

### 啟動方式二：本機執行（HT Office PC／HT 筆電）

```powershell
# 1. 安裝套件（只裝 aisuite[groq]，勿裝 [all]）
pip install -r requirements-rag.txt

# 2. 設定 Groq API 金鑰（PowerShell，絕不寫入程式碼）
$env:GROQ_API_KEY = "你的_GROQ_API_KEY"

# 3. 啟動雙分頁 Gradio（本機 http://127.0.0.1:7860；加 --share 可產生公開連結）
python app.py --preload-rag
```

---

## 與前期作業的差異

新增 5 年重訓與驗證報告並列比較、RAG 語料換成 2026 Q3 法說會 PDF 並加上標籤一致性防護、ETF 試算加入白名單 Schema 驗證與合法客觀改問引導，並將 W3、W4、W5、W7、W8 五項作業整合為完整系統。

## 金鑰安全

FinMind token（`FINMIND_TOKEN`）、Groq API key（`GROQ_API_KEY`／Colab Secret `Groq`）與 Hugging Face token（`HF_TOKEN`）一律透過環境變數或 Secrets 讀取，絕不進入程式碼、網頁或 log。

## 系統限制與免責聲明

- **預測模組**：準確率僅略高於多數類基準、驗證期約 1 年、超參數 `C` 依驗證期挑選偏樂觀、具台灣 50 倖存者偏差。
- **法說會 RAG**：僅限已建索引之 4 家公司 14 份 2026 Q3 PDF；中英混合語料（如聯發科）於跨語言檢索時可能偏好同語言片段。
- **ETF 試算 Agent**：單工具執行、無對話記憶、報酬率／殖利率為固定假設、不預測未來績效、不提供買賣建議。
- **本專案僅供課程作業，非投資建議。**
