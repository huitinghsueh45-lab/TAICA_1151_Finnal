# tw-invest-assistant｜台股盤後快訊＋法說會查證＋ETF 試算

生成式 AI 課程期末專案（興大科管博　薛慧婷　8113026207）。
本專案以 W5「台股盤後快訊」為基礎擴充，**前期作業的 repo、網頁與 Colab 皆未改動**。

## 三個模組
1. 預測：以 5 年資料重訓台灣 50 Softmax 迴歸模型，更新盤後快訊網頁
2. RAG：台積電／聯發科／緯創（加分：緯穎）2026 Q3 法說會資料查證，附頁碼出處
3. ETF 試算：LLM 產生 JSON → Python 白名單驗證執行 → LLM 整理回答

## 與前期作業的差異
新增 5 年重訓、RAG 換成法說會資料、三模組整合（W3、W4、W5、W7、W8 五項整合）。

## 金鑰
FinMind token、Groq API key 不進程式碼。GitHub Actions 用 Secrets，Colab 用 Secrets（Groq 金鑰的 Secret 名稱為 `Groq`）。

## 限制
本專案僅為課程作業，不構成任何投資建議。
