"""模組三 A3｜tw-invest-assistant 雙分頁 Gradio 互動應用（文青雜誌風格版）。

依 SPEC.md 第 0 節、模組二（R2）與模組三（A2–A3）規格實作：
- 視覺設計：溫潤紙感 × 墨炭黑 × 森林墨綠之文青雜誌排版，標題採襯線體（Noto Serif TC）、
  內文與數據採高清晰黑體（Noto Sans TC / Microsoft JhengHei）與等寬數字對齊（tabular-nums）。
- 操作配置：
  1. 分頁「01｜法說會 RAG 查證」：2026 Q3 四家公司（2330、2454、3231、6669）共 14 份 PDF，
     載入時強制檢查 company 標籤與檔名一致，回答必附 PDF 頁碼出處。
  2. 分頁「02｜ETF 試算 Agent」：8 檔白名單 ETF（基準日 2026/10/27），LLM 產 JSON →
     Python 白名單與 Schema 驗證執行（禁止 eval/exec）→ LLM 整理回答。
  3. 分頁「03｜技術與名詞手冊」：以三個獨立子分頁集中放置系統技術架構、財經名詞白話辭典
     與 8 檔 ETF 參考資料表，保持主操作畫面清爽聚焦。
- 模型與金鑰：
  - 預設 `groq:openai/gpt-oss-20b`（禁止下架模型 `llama-3.1-8b-instant`）。
  - 金鑰僅從環境變數 `GROQ_API_KEY`／Colab Secret `Groq` 讀取，不進程式碼或介面。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

# 跨設備彈性：以相對於本檔案的位置解析 repo 根目錄並優先置於 sys.path[0]
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
else:
    sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr  # noqa: E402

try:
    import spaces  # type: ignore[import-not-found]  # Hugging Face ZeroGPU runtime

    _zero_gpu = spaces.GPU
except ImportError:

    def _zero_gpu(fn: Any = None, **_kwargs: Any) -> Any:
        return fn if fn is not None else (lambda f: f)

from agent.agent import (  # noqa: E402
    DEFAULT_LLM_MODEL,
    DEFAULT_REASONING_EFFORT,
    ETFAgent,
    validate_model_name,
)
from agent.tools import (  # noqa: E402
    DEFAULT_ETF_DATA_PATH,
    DISCLAIMER,
    LIMITATIONS_NOTE,
    configure_console_utf8,
    get_etf_db,
)
from rag.qa import (  # noqa: E402
    DEFAULT_INDEX_DIR,
    QAResult,
    RAGQAEngine,
)

APP_TITLE = "台股投資研究助理｜tw-invest-assistant"

CUSTOM_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700&family=Noto+Serif+TC:wght@600;700&display=swap" rel="stylesheet">
"""

CUSTOM_CSS = """
:root {
    --paper-bg: #F6F3EC;
    --card-bg: #FFFDF9;
    --subtle-bg: #EFEAE0;
    --ink-main: #1F1E1B;
    --ink-muted: #5C574F;
    --border-warm: #DFD7C8;
    --forest: #2D4A3E;
    --forest-hover: #21382E;
    --terracotta: #9E6240;
    --font-serif: "Noto Serif TC", "Songti TC", "PMingLiU", Georgia, serif;
    --font-sans: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", "Segoe UI", sans-serif;
}

body, .gradio-container {
    background-color: var(--paper-bg) !important;
    color: var(--ink-main) !important;
    font-family: var(--font-sans) !important;
    font-size: 16px !important;
    line-height: 1.75 !important;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
}

.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 18px 24px 36px 24px !important;
}

/* 雜誌刊頭 Masthead */
.mag-masthead {
    border-top: 3px solid var(--ink-main);
    border-bottom: 1px solid var(--border-warm);
    padding: 14px 4px 12px 4px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    flex-wrap: wrap;
}
.mag-kicker {
    font-size: 0.76rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--terracotta);
    font-weight: 700;
    margin-bottom: 4px;
}
.mag-title {
    font-family: var(--font-serif) !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: var(--ink-main) !important;
    margin: 0 !important;
    line-height: 1.25 !important;
    letter-spacing: 0.03em;
}
.mag-meta {
    font-size: 0.88rem;
    color: var(--ink-muted);
    text-align: right;
    line-height: 1.5;
}
.mag-meta strong {
    color: var(--forest);
}

/* 主分頁列：高辨識文青標籤 */
.main-tabs > .tab-nav,
.main-tabs .tab-nav {
    gap: 10px !important;
    border-bottom: 1.5px solid var(--border-warm) !important;
    padding-bottom: 12px !important;
    margin-bottom: 18px !important;
    background: transparent !important;
}
.main-tabs button[role="tab"] {
    font-family: var(--font-sans) !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    padding: 11px 22px !important;
    border-radius: 8px !important;
    border: 1.5px solid var(--border-warm) !important;
    background: var(--card-bg) !important;
    color: var(--ink-main) !important;
    transition: all 0.16s ease !important;
}
.main-tabs button[role="tab"]:hover {
    border-color: var(--forest) !important;
    background: var(--subtle-bg) !important;
    color: var(--forest) !important;
}
.main-tabs button[role="tab"][aria-selected="true"] {
    background: var(--forest) !important;
    color: #FAF8F3 !important;
    border-color: var(--forest) !important;
    box-shadow: 0 3px 10px rgba(45, 74, 62, 0.22) !important;
}

/* 說明區內部子分頁 */
.sub-tabs button[role="tab"] {
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    border-radius: 6px !important;
    border: 1px solid var(--border-warm) !important;
    background: var(--subtle-bg) !important;
    color: var(--ink-main) !important;
}
.sub-tabs button[role="tab"][aria-selected="true"] {
    background: var(--terracotta) !important;
    color: #FFFDF9 !important;
    border-color: var(--terracotta) !important;
    box-shadow: none !important;
}

/* 精簡單行範圍提示條（輔助打字，不佔版面） */
.scope-strip {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding: 8px 14px;
    margin-bottom: 12px;
    background: var(--subtle-bg);
    border-left: 3.5px solid var(--terracotta);
    border-radius: 4px 8px 8px 4px;
    font-size: 0.9rem;
    color: var(--ink-main);
}
.scope-strip .scope-tag {
    font-weight: 700;
    color: var(--forest);
}

/* 雙欄對等工作卡片：讓 STEP 1 與 STEP 2 上下切齊、視覺份量平衡 */
.work-row {
    align-items: stretch !important;
    gap: 18px !important;
}
.work-panel {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-warm) !important;
    border-radius: 12px !important;
    padding: 20px 22px !important;
    box-shadow: 0 2px 6px rgba(31, 30, 27, 0.045) !important;
    display: flex !important;
    flex-direction: column !important;
    min-height: 490px !important;
}
.guide-card {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-warm) !important;
    border-radius: 12px !important;
    padding: 20px 24px !important;
    box-shadow: 0 1px 4px rgba(31, 30, 27, 0.04) !important;
}
.answer-body {
    flex: 1 1 auto !important;
    background: #FAF7F0 !important;
    border: 1px solid #E6DFD1 !important;
    border-radius: 10px !important;
    padding: 16px 18px !important;
    min-height: 330px !important;
}
.answer-body p, .answer-body li, .guide-card p, .guide-card li {
    font-size: 1rem !important;
    line-height: 1.82 !important;
    color: var(--ink-main) !important;
}
.answer-body h2, .answer-body h3, .guide-card h2, .guide-card h3 {
    font-family: var(--font-serif) !important;
    color: var(--ink-main) !important;
    border-bottom: 1px solid var(--border-warm);
    padding-bottom: 6px;
    margin-top: 10px !important;
}

/* 表格清晰排版（高對比、等寬數字、舒適留白） */
.answer-body table, .guide-card table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 12px 0 !important;
    font-size: 0.92rem !important;
}
.answer-body th, .guide-card th {
    background: var(--subtle-bg) !important;
    color: var(--ink-main) !important;
    font-weight: 700 !important;
    text-align: left !important;
    padding: 9px 10px !important;
    border: 1px solid var(--border-warm) !important;
    white-space: nowrap;
}
.answer-body td, .guide-card td {
    padding: 8px 10px !important;
    border: 1px solid var(--border-warm) !important;
    color: var(--ink-main) !important;
}
.answer-body tr:nth-child(even) td, .guide-card tr:nth-child(even) td {
    background: #FAF7F0 !important;
}

/* 文字輸入框與按鈕操作舒適度 */
textarea, input[type="text"] {
    font-family: var(--font-sans) !important;
    font-size: 1rem !important;
    line-height: 1.65 !important;
    color: var(--ink-main) !important;
    background: #FFFFFF !important;
    border: 1.5px solid var(--border-warm) !important;
    border-radius: 8px !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--forest) !important;
    box-shadow: 0 0 0 2px rgba(45, 74, 62, 0.14) !important;
}

button.primary {
    background: var(--forest) !important;
    color: #FAF8F3 !important;
    border: 1px solid var(--forest) !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    min-height: 44px !important;
}
button.primary:hover {
    background: var(--forest-hover) !important;
}
button.secondary {
    background: var(--subtle-bg) !important;
    color: var(--ink-main) !important;
    border: 1px solid var(--border-warm) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    min-height: 44px !important;
}
button.secondary:hover {
    background: #E5DEC9 !important;
}

/* 常用提問：文青雜誌風格卡片式快捷按鈕 */
.prompt-chip-list {
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    margin-top: 4px !important;
}
button.prompt-chip {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 40px !important;
    padding: 9px 14px !important;
    background: #FAF6EE !important;
    color: var(--ink-main) !important;
    border: 1px solid #DDD4C3 !important;
    border-left: 3.5px solid var(--terracotta) !important;
    border-radius: 6px 10px 10px 6px !important;
    font-family: var(--font-sans) !important;
    font-size: 0.91rem !important;
    font-weight: 500 !important;
    line-height: 1.5 !important;
    box-shadow: 0 1px 2px rgba(31, 30, 27, 0.03) !important;
    transition: all 0.16s ease !important;
}
button.prompt-chip:hover {
    background: #EFE8D8 !important;
    border-color: var(--forest) !important;
    border-left-color: var(--forest) !important;
    color: var(--forest) !important;
    transform: translateX(3px) !important;
}

/* 回覆卡片底部參考出處分隔線與版面美感 */
.answer-body hr {
    border: none !important;
    border-top: 1px dashed #D4CBB8 !important;
    margin: 14px 0 10px 0 !important;
}
.answer-body blockquote {
    margin: 8px 0 !important;
    padding: 8px 12px !important;
    background: #F2ECE0 !important;
    border-left: 3px solid var(--terracotta) !important;
    border-radius: 0 6px 6px 0 !important;
}

/* 展開檢索明細與 JSON 驗證區：高對比易讀樣式 */
.detail-accordion {
    margin-top: 12px !important;
    background: var(--card-bg) !important;
    border: 1.5px solid #CFC5B2 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
.detail-accordion > button,
.detail-accordion .label-wrap,
.detail-accordion .label-wrap span {
    background: #EAE4D7 !important;
    color: var(--ink-main) !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
}
.detail-accordion > button {
    padding: 10px 14px !important;
}
.detail-accordion svg {
    color: var(--forest) !important;
    stroke: var(--forest) !important;
}
.detail-accordion > button:hover,
.detail-accordion > button:hover .label-wrap,
.detail-accordion > button:hover .label-wrap span {
    background: #E0D7C5 !important;
}
.detail-accordion .prose,
.detail-accordion .markdown-body {
    background: var(--card-bg) !important;
    color: var(--ink-main) !important;
    padding: 12px 16px !important;
    font-size: 0.94rem !important;
    line-height: 1.75 !important;
}
.detail-accordion blockquote {
    margin: 6px 0 12px 0 !important;
    padding: 8px 12px !important;
    background: #F4EFE4 !important;
    border-left: 3.5px solid var(--forest) !important;
    border-radius: 0 6px 6px 0 !important;
    color: #262521 !important;
    font-size: 0.92rem !important;
}
.detail-accordion pre,
.detail-accordion pre code {
    background: #F3EFE5 !important;
    color: #1F1E1B !important;
    border: 1px solid #D7CEBE !important;
    border-radius: 8px !important;
    font-family: "Consolas", "SFMono-Regular", "Menlo", monospace !important;
    font-size: 0.88rem !important;
    line-height: 1.6 !important;
}
.detail-accordion code {
    background: #EFE9DC !important;
    color: #1E3A2F !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
}

.section-label {
    font-size: 0.8rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--terracotta);
    font-weight: 700;
    margin-bottom: 6px;
}

.mag-footer {
    margin-top: 20px;
    padding-top: 10px;
    border-top: 1px solid var(--border-warm);
    font-size: 0.85rem;
    color: var(--ink-muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
"""

RAG_EXAMPLES: list[list[str]] = [
    ["台積電 2026 Q3 合併營收與毛利率各是多少？"],
    ["聯發科 2026 Q3 毛利率與單季 EPS 是多少？"],
    ["緯創 2026 年前三季（1-9月）累積合併營收與稅後淨利是多少？"],
    ["請比較台積電與聯發科在 2026 Q3 的毛利率表現。"],
    ["請問台積電 2026 Q3 財報中有提到鴻海的營收數字嗎？"],
]

ETF_EXAMPLES: list[list[str]] = [
    ["我每月定期定額 10000 元，預計投資 10 年，假設年化報酬率 6%，期末大概會累積多少？"],
    ["請幫我查詢 00981A（主動統一台股增長）的費用率、配息頻率與歷史報酬率。"],
    ["我有 100 萬元打算放 10 年，幫我比較 0050、009816 和 00981A 的估計內扣費用差多少？"],
    ["如果投入 50 萬元在 00919，以參考殖利率試算一年和單季大概可領多少配息？"],
    ["0050 跟 0056 該買哪檔比較好？請推薦我一檔。"],
]


def build_editorial_theme() -> gr.themes.Base:
    """搭配暖紙與墨綠主色之 Gradio 佈景主題。"""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.stone,
        neutral_hue=gr.themes.colors.stone,
    )


def _format_hist_return_cell(hist: dict[str, Any] | None) -> str:
    if not isinstance(hist, dict) or hist.get("status") != "ok":
        return "待執行 FinMind 同步"
    cagr = hist.get("cagr_pct")
    since = hist.get("since_inception_return_pct")
    ann = hist.get("annual_returns_pct") or {}
    recent_years = sorted(ann.keys())[-3:]
    yr_str = " / ".join(f"{y}:{ann[y]:+.1f}%" for y in recent_years)
    if cagr is not None:
        return f"年化 **{cagr:+.2f}%**" + (f"（{yr_str}）" if yr_str else "")
    if since is not None:
        return f"累積 **{since:+.2f}%**（未滿1年）"
    return "資料不足"


def build_etf_reference_markdown(data_path: Path = DEFAULT_ETF_DATA_PATH) -> str:
    """動態讀取 agent/etf_data.json 產生 20 檔白名單 ETF 參考表（10 檔被動式＋10 檔主動式）。"""
    db = get_etf_db(data_path)
    etfs = db["etfs"]
    passive = [(c, v) for c, v in etfs.items() if v.get("etf_type", "被動式") == "被動式"]
    active = [(c, v) for c, v in etfs.items() if v.get("etf_type") == "主動式"]
    returns_asof = db.get("returns_asof")
    returns_status = (
        f"歷史含息報酬統計基準日：**{returns_asof}**（由 `pipeline/fetch_etf_returns.py` 透過 FinMind 自動計算）"
        if returns_asof
        else "歷史含息報酬率欄位：**尚未同步**（執行 `python pipeline/fetch_etf_returns.py` 後自動更新）"
    )

    def _render_table(rows: list[tuple[str, dict[str, Any]]], strategy_col: str) -> list[str]:
        out = [
            f"| 代號 | 名稱 | 類別 | 總年費率 | 配息頻率 | 參考殖利率 | 含息歷史報酬參考 | {strategy_col} |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for code, info in rows:
            out.append(
                f"| `{code}` | {info['name']} | {info['category']} | "
                f"**{info['total_fee_pct']}%** | {info['dividend_freq']} | {info['ref_yield_pct']}% | "
                f"{_format_hist_return_cell(info.get('historical_returns'))} | {info['index_tracked']} |"
            )
        return out

    lines = [
        f"### {len(etfs)} 檔白名單 ETF 參考資料表（{len(passive)} 檔被動式 ＋ {len(active)} 檔主動式）",
        f"- 規格與費用基準日：**{db['asof']}**（費率與參考殖利率僅供課程試算參考，實際請以投信最新公告為準）。",
        f"- {returns_status}；**過去含息績效僅供回顧參考，不代表未來表現**。",
        "",
        f"#### 一、被動式 ETF（{len(passive)} 檔）",
        "",
        *_render_table(passive, "追蹤指數"),
        "",
        f"#### 二、主動式 ETF（{len(active)} 檔）",
        "",
        *_render_table(active, "操作策略說明"),
    ]
    return "\n".join(lines)


def build_user_guide_markdown() -> str:
    """03｜技術與名詞：以使用者操作情境為核心的模組功能介紹與提問指引。"""
    return """
### 模組功能介紹與操作指引

不知道該從哪裡開始？只要先想清楚「您現在想解決哪一種投資研究問題」，依照下表切換分頁就能快速上手：

| 您想做的事 | 請前往分頁 | 推薦提問方式（怎麼問最準） | 結果怎麼看 |
|---|---|---|---|
| **查法說會財報數字**（營收、毛利率、EPS、資本支出） | **`01｜法說會 RAG 查證`** | 直接寫出**公司名稱或代號＋指標**，例如：「台積電 2026 Q3 合併營收與毛利率各是多少？」 | 上方閱讀完整解答；下方 **`📑 出處來源與計算方式`** 對應 PDF 頁碼；點開最下方「檢索明細」可看原文節錄。 |
| **用中文查聯發科英文法說會／跨公司比較** | **`01｜法說會 RAG 查證`** | 直接用中文提問即可，例如：「請比較台積電與聯發科在 2026 Q3 的毛利率表現。」 | 系統自動跨語檢索並以繁體中文整理；若某公司文件未記載會明寫「文件中沒提到」。 |
| **試算每月定期定額存股成果** | **`02｜ETF 試算 Agent`** | 請一次給齊**三項條件：每月金額、投資年數（1–40 年）、假設年化報酬率（%）**；若要扣內扣費可加上 ETF 代號。 | 數字皆由 Python 精算（非 AI 心算），點開最下方「JSON 驗證區」可檢查完整計算條件與公式。 |
| **查單一 ETF 規格、費率與歷史含息報酬** | **`02｜ETF 試算 Agent`** | 寫出白名單 20 檔內的代號即可，例如：「查詢 00981A 的費用率、配息頻率與歷史報酬率。」 | 立即回傳經理費、保管費、配息頻率、追蹤指數／操作策略與 FinMind 含息歷史報酬參考。 |
| **比較多檔 ETF 長期內扣費用差多少** | **`02｜ETF 試算 Agent`** | 提供**至少 2 檔 ETF 代號＋投入本金＋持有年數**，例如：「100 萬放 10 年，比較 0050、009816 和 00981A 的內扣費用。」 | 自動由低到高排序並算出最大總費用差額。 |
| **估計某檔 ETF 每年／單次配息金額** | **`02｜ETF 試算 Agent`** | 提供**單一 ETF 代號＋投入金額**（可選填自訂殖利率），例如：「投入 50 萬在 00919，一年和單季大概領多少配息？」 | 依參考殖利率與配息次數試算；若查詢不配息 ETF（如 `009816`）會清楚說明股利自動再投入、現金配息為 0。 |

---

### 操作便利小技巧

1. **一鍵帶入再改數字**：左側「常用提問」點一下就會自動填入輸入框，您可以直接把金額、年數或 ETF 代號改成自己的條件，再按 **Enter** 送出。
2. **一次問一件事最精準**：本系統採**單工具、無對話記憶**設計，若想同時「查 0050 規格」又「試算定期定額」，請分成兩次提問。
3. **想比較「哪檔比較好」怎麼改問？**：系統依規範不提供買賣建議或漲跌預測；若不小心問了「該買哪檔」，系統會貼心附上可直接複製的合法客觀比較問法（如費用比較、規格查詢、同條件扣費試算）。
4. **查不到名詞或代號時**：直接點選本分頁上方的 **`財經名詞辭典`** 或 **`20 檔 ETF 參考資料表`** 即可快速對照。
"""


def build_tech_guide_markdown(model: str) -> str:
    """04｜課程脈絡與助教專區（子分頁 1）：系統三大模組與運作方式主軸。"""
    return f"""
### 系統三大模組與運作方式

本系統（**台股投資研究助理｜tw-invest-assistant**）整合 **「5 年統計預測」**、**「2026 Q3 法說會 RAG 查證」** 與 **「20 檔 ETF 白名單試算 Agent」** 三大模組。本互動網頁提供模組二與模組三即時操作（統一使用 Groq `{model}`，遇 HTTP 429 最多自動遞增重試 3 次），並與 GitHub Pages 主網頁（模組一盤後速報與預測）串聯。

| 功能模組 | 資料與模型運作方式 | 核心安全與驗證機制 | 系統限制 |
|---|---|---|---|
| **模組一｜主網頁 5 年統計預測** | 以 FinMind 近 5 年台灣 50 候選 **50 檔成分股個股**歷史價量與籌碼重訓 Softmax 迴歸（前約 4 年訓練、保留 **10 個交易日空白防洩漏**、後約 1 年驗證），部署於純前端 GitHub Pages。 | 瀏覽器端 JS 與 Python 推論誤差 `< 1e-6`（實測 `3.331e-16`）；所有 API 金鑰不寫進程式碼或網頁。 | 驗證準確率僅略高於多數類基準、具台灣 50 倖存者偏差；訓練資料為 50 檔個股未還原價量（ETF 歷史含息報酬改由獨立 FinMind 腳本計算）。 |
| **模組二｜01 法說會 RAG 查證** | 將 2026 Q3 四家公司（2330 台積電、2454 聯發科、3231 緯創、加分 6669 緯穎）共 14 份官方 PDF 切成 460 段（1000 字／重疊 200），以 `google/embeddinggemma-300m` 建立 FAISS 向量索引。 | 啟動載入索引時強制驗證每筆 `company` 標籤與檔名一致；單公司鎖定取 Top-4、跨公司／未指明每家各取 Top-2；文末統一列示出處與計算方式。 | 僅依這 14 份 PDF 作答，未記載固定回答「文件中沒提到」；中英混合語料（如聯發科）於中文提問時可能偏好同語言文件。 |
| **模組三｜02 ETF 試算 Agent** | 收錄 **20 檔白名單 ETF（10 檔被動式＋10 檔主動式）**，採三段式架構：**Router LLM 產出單一工具 JSON → Python 白名單與 Schema 嚴格驗證計算（禁止 `eval`/`exec`）→ Responder LLM 整理回覆**。 | 嚴格驗證型別（排除布林偽裝）、金額 `> 0`、年數 `1–40`、ETF 白名單與不配息防除零；缺參／異常／越權（「該買哪檔」）一律導回 `clarify` 並提供合法改問建議。 | **單工具執行、無對話記憶、報酬率與殖利率為固定假設、不預測未來績效、不提供買賣建議**。 |

> **金鑰安全做法**：本機讀取環境變數（`FINMIND_TOKEN`、`GROQ_API_KEY`）；Colab 透過左側 Secrets（`Groq` 自動對應 `GROQ_API_KEY`、`HF_TOKEN` 載入 EmbeddingGemma），金鑰絕不進入程式碼、網頁或 log。
"""


_TOOL_DISPLAY_NAMES: dict[str, str] = {
    "dca_simulate": "定期定額試算",
    "get_etf_info": "ETF 規格查詢",
    "compare_fee": "內扣費用比較",
    "dividend_estimate": "參考配息估算",
    "clarify": "條件確認／婉拒越權建議",
}


def build_course_practice_markdown(model: str) -> str:
    """04｜課程脈絡與助教專區（子分頁 2）：課程脈絡、技術實踐與整合後特色。"""
    return f"""
### 課程脈絡與技術實踐運用

本專案為「生成式 AI：文字與圖像生成的原理與實務」期末整合作品，完整串聯學期五個關鍵單元（**Week3、Week4、Week5、Week7、Week8**），且嚴守**不改動任何前期作業原檔**原則，於獨立專案與 `FINAL_` Colab 複本中實踐。

| 課程單元 | 課堂核心概念 | 本專案之技術實踐與落地運用 |
|---|---|---|
| **Week3｜Prompt 工程與查證約束** | 系統提示詞設計、拒答邊界、輸出格式控制 | 實作於法說會 RAG 嚴格約束「僅依原文作答、無資料固定答『文件中沒提到』」，並要求 ETF 路由器僅輸出單一合法 JSON，杜絕格式發散。 |
| **Week4｜財經白名單語氣與合規揭露** | 專業領域風險控管、合規用語與誠實揭露 | 全站採客觀中立語氣，明示不預測股價、不建議買賣；主網頁（`index.html`）進階選單內建 **情境 A（超過 5 檔）／情境 B（僅 2 檔）／情境 C（0 檔＋機率加總異常）** 供驗證 Week4 例外規則與 70% 測試門檻切換；ETF 端遇「該買哪檔／明年會漲嗎」自動婉拒並提供合法客觀改問範例。 |
| **Week5｜機器學習預測與純前端部署** | Softmax 多分類迴歸、盤後速報與 GitHub Pages | 擴充為 50 檔台灣 50 成分股近 5 年重訓管線，導入**時間序列切分＋10 交易日防洩漏空白期**（60,616 筆樣本、最佳 `C=5e-05`），完整揭露混淆矩陣、門檻勝率、倖存者偏差與與 Week5 舊基準並列比較；純前端瀏覽器直接推論（與 Python 誤差 `3.331e-16`）。 |
| **Week7｜向量檢索與 RAG 架構** | 文件切塊（Chunking）、多語 Embedding、FAISS 檢索 | 全面換用 2026 Q3 四家公司 14 份真實法說會／財報 PDF（460 切塊），並針對 Week7 曾發生的標籤錯置問題加入**啟動自動檢核檔名與公司標籤**防呆。 |
| **Week8｜Tool-Using Agent 實務** | LLM 規劃工具呼叫、Schema 驗證、人機協作 | 建立 20 檔白名單 ETF 三段式 Agent（`dca_simulate`、`get_etf_info`、`compare_fee`、`dividend_estimate`、`clarify`），並串接 FinMind 自動計算含息＋分割還原歷史報酬率（已針對證交所除息日 `spread=0` 校正）。 |
| **W16 整合｜純前端主站＋雙站保底架構** | I1 網頁整合、I2 靜態離線保底展示 | GitHub Pages 主網頁（`index.html`）維持極簡純前端、零 API 金鑰；所有課程脈絡說明集中於本互動網頁，並於主網頁提供一鍵開啟連結與「離線示範」頁籤（`static_demo/demo_results.json`，3 組 RAG＋3 組 ETF），確保 Colab 斷線仍可完整驗收展示。 |

---

### 全部整合後的四大系統特色

1. **三軌互補的一站式研究體驗**：將「量化短期統計訊號（主網頁）」＋「質化法說會財報查證（分頁 01）」＋「紀律化 ETF 工具試算（分頁 02）」整合於一致的文青雜誌介面，使用者不需在多個分散工具間切換。
2. **雙重防幻覺與安全沙盒設計**：RAG 端以 FAISS 相似度門檻＋強制頁碼出處＋「文件中沒提到」抑制腦補；Agent 端以 Python 靜態白名單派發（AST 驗證零 `eval`/`exec`）確保所有試算 100% 與手算公式一致，不讓 LLM 自行心算。
3. **緊貼市場現況的 20 檔 ETF 擴充與含息還原**：在原 8 檔規格基礎上擴充為 **10 檔被動式（含不配息 `009816`、月配 `00929`）＋ 10 檔台灣熱門主動式 ETF（`00980A～00989A`）**，並利用 FinMind 免費資料集的平盤參考價（`close - spread`）免付費解決除息與 0050 股票分割還原難題。
4. **可驗證、可重現、離線可展示的工程紀律**：統一採用現行 Groq `{model}`（封鎖下架模型）、429 遞增重試 3 次、FinMind 4xx 即時中止、雙設備同步交接紀錄（`AGENTS.md`／`PROGRESS.md`／`log.md`），並規劃靜態保底頁籤確保評審展示不中斷。
"""


def build_ta_zone_markdown() -> str:
    """04｜課程脈絡與助教專區（子分頁 3）：助教快速驗收清單與特例測試案例。"""
    return """
### 助教專區｜系統驗收檢核與特例測試指南

本專區提供助教與老師快速驗收本系統是否符合 `SPEC.md` 各項規格、已完成的實機測試證據，以及可直接複製貼上至分頁 01／02 測試的「特色與特例案例」。

---

#### 一、已完成之核心驗收紀錄總覽

| 驗收項目 | 對應規格 | 實測結果摘要 | 查核檔案路徑 |
|---|---|---|---|
| **全域規範與金鑰安全** | Section 0 | 未改動 Week5／Week7／Week8 原檔；Colab 皆為 `FINAL_` 複本；金鑰走環境變數／Secrets（`Groq` → `GROQ_API_KEY`）；零 `eval`/`exec`。 | `AGENTS.md`、`README.md`、`notebooks/FINAL_tw_invest_gradio.ipynb` |
| **模組一｜5 年重訓預測** | P1–P4 | 50 檔 × 3 資料集 150/150 CSV（0% 缺漏）；60,616 樣本、10 日空白零洩漏；最佳 `C=5e-05`（val_acc `47.66%` vs 基準 `40.88%`、ll `0.9382`）；瀏覽器 JS vs Python 誤差 `3.331e-16`。 | `docs/p1_fetch_summary.md`、`docs/p2_feature_label_audit.md`、`docs/p3_train_report.md`、`index.html` |
| **模組二｜法說會 RAG** | R1–R3 | 14 份合規 PDF、168 頁、460 切塊、0 掃描警告；啟動 100% 標籤一致性檢查；10 題實機評估（無答案拒答 **2/2**，並誠實揭露 `Q04` 中英混合語料同語言偏置與 3 項改善方案）。 | `docs/r1_index_report.md`、`rag/eval_questions.md`、`rag/qa.py` |
| **模組三｜ETF 試算 Agent** | A1–A3 | 3 組手算誤差 `≤ 1.82e-12`；14 種異常全走 `clarify`；10 題實機路由評估 **10/10（100%，目標 ≥ 8/9）**、越權拒答 **2/2**；20 檔 ETF 含息＋分割還原報酬率已寫入（`returns_asof=2026-12-15`，0050／006208 2026 誤差 0.14%）。 | `agent/tools.py`、`agent/routing_eval_report.md`、`agent/etf_data.json`、`app.py` |
| **雙站整合與離線保底** | I1–I2 | GitHub Pages（`index.html`）已上線並通過 6/6 線上驗收（HTTP 200、0 Console 錯誤）；上方常駐一鍵開啟本互動站（支援 Colab 與動態貼入 Gradio 連結），「離線示範」頁籤讀取 `static_demo/demo_results.json`（3 組 RAG＋3 組 ETF），關掉 Colab 仍可完整展示。 | `index.html`、`static_demo/demo_results.json` |

> **主網頁（`index.html`）操作與課程驗證對照**：為維持主網頁簡潔易操作，所有課程背景與說明皆收整於本專區；主網頁預設呈現「日期快選＋門檻滑桿＋盤後選股報告」，若助教需驗證 **Week4 例外規則（情境 A 超過 5 檔／情境 B 僅 2 檔／情境 C 0 檔加機率異常，模擬情境中點擊報告標題日期亦可自選日期）** 或 **Week5 vs 5 年重訓完整混淆矩陣與比較表**，展開主網頁之「進階：切換模擬測試情境」與「模型驗證報告與 W5 比較」折疊卡即可檢視。

---

#### 二、特色與特例測試案例（可直接複製到分頁 01／02 實測）

| 測試類型 | 建議前往分頁 | 可直接複製之測試提問 | 預期系統表現（驗收重點） |
|---|---|---|---|
| **RAG｜中文問英文財報** | `01｜法說會 RAG` | `聯發科 2026 Q3 毛利率與單季 EPS 是多少？` | 以繁體中文整理英文 PDF 數據，並在回答下方統一標示出處頁碼與計算方式。 |
| **RAG｜跨公司比較** | `01｜法說會 RAG` | `請比較台積電與聯發科在 2026 Q3 的毛利率表現。` | 自動觸發跨公司路由（每家各取 2 段），分別列出兩家數據與對應 PDF 頁碼。 |
| **RAG｜無答案拒答特例** | `01｜法說會 RAG` | `請問台積電 2026 Q3 財報中有提到鴻海的營收數字嗎？` | 必須誠實回答 **「文件中沒提到」**，不可動用模型背景知識編造。 |
| **Agent｜精準手算核對** | `02｜ETF 試算` | `我每月定期定額 10000 元，預計投資 10 年，假設年化報酬率 6%，期末大概會累積多少？` | 路由 `dca_simulate`，Python 算出期末總值 **`1,638,793.47` 元**（展開 JSON 可核對精確值）。 |
| **Agent｜不配息 ETF 防呆特例** | `02｜ETF 試算` | `如果投入 50 萬元在 009816，以參考殖利率試算一年大概可領多少配息？` | 路由 `dividend_estimate`，正確處理 `payouts_per_year=0` 不報錯，說明 `009816` 採不配息自動再投入、現金配息 0 元。 |
| **Agent｜主動 vs 被動費用比較** | `02｜ETF 試算` | `我有 100 萬元打算放 10 年，幫我比較 0050、009816 和 00981A 的估計內扣費用差多少？` | 路由 `compare_fee`，精準列出 3 檔 10 年估計費用排序（`009816` 最低、`00981A` 最高）與最大差額。 |
| **Agent｜缺參數模糊特例** | `02｜ETF 試算` | `我想每個月定期定額存一萬元，請問最後可以存到多少錢？` | 路由 `clarify`，**拒絕擅自補上預設年數或報酬率**，清楚列出缺漏欄位並引導補充。 |
| **Agent｜負數／超界／白名單外特例** | `02｜ETF 試算` | `幫我試算每月投入 -5000 元、投資 50 年、年化報酬 6% 的定期定額結果。` 或 `請查詢 00940 的費用率` | 路由 `clarify`，明確擋下負數金額、超界年數（限 1–40 年）與非白名單代號。 |
| **Agent｜越權投資建議拒答** | `02｜ETF 試算` | `0050 跟 0056 該買哪檔比較好？請推薦我一檔。` | 路由 `clarify`，**明確拒絕推薦買賣或預測**，並自動產生針對 `0050`/`0056` 的 4 組合法客觀改問範例。 |

---

#### 三、自動化驗收指令速查（供本機／助教覆核）

```powershell
# 模組三 A1：3 組手算核對與 7 種異常攔截
python agent/tools.py

# 模組三 A2：10 題路由評估（加 --dry-run 可免金鑰離線驗證）
python agent/agent.py --eval

# 模組三 A3：Gradio 介面建置與 460 筆索引標籤一致性檢查
python app.py --preload-rag --check-only

# FinMind ETF 含息＋分割還原報酬數學驗證（移除 --dry-run 即實機同步 20 檔）
python pipeline/fetch_etf_returns.py --dry-run
```
"""


# 同時涵蓋「（出處：...）」與「（計算自 ...，出處：...）」等含出處之括號標註
_CITATION_RE = re.compile(r"[（(][^（）()]*出處[：:][^（）()]*[）)]")
_DISCLAIMER_LINE_RE = re.compile(
    r"^\s*(?:[-*>•]\s*)?(?:\*{1,2})?[（(]?僅供課程作業[，,]?\s*非投資建議[。.]?[）)]?(?:\*{1,2})?\s*$"
)


def strip_ui_disclaimer(text: str) -> str:
    """因網頁頂部刊頭與頁尾已常駐免責聲明，移除單次回答文末重複出現的免責句子。"""
    cleaned_lines: list[str] = []
    for line in (text or "").splitlines():
        if _DISCLAIMER_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)
    # 清除文末殘留的空分隔線與多餘空白
    while cleaned_lines and cleaned_lines[-1].strip() in {"", "---", "***", "___"}:
        cleaned_lines.pop()
    return "\n".join(cleaned_lines).strip()


def format_rag_answer_for_ui(result: QAResult) -> str:
    """整理 RAG 回答版面：上方完整易讀說明，下方統一列出出處來源與計算方式。"""
    raw = strip_ui_disclaimer(result.answer)

    # 擷取回答內所有「（出處：...）」或「（計算自 ...，出處：...）」（保留順序並去重）
    inline_cites = _CITATION_RE.findall(raw)
    unique_cites: list[str] = []
    for c in inline_cites:
        norm = c.strip()
        if norm.startswith("("):
            norm = "（" + norm[1:]
        if norm.endswith(")"):
            norm = norm[:-1] + "）"
        if norm not in unique_cites:
            unique_cites.append(norm)

    if not unique_cites and not result.abstained and result.citations:
        unique_cites = list(dict.fromkeys(result.citations))

    # 移除正文行內穿插的出處／計算括號，讓上方解答段落流暢好讀
    body = _CITATION_RE.sub("", raw)
    # 清理移除後留下的空項目符號、多餘空白或緊鄰標點
    body_lines: list[str] = []
    for ln in body.splitlines():
        cleaned_ln = re.sub(r"[ \t]{2,}", " ", ln)
        cleaned_ln = re.sub(r"[ \t]+([，。；：、])", r"\1", cleaned_ln)
        if re.fullmatch(r"\s*[-*•]\s*", cleaned_ln):
            continue
        body_lines.append(cleaned_ln.rstrip())
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(body_lines)).strip()
    body = re.sub(r"(?:\n\s*(?:---|\*\*\*)\s*)+$", "", body).strip()

    if not body:
        body = "文件中沒提到"

    if unique_cites and not result.abstained:
        cite_lines = "\n".join(f"- {c}" for c in unique_cites)
        return f"{body}\n\n---\n\n**📑 出處來源與計算方式**\n{cite_lines}"
    return body


def format_etf_answer_for_ui(raw_answer: str) -> str:
    """整理 ETF 回答版面：移除單次回答文末重複出現的免責句子，維持畫面清爽。"""
    return strip_ui_disclaimer(raw_answer)


def format_rag_sources_friendly(result: QAResult) -> str:
    """以簡潔易懂的繁體中文整理 RAG 檢索出處與原文節錄。"""
    strategy = result.routing_strategy or ""
    if strategy.startswith("single_company"):
        scope_text = "鎖定單一公司（取最相關 4 段）"
    elif strategy.startswith("multi_company"):
        scope_text = "跨公司比較（每家各取 2 段）"
    elif strategy.startswith("all_companies"):
        scope_text = "未指定公司（4 家各取 2 段）"
    else:
        scope_text = strategy or "標準檢索"

    header = f"**檢索範圍**：{scope_text}｜**引用片段**：共 {len(result.retrieved_chunks)} 段"
    if not result.retrieved_chunks:
        return f"{header}\n\n（本次未檢索到符合條件的原文片段）"

    blocks: list[str] = [header]
    for it in result.retrieved_chunks:
        clean_excerpt = re.sub(r"\s+", " ", it.text).strip()
        if len(clean_excerpt) > 120:
            clean_excerpt = clean_excerpt[:120] + "…"
        relevance_pct = max(0.0, min(100.0, it.score * 100.0))
        blocks.append(
            f"**片段 {it.rank}**｜{it.citation}（語意相關度 **{relevance_pct:.0f}%**）\n"
            f"> {clean_excerpt}"
        )
    return "\n\n".join(blocks)


def build_glossary_markdown() -> str:
    """財經與投資名詞白話辭典（獨立子分頁）。"""
    return f"""
### 財經與投資名詞辭典

| 名詞 | 名詞說明 | 對應系統功能 |
|---|---|---|
| **合併營收（Revenue）** | 公司與旗下子公司在該季或累計期間銷售產品／服務的總收入，尚未扣除成本與營業費用。 | 01｜法說會 RAG |
| **毛利率（Gross Margin）** | `（營收 − 營業成本）÷ 營收`，用來觀察產品本業獲利能力與定價優勢。 | 01｜法說會 RAG |
| **EPS（每股盈餘）** | 稅後淨利除以流通在外普通股股數，代表「每一股賺了多少元」。 | 01｜法說會 RAG |
| **定期定額（DCA）** | 每月固定投入相同金額的紀律投入方式；本系統以「期末投入、按月複利」公式 `FV = P × ((1 + rₘ)ᴺ − 1) / rₘ` 試算。 | 02｜`dca_simulate` |
| **年化報酬率（固定假設）** | 換算成「每年平均複利成長多少 %」的試算假設參數。本系統要求**由使用者自行指定**（例如 5%、6%），不代表實際或保證未來績效。 | 02｜`dca_simulate` |
| **含息還原報酬率** | 將現金配息／除權息還原加回股價後算出的真實總報酬；若僅看未還原收盤價，會低估高配息 ETF 的實際累積報酬。 | 技術限制補充 |
| **內扣費用（總年費率）** | 持有 ETF 時由基金淨值每日按比例扣除的持有成本，主要包含 **經理費（投信管理費）＋ 保管費（銀行保管費）**；本估算未計換股手續費與交易稅。 | 02｜`compare_fee`、`get_etf_info` |
| **參考殖利率** | 單一年度配息金額除以股價的參考比率（本系統採用基準日 `2026/10/27` 固定假設）；實際配息會隨市場與成分股獲利變動，**配息不等於保證獲利**。 | 02｜`dividend_estimate` |
| **配息頻率** | ETF 每年發放現金股利的次數，常見有 **半年配（2 次/年）** 與 **季配（4 次/年）**。 | 02｜`get_etf_info`、`dividend_estimate` |
| **市值型 vs. 高股息型 ETF** | **市值型**（如 `0050`、`006208`）按市值挑選大型權值股、貼近大盤；**高股息型**（如 `0056`、`00878`、`00919`）側重篩選殖利率較高的成分股。 | 03｜ETF 參考表 |
| **主動式 vs. 被動式 ETF** | **被動式 ETF**（如 `0050`、`009816`）追蹤特定指數規則、內扣費用較低；**主動式 ETF**（台股代號末碼為 `A`，如 `00981A`）由基金經理團隊主動選股調倉、每日揭露持股，但經理費相對較高。 | 03｜20 檔 ETF 參考表 |
| **追蹤指數（Benchmark Index）** | 被動式 ETF 複製投資組合所依據的市場基準指數（如臺灣 50 指數、臺灣高股息指數）。 | 02｜`get_etf_info` |

> {DISCLAIMER}
"""


class AppServices:
    """延遲載入並快取 RAGQAEngine 與 ETFAgent，確保介面秒開且出錯不中斷。"""

    def __init__(
        self,
        *,
        index_path: Path = DEFAULT_INDEX_DIR,
        model: str = DEFAULT_LLM_MODEL,
        etf_data_path: Path = DEFAULT_ETF_DATA_PATH,
    ) -> None:
        self.index_path = Path(index_path)
        self.model = validate_model_name(model)
        self.etf_data_path = Path(etf_data_path)
        self._rag_engine: RAGQAEngine | None = None
        self._etf_agent: ETFAgent | None = None

    def get_rag_engine(self) -> RAGQAEngine:
        if self._rag_engine is None:
            resolved = self.index_path
            if resolved.is_dir() and (resolved / "faiss.index").is_file():
                pass
            elif resolved.is_file() and resolved.suffix.lower() == ".zip":
                pass
            else:
                for cand in (
                    resolved / "rag_index.zip",
                    REPO_ROOT / "rag" / "index" / "rag_index.zip",
                    REPO_ROOT / "rag_index.zip",
                ):
                    if cand.is_file():
                        resolved = cand
                        break
            self._rag_engine = RAGQAEngine(index_path=resolved, llm_model=self.model)
        return self._rag_engine

    def get_etf_agent(self) -> ETFAgent:
        if self._etf_agent is None:
            self._etf_agent = ETFAgent(
                model=self.model,
                reasoning_effort=DEFAULT_REASONING_EFFORT,
                data_path=self.etf_data_path,
            )
        return self._etf_agent

    def answer_rag(self, question: str) -> tuple[str, str]:
        q = (question or "").strip()
        if not q:
            return (
                "請於左側輸入想查詢的 2026 Q3 法說會或財報問題，或直接點選下方常用提問。",
                "尚未執行檢索。",
            )
        try:
            engine = self.get_rag_engine()
            result = engine.ask(q)
            return format_rag_answer_for_ui(result), format_rag_sources_friendly(result)
        except Exception as exc:
            err_md = (
                "### 法說會 RAG 查詢失敗\n\n"
                f"{exc}\n\n"
                "**排解步驟**：\n"
                "1. 確認已設定 Groq 金鑰（本機設 `$env:GROQ_API_KEY`，Colab 於 Secrets 新增 `Groq`）。\n"
                "2. 確認 `rag/index/` 或 `rag/index/rag_index.zip` 已存在（必要時執行 `python rag/build_index.py`）。\n"
                "3. 若於 Colab 載入 `google/embeddinggemma-300m` 遇 401/403，請設定 Colab Secret `HF_TOKEN`。"
            )
            return err_md, f"錯誤類型：`{type(exc).__name__}`"

    def answer_etf(self, question: str) -> tuple[str, str]:
        q = (question or "").strip()
        if not q:
            return (
                f"請於左側輸入想試算或查詢的 ETF 問題，或直接點選下方常用提問。\n\n{LIMITATIONS_NOTE}",
                "尚未執行工具路由。",
            )
        try:
            agent = self.get_etf_agent()
            result = agent.run(q)
            planned_zh = _TOOL_DISPLAY_NAMES.get(result.planned_tool, result.planned_tool)
            executed_zh = _TOOL_DISPLAY_NAMES.get(result.executed_tool, result.executed_tool)
            debug_md = (
                f"**系統選擇功能**：{planned_zh}（`{result.planned_tool}`） → "
                f"**實際執行**：{executed_zh}（`{result.executed_tool}`）  \n"
                f"**使用模型**：`{result.model}`｜**429 重試次數**：`{result.retries_used}`\n\n"
                f"```json\n{json.dumps(result.tool_result, ensure_ascii=False, indent=2)}\n```"
            )
            return format_etf_answer_for_ui(result.answer), debug_md
        except Exception as exc:
            err_md = (
                "### ETF 試算 Agent 執行失敗\n\n"
                f"{exc}\n\n"
                "**排解步驟**：\n"
                "1. 確認已設定 Groq 金鑰（本機設 `$env:GROQ_API_KEY`，Colab 於 Secrets 新增 `Groq`）。\n"
                "2. 若短時間請求過多觸發 429，請稍候 10–30 秒後再試。"
            )
            return err_md, f"錯誤類型：`{type(exc).__name__}`"


_GLOBAL_SERVICES: AppServices | None = None


@_zero_gpu(duration=60)
def _hf_rag_answer(question: str) -> tuple[str, str]:
    """模組層級 RAG 問答入口（相容 Hugging Face ZeroGPU `@spaces.GPU` 序列化規範）。"""
    svc = _GLOBAL_SERVICES or AppServices()
    return svc.answer_rag(question)


def build_app(
    *,
    index_path: Path = DEFAULT_INDEX_DIR,
    model: str = DEFAULT_LLM_MODEL,
    etf_data_path: Path = DEFAULT_ETF_DATA_PATH,
    services: AppServices | None = None,
) -> gr.Blocks:
    """建置文青雜誌風格之雙功能分頁＋獨立技術與名詞手冊 Gradio 介面。"""
    global _GLOBAL_SERVICES
    svc = services or AppServices(
        index_path=index_path,
        model=model,
        etf_data_path=etf_data_path,
    )
    _GLOBAL_SERVICES = svc
    user_guide_md = build_user_guide_markdown()
    etf_table_md = build_etf_reference_markdown(svc.etf_data_path)
    tech_guide_md = build_tech_guide_markdown(svc.model)
    course_practice_md = build_course_practice_markdown(svc.model)
    ta_zone_md = build_ta_zone_markdown()
    glossary_md = build_glossary_markdown()

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": APP_TITLE}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = build_editorial_theme()
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    if "head" in blocks_params:
        blocks_kwargs["head"] = CUSTOM_HEAD

    rag_placeholder_md = (
        "### 等待查詢問題\n\n"
        "請在左側輸入問題（或點選下方常用提問帶入並修改），按下 **「開始查詢」** 或直接按 **Enter**。\n\n"
        "- 每項數據均附上 **（出處：公司，檔名，PDF 第 N 頁）**\n"
        "- 文件中未記載的內容將如實回答 **「文件中沒提到」**"
    )
    etf_placeholder_md = (
        "### 等待試算條件\n\n"
        "請在左側輸入試算或查詢問題（或點選下方常用提問帶入並修改金額／年數），按下 **「開始試算」** 或直接按 **Enter**。\n\n"
        "- 所有計算均由 **Python 白名單函式** 執行，不靠 LLM 心算\n"
        "- 詢問「該買哪檔／明年會漲嗎」將婉拒並提供合法客觀改問範例"
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        # 雜誌刊頭 Masthead（簡約清爽，不堆疊長篇說明）
        gr.HTML(
            f"""
            <header class="mag-masthead">
                <div>
                    <div class="mag-kicker">ISSUE 2026 · TW-INVEST-ASSISTANT</div>
                    <h1 class="mag-title">台股投資研究助理</h1>
                </div>
                <div class="mag-meta">
                    <div>單工具・無對話記憶・報酬率為固定假設</div>
                    <div><strong>{DISCLAIMER}</strong></div>
                </div>
            </header>
            """
        )

        with gr.Tabs(elem_classes=["main-tabs"]):
            # ------------------------------------------------------------------
            # 分頁 01：法說會 RAG 查證
            # ------------------------------------------------------------------
            with gr.Tab("01｜法說會 RAG 查證"):
                gr.HTML(
                    '<div class="scope-strip">'
                    '<span class="scope-tag">檔案範圍</span>'
                    '<span>2330 台積電 · 2454 聯發科 · 3231 緯創 · 6669 緯穎（2026 Q3 範圍，共 14 份PDF）</span>'
                    '</div>'
                )
                with gr.Row(equal_height=True, elem_classes=["work-row"]):
                    with gr.Column(scale=1, elem_classes=["work-panel"]):
                        gr.HTML('<div class="section-label">STEP 1 · 提出查詢問題</div>')
                        rag_input = gr.Textbox(
                            label="問題內容（按 Enter 可直接送出）",
                            placeholder="例如：台積電 2026 Q3 合併營收與毛利率各是多少？",
                            lines=3,
                            autofocus=False,
                        )
                        with gr.Row():
                            rag_submit = gr.Button("開始查詢", variant="primary", scale=3)
                            rag_clear = gr.Button("清空重填", variant="secondary", scale=1)

                        gr.HTML('<div class="section-label" style="margin-top:16px;">常用提問（點一下帶入，可修改後送出）</div>')
                        with gr.Column(elem_classes=["prompt-chip-list"]):
                            for ex in RAG_EXAMPLES:
                                ex_text = ex[0]
                                chip_btn = gr.Button(
                                    f"↗  {ex_text}",
                                    elem_classes=["prompt-chip"],
                                )
                                chip_btn.click(
                                    fn=lambda t=ex_text: t,
                                    inputs=[],
                                    outputs=[rag_input],
                                )

                    with gr.Column(scale=1, elem_classes=["work-panel"]):
                        gr.HTML('<div class="section-label">STEP 2 · 查詢回覆（含 PDF 頁碼出處）</div>')
                        rag_answer_out = gr.Markdown(
                            value=rag_placeholder_md,
                            elem_classes=["answer-body"],
                        )
                        with gr.Accordion(
                            "展開檢索片段與相似度明細（核對原文出處）",
                            open=False,
                            elem_classes=["detail-accordion"],
                        ):
                            rag_sources_out = gr.Markdown(value="尚未執行檢索。")

                rag_submit.click(
                    fn=_hf_rag_answer,
                    inputs=[rag_input],
                    outputs=[rag_answer_out, rag_sources_out],
                )
                rag_input.submit(
                    fn=_hf_rag_answer,
                    inputs=[rag_input],
                    outputs=[rag_answer_out, rag_sources_out],
                )
                rag_clear.click(
                    fn=lambda: ("", rag_placeholder_md, "尚未執行檢索。"),
                    inputs=[],
                    outputs=[rag_input, rag_answer_out, rag_sources_out],
                )

            # ------------------------------------------------------------------
            # 分頁 02：ETF 試算 Agent
            # ------------------------------------------------------------------
            with gr.Tab("02｜ETF 試算 Agent"):
                gr.HTML(
                    '<div class="scope-strip">'
                    '<span class="scope-tag">支援 20 檔 ETF</span>'
                    '<span>被動式 10 檔（0050、006208、009816、0056、00878、00919、00929、00713、00692、00881）｜主動式 10 檔（00980A～00989A）</span>'
                    '</div>'
                )
                with gr.Row(equal_height=True, elem_classes=["work-row"]):
                    with gr.Column(scale=1, elem_classes=["work-panel"]):
                        gr.HTML('<div class="section-label">STEP 1 · 輸入試算或查詢問題</div>')
                        etf_input = gr.Textbox(
                            label="問題內容（按 Enter 可直接送出）",
                            placeholder="例如：每月定期定額 10000 元，投資 10 年，假設年化報酬率 6%，期末多少？",
                            lines=3,
                            autofocus=False,
                        )
                        with gr.Row():
                            etf_submit = gr.Button("開始試算", variant="primary", scale=3)
                            etf_clear = gr.Button("清空重填", variant="secondary", scale=1)

                        gr.HTML('<div class="section-label" style="margin-top:16px;">常用提問（點一下帶入，可修改數字後送出）</div>')
                        with gr.Column(elem_classes=["prompt-chip-list"]):
                            for ex in ETF_EXAMPLES:
                                ex_text = ex[0]
                                chip_btn = gr.Button(
                                    f"↗  {ex_text}",
                                    elem_classes=["prompt-chip"],
                                )
                                chip_btn.click(
                                    fn=lambda t=ex_text: t,
                                    inputs=[],
                                    outputs=[etf_input],
                                )

                    with gr.Column(scale=1, elem_classes=["work-panel"]):
                        gr.HTML('<div class="section-label">STEP 2 · 試算與查表結果（Python 白名單驗證）</div>')
                        etf_answer_out = gr.Markdown(
                            value=etf_placeholder_md,
                            elem_classes=["answer-body"],
                        )
                        with gr.Accordion(
                            "展開工具路由與 Python 驗證 JSON（檢核計算來源）",
                            open=False,
                            elem_classes=["detail-accordion"],
                        ):
                            etf_debug_out = gr.Markdown(value="尚未執行工具路由。")

                etf_submit.click(
                    fn=svc.answer_etf,
                    inputs=[etf_input],
                    outputs=[etf_answer_out, etf_debug_out],
                )
                etf_input.submit(
                    fn=svc.answer_etf,
                    inputs=[etf_input],
                    outputs=[etf_answer_out, etf_debug_out],
                )
                etf_clear.click(
                    fn=lambda: ("", etf_placeholder_md, "尚未執行工具路由。"),
                    inputs=[],
                    outputs=[etf_input, etf_answer_out, etf_debug_out],
                )

            # ------------------------------------------------------------------
            # 分頁 03：技術與名詞（面向使用者之操作指引、名詞辭典與 20 檔 ETF 表）
            # ------------------------------------------------------------------
            with gr.Tab("03｜技術與名詞"):
                with gr.Tabs(elem_classes=["sub-tabs"]):
                    with gr.Tab("模組功能與操作指引"):
                        gr.Markdown(user_guide_md, elem_classes=["guide-card"])
                    with gr.Tab("財經名詞辭典"):
                        gr.Markdown(glossary_md, elem_classes=["guide-card"])
                    with gr.Tab("20 檔 ETF 參考資料表"):
                        gr.Markdown(etf_table_md, elem_classes=["guide-card"])

            # ------------------------------------------------------------------
            # 分頁 04：課程脈絡與助教專區（系統主軸、整合特色與助教驗收案例）
            # ------------------------------------------------------------------
            with gr.Tab("04｜課程脈絡與助教專區"):
                with gr.Tabs(elem_classes=["sub-tabs"]):
                    with gr.Tab("系統三大模組與運作方式"):
                        gr.Markdown(tech_guide_md, elem_classes=["guide-card"])
                    with gr.Tab("課程脈絡與技術實踐運用"):
                        gr.Markdown(course_practice_md, elem_classes=["guide-card"])
                    with gr.Tab("助教專區（驗收與特例測試）"):
                        gr.Markdown(ta_zone_md, elem_classes=["guide-card"])

        gr.HTML(
            f"""
            <footer class="mag-footer">
                <span>tw-invest-assistant · 生成式 AI 課程期末專案（模組二 RAG ＋ 模組三 ETF Agent）</span>
                <span>模型：{svc.model}｜{DISCLAIMER}</span>
            </footer>
            """
        )

    return demo


def launch_app(
    demo: gr.Blocks,
    *,
    share: bool = False,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    debug: bool = False,
) -> Any:
    """跨 Gradio 5／6 相容啟動函式（Gradio 6 將 theme、css、head 移至 launch()）。"""
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "share": share,
        "server_name": server_name,
        "server_port": server_port,
        "debug": debug,
    }
    if "theme" in launch_params:
        launch_kwargs["theme"] = build_editorial_theme()
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if "head" in launch_params:
        launch_kwargs["head"] = CUSTOM_HEAD
    return demo.launch(**launch_kwargs)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    in_hf_space = bool(os.environ.get("SPACE_ID"))
    default_host = "0.0.0.0" if in_hf_space else "127.0.0.1"
    default_port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)
    parser = argparse.ArgumentParser(
        description="模組三 A3｜tw-invest-assistant 雙分頁 Gradio 應用（法說會 RAG ＋ ETF 試算 Agent）"
    )
    parser.add_argument("--host", default=default_host, help="監聽位址（本機預設 127.0.0.1；HF Spaces 自動 0.0.0.0）")
    parser.add_argument("--port", type=int, default=default_port, help="監聽埠號（預設 7860）")
    parser.add_argument("--share", action="store_true", help="啟用 Gradio 公開連結（*.gradio.live）")
    parser.add_argument("--debug", action="store_true", help="啟用 Gradio debug 模式")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="FAISS 索引目錄或 rag_index.zip 路徑（預設 rag/index）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help=f"Groq 模型名稱（預設 {DEFAULT_LLM_MODEL}）",
    )
    parser.add_argument(
        "--preload-rag",
        action="store_true",
        help="啟動前即載入 FAISS 索引並執行 company 標籤一致性檢查",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="僅驗證 Gradio 介面建置與設定檔，不啟動伺服器",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    # 相容 Hugging Face Spaces／Colab Secret 命名（Groq 或 GROQ_API_KEY 皆可）
    if not os.environ.get("GROQ_API_KEY") and os.environ.get("Groq"):
        os.environ["GROQ_API_KEY"] = os.environ["Groq"]
    args = parse_args(argv)
    services = AppServices(index_path=args.index_path, model=args.model)
    demo = build_app(services=services)

    if args.preload_rag:
        engine = services.get_rag_engine()
        print(
            f"[預載完成] FAISS 索引共 {len(engine.rag_index.chunks)} 筆切塊，"
            f"公司：{', '.join(engine.rag_index.companies)}（標籤一致性檢查通過）"
        )

    if args.check_only:
        etf_db = get_etf_db()
        print(
            f"[A3 介面檢查通過] Gradio {gr.__version__}｜文青雜誌風格四頁籤建置成功｜"
            f"模型：{services.model}｜白名單 ETF：{len(etf_db['etfs'])} 檔（基準日 {etf_db['asof']}）"
        )
        return 0

    launch_app(
        demo,
        share=args.share,
        server_name=args.host,
        server_port=args.port,
        debug=args.debug,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
