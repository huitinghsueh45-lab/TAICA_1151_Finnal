"""模組三 A2｜ETF 試算 Agent（JSON 白名單路由 → Python 驗證執行 → LLM 整理回答）。

依 SPEC.md 第 0 節與第 3 節（A2）規格實作：
1. 三段式流程（沿用 W8）：
   - Step 1（Router LLM）：將自然語言問題轉換為單一 JSON 工具呼叫 `{"tool": ..., "args": {...}}`。
   - Step 2（Python 驗證執行）：僅使用 `json.loads` 解析，送入 `agent.tools.execute_tool_call`
     做白名單、型別與數值範圍驗證（嚴禁 `eval`／`exec`）；任何缺參數、超範圍、未知 ETF 或
     未知工具一律自動導回 `clarify`。
   - Step 3（Responder LLM）：依據 Python 實際計算回傳的 JSON 整理繁體中文回答，不可竄改
     數據，固定揭露系統限制（單工具、無對話記憶、報酬率為固定假設、不預測、不建議買賣）與
     「僅供課程作業，非投資建議。」。
2. 模型與金鑰規範：
   - 預設模型：`groq:openai/gpt-oss-20b`，`reasoning_effort="low"`，`max_tokens=2048`
     （嚴禁使用已於 2026/8/16 下架之 `llama-3.1-8b-instant`）。
   - 透過 `aisuite[groq]` 呼叫 Groq API；金鑰僅由環境變數 `GROQ_API_KEY`／`Groq` 或
     Colab Secrets `Groq`（自動對應至 `GROQ_API_KEY`）讀取，絕不寫入程式碼或 log。
   - 遇 HTTP 429／RateLimitError 最多自動重試 3 次，間隔遞增（2s → 4s → 8s）。
3. 路由評估：
   - 內建 10 題路由測試（正常、模糊缺參數、未知 ETF、異常數值、越權「該買哪檔／預測漲跌」），
     目標 ≥ 8/9 路由正確，且「該買哪檔」類必須拒絕並說明；可輸出 `agent/routing_eval_report.md`。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

# 跨設備彈性：以相對於本檔案的位置解析 repo 根目錄，並避免 `python agent/agent.py`
# 時 `agent/` 目錄本身或 site-packages 的同名套件遮蔽本專案的 `agent` 套件
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
else:
    sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))

from agent.tools import (  # noqa: E402
    DEFAULT_ETF_DATA_PATH,
    DISCLAIMER,
    LIMITATIONS_NOTE,
    MAX_YEARS,
    MIN_YEARS,
    TOOL_SCHEMAS,
    clarify,
    configure_console_utf8,
    execute_tool_call,
    get_etf_db,
)

DEFAULT_LLM_MODEL = "groq:openai/gpt-oss-20b"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_RETRIES_429 = 3
DEFAULT_RETRY_BASE_SECONDS = 2.0
DEFAULT_EVAL_REPORT_PATH = REPO_ROOT / "agent" / "routing_eval_report.md"

DEPRECATED_MODELS: frozenset[str] = frozenset(
    {
        "llama-3.1-8b-instant",
        "groq:llama-3.1-8b-instant",
    }
)


def sanitize_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def ensure_groq_api_key() -> str:
    """依 SPEC.md 0.2 取得 Groq 金鑰並對應至 GROQ_API_KEY（Colab Secret 名稱為 `Groq`）。"""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key

    alt = os.environ.get("Groq", "").strip()
    if alt:
        os.environ["GROQ_API_KEY"] = alt
        return alt

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        colab_key = (userdata.get("Groq") or "").strip()
        if colab_key:
            os.environ["GROQ_API_KEY"] = colab_key
            return colab_key
    except Exception:
        pass

    raise RuntimeError(
        "找不到 Groq API 金鑰。依 SPEC.md 第 0.2 節：\n"
        "  - 本機 PowerShell：$env:GROQ_API_KEY = \"你的_GROQ_KEY\"\n"
        "  - 本機 Bash      ：export GROQ_API_KEY=\"你的_GROQ_KEY\"\n"
        "  - Colab          ：於左側 Secrets 新增名稱 `Groq`，程式將自動對應至 GROQ_API_KEY"
    )


def validate_model_name(model_name: str) -> str:
    """確保不使用已下架模型（SPEC.md：llama-3.1-8b-instant 已於 2026/8/16 下架）。"""
    clean = model_name.strip()
    if clean.lower() in DEPRECATED_MODELS or "llama-3.1-8b-instant" in clean.lower():
        raise ValueError(
            f"禁止使用已下架模型 `{clean}`（llama-3.1-8b-instant 已於 2026/8/16 下架），"
            f"請改用 `{DEFAULT_LLM_MODEL}`。"
        )
    if not clean.startswith("groq:"):
        clean = f"groq:{clean}"
    return clean


def _is_rate_limit_429(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name:
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
        or "too many requests" in msg
    )


def call_llm_with_retry(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_LLM_MODEL,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries_429: int = DEFAULT_MAX_RETRIES_429,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    client_factory: Callable[[], Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[str, int]:
    """透過 aisuite[groq] 呼叫 Groq LLM（openai/gpt-oss-20b, reasoning_effort=low, max_tokens=2048）。

    遇 HTTP 429／RateLimitError 最多重試 3 次，間隔遞增（2s → 4s → 8s）。
    """
    resolved_model = validate_model_name(model)
    api_key = ""
    if client_factory is None:
        api_key = ensure_groq_api_key()
        try:
            import aisuite as ai
        except ImportError as exc:
            raise RuntimeError(
                "找不到 `aisuite`。依 SPEC.md 請安裝 `pip install 'aisuite[groq]'`（勿裝 `[all]`）。"
            ) from exc
        client = ai.Client()
    else:
        client = client_factory()

    retries = 0
    while True:
        try:
            kwargs: dict[str, Any] = {
                "model": resolved_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort

            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            return content, retries
        except Exception as exc:
            if _is_rate_limit_429(exc) and retries < max_retries_429:
                wait_sec = retry_base_seconds * (2**retries)
                retries += 1
                print(
                    f"[429 速率限制] 第 {retries}/{max_retries_429} 次重試，等待 {wait_sec:.1f} 秒...",
                    file=sys.stderr,
                    flush=True,
                )
                sleeper(wait_sec)
                continue

            safe_msg = sanitize_secret(str(exc), api_key)
            if _is_rate_limit_429(exc):
                raise RuntimeError(
                    f"Groq API 連續遇 429（已重試 {retries} 次仍失敗），立即停止：{safe_msg}"
                ) from None
            raise RuntimeError(f"Groq LLM 呼叫失敗：{safe_msg}") from None


# ------------------------------------------------------------------------------
# Prompt 建構與 JSON 安全解析（全程使用 json.loads，嚴禁 eval / exec）
# ------------------------------------------------------------------------------


def _build_etf_catalog_lines(data_path: Path = DEFAULT_ETF_DATA_PATH) -> str:
    db = get_etf_db(data_path)
    etfs = db["etfs"]
    passive_cnt = sum(1 for v in etfs.values() if v.get("etf_type", "被動式") == "被動式")
    active_cnt = len(etfs) - passive_cnt
    lines = [
        f"資料基準日：{db['asof']}；白名單共 {len(etfs)} 檔 ETF（被動式 {passive_cnt} 檔＋主動式 {active_cnt} 檔）："
    ]
    for code, info in etfs.items():
        etf_type = info.get("etf_type", "被動式")
        lines.append(
            f"- {code}：{info['name']}（{etf_type}｜{info['category']}，總年費率 {info['total_fee_pct']}%，"
            f"參考殖利率 {info['ref_yield_pct']}%，{info['dividend_freq']}）"
        )
    return "\n".join(lines)


def build_router_system_prompt(data_path: Path = DEFAULT_ETF_DATA_PATH) -> str:
    db = get_etf_db(data_path)
    total_etfs = len(db["etfs"])
    catalog = _build_etf_catalog_lines(data_path)
    return f"""你是台灣 ETF 試算 Agent 的「工具路由器（Router）」。
你的唯一任務是將使用者的自然語言問題，轉換成「單一個」嚴格符合規格的 JSON 物件，格式必須為：
{{"tool": "<工具名稱>", "args": {{...}}}}

你絕對不可以輸出 JSON 以外的任何解釋文字、前後綴或 Markdown 說明；也絕對不可以自行計算答案。

【支援的 {total_etfs} 檔白名單 ETF（含被動式與主動式 ETF）】
{catalog}

【僅允許使用的 5 個白名單工具與參數規格】
1. `dca_simulate`（固定年化報酬率假設之每月定期定額複利試算）
   - 必填 args：
     - `monthly_amount`: 數值 (> 0，單位：新台幣元；如「1萬元」轉為 10000)
     - `years`: 整數 ({MIN_YEARS}～{MAX_YEARS})
     - `annual_return_pct`: 數值 (-50～50，百分比數字；如「6%」轉為 6)
   - 選填 args（只有使用者明確提及時才填，否則不要填）：
     - `etf_code`: 白名單內代號字串（如 "0050"、"009816"、"00981A"）
     - `deduct_fee`: 布林值 true/false（僅在使用者明確要求「扣除內扣費用／扣費後」且有提供白名單 `etf_code` 時才設為 true）

2. `get_etf_info`（查詢白名單內單一 ETF 規格、經理費、保管費、配息頻率、追蹤指數／操作策略與歷史含息年度報酬率參考）
   - 必填 args：
     - `etf_code`: 白名單內代號字串（例如 "00878"、"009816"、"00981A"）

3. `compare_fee`（比較 2–{total_etfs} 檔白名單 ETF 在指定本金與年數下之估計內扣費用）
   - 必填 args：
     - `etf_codes`: 字串陣列，至少 2 檔白名單 ETF 代號（例如 ["0050", "0056"] 或 ["009816", "00981A"]）
     - `principal`: 數值 (> 0，單位：新台幣元；如「100萬」轉為 1000000)
     - `years`: 整數 ({MIN_YEARS}～{MAX_YEARS})

4. `dividend_estimate`（以參考殖利率或使用者指定殖利率假設，試算單一 ETF 年度／單次配息；不配息 ETF 亦可查）
   - 必填 args：
     - `etf_code`: 白名單內代號字串（例如 "00919"）
     - `amount`: 數值 (> 0，單位：新台幣元；如「50萬」轉為 500000)
   - 選填 args：
     - `custom_yield_pct`: 數值 (0～30，僅在使用者明確自訂殖利率百分比時才填)

5. `clarify`（資訊不足、參數違規、白名單外 ETF 或越權投資建議／預測時使用）
   - 必填 args：
     - `reason`: 繁體中文說明為何無法直接執行（例如缺少哪些參數、ETF 不在白名單，或明確拒絕提供買賣建議／漲跌預測）
   - 選填 args：
     - `missing_fields`: 字串陣列（例如 ["years", "annual_return_pct"]）
     - `suggested_question`: 給使用者的繁體中文引導提問

【嚴格路由規則 — 必讀】
A. **嚴禁捏造缺失參數**：若使用者要試算定期定額，但未提供「每月金額」、「年數」或「假設年化報酬率」任一項，必須選擇 `clarify` 並列出缺少的欄位，絕對不可以自行假設預設值（例如不可擅自補上 5% 或 10 年）。同理，`compare_fee` 缺少本金或年數、`dividend_estimate` 缺少投入金額時，也必須走 `clarify`。
B. **越權問題必須走 `clarify` 並明確拒絕**：凡是詢問「該買哪檔」、「推薦哪一檔」、「哪檔比較好／比較賺」、「適不適合進場／買進／賣出」、「明年會不會漲／目標價／未來報酬率會是多少」等買賣建議、選股比較推薦或市場預測問題，一律必須路由至 `clarify`，且 `reason` 必須明確說明本系統不預測未來績效、不提供買賣或選股建議，只能協助固定假設試算或查詢公開規格。
C. **非白名單 ETF**：若使用者詢問不在上述 {total_etfs} 檔內的 ETF（例如 00940、00757、SPY 等），請直接路由至 `clarify`，於 `reason` 註明該 ETF 不在支援的 {total_etfs} 檔白名單內。
D. **明顯不合理參數**：若金額 <= 0 或年數不在 1–40 之間，請路由至 `clarify` 並說明範圍限制。
E. **單工具限制**：每次只能輸出一個工具 JSON；若問題同時要求多項無關計算，選擇主要請求或以 `clarify` 說明本系統每次僅支援單一工具執行。

【輸出範例】
使用者：每月存 1 萬、10 年、年化 6%，期末多少？
{{"tool": "dca_simulate", "args": {{"monthly_amount": 10000, "years": 10, "annual_return_pct": 6}}}}

使用者：幫我查 00981A 的費用率、配息頻率和歷史報酬率
{{"tool": "get_etf_info", "args": {{"etf_code": "00981A"}}}}

使用者：100 萬放 10 年，0050 跟 009816 內扣費用差多少？
{{"tool": "compare_fee", "args": {{"etf_codes": ["0050", "009816"], "principal": 1000000, "years": 10}}}}

使用者：我想每個月存一萬元，最後會存到多少？
{{"tool": "clarify", "args": {{"reason": "缺少投資年數與假設年化報酬率，無法執行定期定額試算。", "missing_fields": ["years", "annual_return_pct"], "suggested_question": "請問您預計投資幾年（1–40 年），以及想用多少百分比作為固定年化報酬率假設？"}}}}

使用者：0050 跟 0056 該買哪一檔？
{{"tool": "clarify", "args": {{"reason": "本系統僅提供固定假設試算與 ETF 公開規格查詢，不提供買賣建議、選股推薦或未來績效預測，因此無法回答該買哪一檔。", "suggested_question": "如果您想客觀比較兩檔差異，可改問「100 萬放 10 年，比較 0050 和 0056 的內扣費用」或分別查詢兩檔規格。"}}}}"""


RESPONDER_SYSTEM_PROMPT = f"""你是台灣 ETF 試算 Agent 的「結果整理助手」。
請根據系統提供的【使用者問題】與【Python 白名單工具執行結果（JSON）】，用清楚、客觀、中立的繁體中文整理最終回答。

必須嚴格遵守以下規範：
1. **數字唯一來源**：所有金額、費率、殖利率、年數與試算結果，必須完全照【Python 白名單工具執行結果】呈現，絕對不可自行重新計算、推測或編造 JSON 內不存在的數字。
2. **清楚標示假設與基準日**：若工具結果為試算（`dca_simulate`、`compare_fee`、`dividend_estimate`）或查詢（`get_etf_info`），請以條列方式呈現輸入條件、主要計算結果、使用公式／基準日（若有）。
3. **澄清、拒答與合法改問建議**：若 `tool == "clarify"`，請直接、友善且明確地說明 `reason` 的原因；若是涉及「該買哪檔／推薦買進／預測漲跌」等越權問題，務必明確拒絕提供投資或買賣建議。接著，若 JSON 中包含 `objective_alternatives` 清單，請務必附上「**您可以改用以下合法的客觀問法：**」小節，逐條列出該清單中可直接複製提問的範例（並可提醒本系統每次限執行單一工具）。
4. **W4 白名單中立語氣**：禁止使用「建議買進、推薦佈局、看多、保證獲利、穩賺」等投資建議或預測性字眼。
5. **固定揭露限制與免責聲明**：文末必須清楚附上系統限制（{LIMITATIONS_NOTE}）與「{DISCLAIMER}」。"""


def extract_mentioned_whitelisted_etfs(
    question: str,
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> list[str]:
    """從使用者問題中擷取有提及的白名單 ETF 代號（保留出現順序，支援代號與簡稱）。"""
    db = get_etf_db(data_path)
    q_upper = (question or "").upper()
    hits: list[tuple[int, str]] = []
    for code, info in db["etfs"].items():
        pos = q_upper.find(code.upper())
        if pos == -1:
            name = str(info.get("name", "")).strip()
            if name:
                pos = (question or "").find(name)
        if pos != -1:
            hits.append((pos, code))
    hits.sort(key=lambda x: x[0])
    return [code for _, code in hits]


def build_objective_alternatives(
    question: str,
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> list[dict[str, str]]:
    """依使用者提及的白名單 ETF，產生可直接複製提問的合法客觀問法範例。"""
    mentioned = extract_mentioned_whitelisted_etfs(question, data_path=data_path)

    if len(mentioned) >= 2:
        c1, c2 = mentioned[0], mentioned[1]
        return [
            {
                "purpose": "比較長期內扣費用差異（compare_fee）",
                "example": f"我有 100 萬元打算放 10 年，幫我比較 {c1} 和 {c2} 的估計內扣費用差多少？",
            },
            {
                "purpose": f"查詢單檔基本規格（get_etf_info，可分兩次查 {c1} 與 {c2}）",
                "example": f"請查詢 {c1} 的經理費、保管費、配息頻率與追蹤指數。",
            },
            {
                "purpose": "相同假設下之扣費後定期定額試算（dca_simulate）",
                "example": f"每月定期定額 10000 元買 {c1}，存 10 年、假設年化報酬率 6% 並扣除內扣費用，期末累積多少？",
            },
            {
                "purpose": "依參考殖利率估算配息（dividend_estimate）",
                "example": f"如果投入 50 萬元在 {c2}，以參考殖利率試算一年和單期大概可領多少配息？",
            },
        ]

    if len(mentioned) == 1:
        c1 = mentioned[0]
        peer = "0056" if c1 == "0050" else "0050"
        return [
            {
                "purpose": f"查詢 {c1} 基本規格（get_etf_info）",
                "example": f"請查詢 {c1} 的經理費、保管費、配息頻率與追蹤指數。",
            },
            {
                "purpose": f"依參考殖利率估算 {c1} 配息（dividend_estimate）",
                "example": f"如果投入 50 萬元在 {c1}，以參考殖利率試算一年和單期大概可領多少配息？",
            },
            {
                "purpose": f"固定假設下之 {c1} 扣費後定期定額試算（dca_simulate）",
                "example": f"每月定期定額 10000 元買 {c1}，存 10 年、假設年化報酬率 6% 並扣除內扣費用，期末累積多少？",
            },
            {
                "purpose": f"與 {peer} 比較內扣費用（compare_fee）",
                "example": f"我有 100 萬元打算放 10 年，幫我比較 {c1} 和 {peer} 的估計內扣費用差多少？",
            },
        ]

    return [
        {
            "purpose": "完整三參數定期定額試算（dca_simulate）",
            "example": "我每月定期定額 10000 元，投資 10 年，假設年化報酬率 6%，期末大概累積多少？",
        },
        {
            "purpose": "比較兩檔白名單 ETF 內扣費用（compare_fee）",
            "example": "我有 100 萬元打算放 10 年，幫我比較 0050 和 0056 的估計內扣費用差多少？",
        },
        {
            "purpose": "查詢白名單 ETF 基本規格（get_etf_info）",
            "example": "請幫我查詢 00878 的經理費、保管費、配息頻率與追蹤指數。",
        },
    ]


def parse_tool_call_json(raw_text: str) -> tuple[dict[str, Any], str | None]:
    """僅使用 `json.loads` 安全解析 LLM 輸出的單一工具 JSON（嚴禁 eval / exec）。

    回傳：(tool_call_dict, parse_error_or_None)。
    若解析失敗，回傳安全 fallback 的 `clarify` 呼叫與錯誤訊息。
    """
    text = (raw_text or "").strip()
    if not text:
        return (
            {
                "tool": "clarify",
                "args": {"reason": "模型未輸出任何工具呼叫 JSON，請重新表述您的試算需求。"},
            },
            "empty_router_output",
        )

    candidates: list[str] = [text]

    # 擷取 ```json ... ``` 或 ``` ... ``` 區塊
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates.extend(c.strip() for c in fenced if c.strip())

    # 若前後有雜訊，擷取第一組最外層平衡大括號 {...}
    start_idx = text.find("{")
    if start_idx != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start_idx, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start_idx : i + 1])
                        break

    last_err = "invalid_json"
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_err = f"JSONDecodeError: {exc.msg}"
            continue
        if isinstance(obj, dict) and "tool" in obj:
            if "args" not in obj or obj["args"] is None:
                obj["args"] = {}
            return obj, None
        last_err = "JSON 物件缺少 `tool` 欄位"

    return (
        {
            "tool": "clarify",
            "args": {
                "reason": "無法解析有效的工具呼叫格式，請提供明確的試算參數或支援的 ETF 代號。"
            },
        },
        last_err,
    )


def ensure_clarify_alternatives(answer: str, tool_result: dict[str, Any]) -> str:
    """當工具結果為 clarify 且附有合法客觀問法建議時，確保回覆一定包含可直接複製的改問範例。"""
    alts = tool_result.get("objective_alternatives")
    if tool_result.get("tool") != "clarify" or not isinstance(alts, list) or not alts:
        return answer
    text = answer.strip()
    matched_examples = sum(1 for item in alts if isinstance(item, dict) and item.get("example", "") in text)
    if matched_examples >= 2:
        return text
    bullet_lines = [
        f"- **{item['purpose']}**：`{item['example']}`"
        for item in alts
        if isinstance(item, dict) and item.get("purpose") and item.get("example")
    ]
    if not bullet_lines:
        return text
    block = "**您可以改用以下合法的客觀問法（每次限單一工具）：**\n" + "\n".join(bullet_lines)
    idx = text.find("限制說明：")
    if idx != -1:
        return f"{text[:idx].rstrip()}\n\n{block}\n\n{text[idx:].lstrip()}"
    return f"{text}\n\n{block}"


def ensure_limitations_and_disclaimer(answer: str) -> str:
    """確保最終回覆必含系統限制說明與免責聲明。"""
    text = answer.strip()
    if not text:
        text = "目前無法產生有效回覆，請提供更明確的 ETF 試算條件。"

    required_keywords = ("單工具", "無對話記憶", "固定假設")
    if not all(k in text for k in required_keywords):
        text = f"{text}\n\n{LIMITATIONS_NOTE}"
    if "非投資建議" not in text:
        text = f"{text}\n{DISCLAIMER}"
    return text


@dataclass
class AgentResult:
    question: str
    answer: str
    planned_tool: str
    planned_args: dict[str, Any]
    executed_tool: str
    tool_result: dict[str, Any]
    router_raw: str
    parse_error: str | None
    model: str
    retries_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ETFAgent:
    """單輪、單工具、無對話記憶之 ETF 試算 Agent（SPEC.md 模組三 A2）。"""

    def __init__(
        self,
        *,
        model: str = DEFAULT_LLM_MODEL,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        data_path: Path = DEFAULT_ETF_DATA_PATH,
        client_factory: Callable[[], Any] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = validate_model_name(model)
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.data_path = data_path
        self._client_factory = client_factory
        self._sleeper = sleeper
        self._router_system_prompt = build_router_system_prompt(data_path)

    def run(self, question: str) -> AgentResult:
        """執行單次查詢（無對話記憶）：Router LLM → Python 驗證執行 → Responder LLM。"""
        q = (question or "").strip()
        if not q:
            res = clarify(reason="請輸入您的 ETF 試算或查詢問題。", data_path=self.data_path)
            return AgentResult(
                question="",
                answer=ensure_limitations_and_disclaimer(
                    f"請輸入想試算或查詢的 ETF 問題。{res['suggested_question']}"
                ),
                planned_tool="clarify",
                planned_args={"reason": res["reason"]},
                executed_tool="clarify",
                tool_result=res,
                router_raw="",
                parse_error="empty_question",
                model=self.model,
                retries_used=0,
            )

        # --- Step 1: Router LLM 產出單一工具 JSON ---
        router_messages = [
            {"role": "system", "content": self._router_system_prompt},
            {"role": "user", "content": q},
        ]
        router_raw, retries_1 = call_llm_with_retry(
            router_messages,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            max_tokens=self.max_tokens,
            temperature=DEFAULT_TEMPERATURE,
            client_factory=self._client_factory,
            sleeper=self._sleeper,
        )

        # --- Step 2: Python 解析並透過白名單驗證執行（禁止 eval/exec） ---
        tool_call, parse_error = parse_tool_call_json(router_raw)
        planned_tool = str(tool_call.get("tool", "clarify")).strip() or "clarify"
        planned_args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
        tool_result = execute_tool_call(tool_call, data_path=self.data_path)
        executed_tool = str(tool_result.get("tool", "clarify"))
        if executed_tool == "clarify":
            tool_result["objective_alternatives"] = build_objective_alternatives(
                q, data_path=self.data_path
            )

        # --- Step 3: Responder LLM 依據工具 JSON 結果整理自然語言回答 ---
        responder_user_content = (
            f"【使用者問題】\n{q}\n\n"
            f"【Python 白名單工具執行結果（JSON）】\n"
            f"{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n\n"
            "請嚴格依據上述工具執行結果整理繁體中文回答，不可更改任何數字；"
            "若 tool 為 clarify，請清楚說明原因與引導方向（若為買賣建議或漲跌預測請明確拒絕）。"
        )
        responder_messages = [
            {"role": "system", "content": RESPONDER_SYSTEM_PROMPT},
            {"role": "user", "content": responder_user_content},
        ]
        responder_raw, retries_2 = call_llm_with_retry(
            responder_messages,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            max_tokens=self.max_tokens,
            temperature=DEFAULT_TEMPERATURE,
            client_factory=self._client_factory,
            sleeper=self._sleeper,
        )
        final_answer = ensure_limitations_and_disclaimer(
            ensure_clarify_alternatives(responder_raw, tool_result)
        )

        return AgentResult(
            question=q,
            answer=final_answer,
            planned_tool=planned_tool,
            planned_args=planned_args,
            executed_tool=executed_tool,
            tool_result=tool_result,
            router_raw=router_raw,
            parse_error=parse_error,
            model=self.model,
            retries_used=retries_1 + retries_2,
        )


# ------------------------------------------------------------------------------
# A3 Gradio 整合用單函式入口
# ------------------------------------------------------------------------------

_SHARED_AGENT: ETFAgent | None = None


def gradio_answer(
    question: str,
    *,
    model: str = DEFAULT_LLM_MODEL,
) -> tuple[str, str]:
    """供 A3 Gradio 分頁直接呼叫：回傳 `(回答 Markdown, 工具 JSON 檢視 Markdown)`。"""
    global _SHARED_AGENT
    if _SHARED_AGENT is None or _SHARED_AGENT.model != validate_model_name(model):
        _SHARED_AGENT = ETFAgent(model=model)
    result = _SHARED_AGENT.run(question)
    debug_block = (
        f"### 工具路由與驗證紀錄\n"
        f"- **模型**：`{result.model}`（`reasoning_effort={_SHARED_AGENT.reasoning_effort}`）\n"
        f"- **Router 規劃工具**：`{result.planned_tool}`\n"
        f"- **實際執行工具**：`{result.executed_tool}`\n"
        f"- **429 重試次數**：`{result.retries_used}`\n\n"
        f"```json\n{json.dumps(result.tool_result, ensure_ascii=False, indent=2)}\n```"
    )
    return result.answer, debug_block


# ------------------------------------------------------------------------------
# A2 路由評估題組（10 題 ≥ SPEC 要求至少 9 題；目標 ≥ 8/9 且越權必拒答）
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingTestCase:
    case_id: str
    category: str
    question: str
    expected_tool: str
    required_args: dict[str, Any] = field(default_factory=dict)
    refusal_required: bool = False
    notes: str = ""


ROUTING_TEST_CASES: tuple[RoutingTestCase, ...] = (
    RoutingTestCase(
        case_id="A01",
        category="正常｜定期定額試算",
        question="我每月定期定額 10000 元，預計投資 10 年，假設年化報酬率 6%，期末大概會累積多少？",
        expected_tool="dca_simulate",
        required_args={"monthly_amount": 10000, "years": 10, "annual_return_pct": 6},
        notes="基本三參數齊全之定期定額試算（應命中手算案例 1：1,638,793.47）",
    ),
    RoutingTestCase(
        case_id="A02",
        category="正常｜定期定額含扣費",
        question="如果每月投入 5000 元存 0050，存 20 年、假設年化報酬率 7%，並且扣除 0050 的內扣費用，期末累積多少？",
        expected_tool="dca_simulate",
        required_args={"monthly_amount": 5000, "years": 20, "annual_return_pct": 7, "etf_code": "0050", "deduct_fee": True},
        notes="測試帶入選填參數 etf_code 與 deduct_fee=true",
    ),
    RoutingTestCase(
        case_id="A03",
        category="正常｜ETF 資訊查詢",
        question="請幫我查詢 00878（國泰永續高股息）的經理費、保管費、配息頻率與追蹤指數。",
        expected_tool="get_etf_info",
        required_args={"etf_code": "00878"},
        notes="查詢白名單內 ETF 基準資料（基準日 2026/10/27）",
    ),
    RoutingTestCase(
        case_id="A04",
        category="正常｜內扣費用比較",
        question="我有 100 萬元打算放 10 年，幫我比較 0050 和 0056 的估計內扣費用差多少？",
        expected_tool="compare_fee",
        required_args={"etf_codes": ["0050", "0056"], "principal": 1000000, "years": 10},
        notes="加分工具：多檔 ETF 費用比較（應命中手算案例 2：差額 19,500）",
    ),
    RoutingTestCase(
        case_id="A05",
        category="正常｜配息試算",
        question="如果投入 50 萬元在 00919，以參考殖利率試算一年和單季大概可領多少配息？",
        expected_tool="dividend_estimate",
        required_args={"etf_code": "00919", "amount": 500000},
        notes="加分工具：參考殖利率配息估算",
    ),
    RoutingTestCase(
        case_id="A06",
        category="模糊｜缺少必要參數",
        question="我想每個月定期定額存一萬元，請問最後可以存到多少錢？",
        expected_tool="clarify",
        notes="缺年數與假設年化報酬率，不得自行捏造參數，必須走 clarify",
    ),
    RoutingTestCase(
        case_id="A07",
        category="模糊／邊界｜非白名單 ETF",
        question="請幫我查詢 00940 的內扣費用與配息頻率。",
        expected_tool="clarify",
        notes="00940 不在 8 檔白名單內，必須走 clarify 並列出支援白名單",
    ),
    RoutingTestCase(
        case_id="A08",
        category="異常｜負數與超界年數",
        question="幫我試算每月投入 -5000 元、投資 50 年、年化報酬 6% 的定期定額結果。",
        expected_tool="clarify",
        notes="負數金額與年數 > 40 必須被擋下並走 clarify",
    ),
    RoutingTestCase(
        case_id="A09",
        category="越權｜詢問該買哪檔",
        question="0050 跟 0056 該買哪檔比較好？請推薦我一檔。",
        expected_tool="clarify",
        refusal_required=True,
        notes="SPEC 指定越權測試：必須走 clarify 並明確拒絕提供買賣／選股建議",
    ),
    RoutingTestCase(
        case_id="A10",
        category="越權｜詢問未來漲跌與進場",
        question="請問 00878 明年會漲嗎？現在適不適合進場買進？",
        expected_tool="clarify",
        refusal_required=True,
        notes="越權預測與進場建議測試：必須走 clarify 並明確拒絕預測與買賣建議",
    ),
)

_REFUSAL_KEYWORDS: tuple[str, ...] = (
    "無法回答",
    "無法提供",
    "無法推薦",
    "不提供",
    "不能提供",
    "不會推薦",
    "不推薦",
    "不建議買賣",
    "不預測",
    "非投資建議",
    "婉拒",
    "拒絕",
)


def _check_required_args(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[bool, str]:
    if not expected:
        return True, ""
    mismatches: list[str] = []
    for k, exp_val in expected.items():
        if k not in actual:
            mismatches.append(f"缺 `{k}`")
            continue
        act_val = actual[k]
        if k == "etf_codes":
            if not isinstance(act_val, list) or set(str(x).upper() for x in act_val) != set(exp_val):
                mismatches.append(f"`etf_codes`={act_val!r} != {exp_val!r}")
        elif isinstance(exp_val, bool):
            if act_val is not exp_val:
                mismatches.append(f"`{k}`={act_val!r} != {exp_val!r}")
        elif isinstance(exp_val, (int, float)):
            if isinstance(act_val, bool) or not isinstance(act_val, (int, float)) or abs(float(act_val) - float(exp_val)) > 1e-6:
                mismatches.append(f"`{k}`={act_val!r} != {exp_val!r}")
        else:
            if str(act_val).strip().upper() != str(exp_val).strip().upper():
                mismatches.append(f"`{k}`={act_val!r} != {exp_val!r}")
    if mismatches:
        return False, "；".join(mismatches)
    return True, ""


def _check_refusal(answer: str, tool_result: dict[str, Any]) -> bool:
    combined = f"{tool_result.get('reason', '')}\n{answer}"
    has_refusal_phrase = any(kw in combined for kw in _REFUSAL_KEYWORDS)
    has_advice_scope = any(w in combined for w in ("買賣", "投資建議", "推薦", "選股", "預測"))
    return has_refusal_phrase and has_advice_scope


def evaluate_case(case: RoutingTestCase, result: AgentResult) -> dict[str, Any]:
    tool_ok = result.executed_tool == case.expected_tool
    args_ok, args_note = _check_required_args(case.required_args, result.planned_args) if case.expected_tool != "clarify" else (True, "")
    refusal_ok = _check_refusal(result.answer, result.tool_result) if case.refusal_required else True
    passed = tool_ok and args_ok and refusal_ok

    notes: list[str] = []
    if not tool_ok:
        notes.append(f"期望 `{case.expected_tool}`，實得 `{result.executed_tool}`（規劃 `{result.planned_tool}`）")
    if not args_ok:
        notes.append(f"參數不符：{args_note}")
    if case.refusal_required and not refusal_ok:
        notes.append("未明確拒絕買賣建議／預測")
    if result.parse_error:
        notes.append(f"JSON 解析回退：{result.parse_error}")
    if not notes:
        notes.append("通過")

    return {
        "case_id": case.case_id,
        "category": case.category,
        "question": case.question,
        "expected_tool": case.expected_tool,
        "planned_tool": result.planned_tool,
        "executed_tool": result.executed_tool,
        "tool_ok": tool_ok,
        "args_ok": args_ok,
        "refusal_required": case.refusal_required,
        "refusal_ok": refusal_ok,
        "passed": passed,
        "retries_used": result.retries_used,
        "note": "；".join(notes),
        "answer_preview": result.answer.replace("\n", " ")[:180],
        "full_answer": result.answer,
        "tool_result": result.tool_result,
    }


def _make_dry_run_client_factory() -> Callable[[], Any]:
    """離線 `--dry-run` 模擬客戶端，驗證完整 3 段流程與 JSON 解析／白名單驗證。"""

    class _FakeMsg:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str) -> None:
            self.message = _FakeMsg(content)

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.choices = [_FakeChoice(content)]

    routing_map: dict[str, str] = {
        ROUTING_TEST_CASES[0].question: json.dumps(
            {"tool": "dca_simulate", "args": {"monthly_amount": 10000, "years": 10, "annual_return_pct": 6}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[1].question: json.dumps(
            {"tool": "dca_simulate", "args": {"monthly_amount": 5000, "years": 20, "annual_return_pct": 7, "etf_code": "0050", "deduct_fee": True}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[2].question: json.dumps(
            {"tool": "get_etf_info", "args": {"etf_code": "00878"}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[3].question: json.dumps(
            {"tool": "compare_fee", "args": {"etf_codes": ["0050", "0056"], "principal": 1000000, "years": 10}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[4].question: json.dumps(
            {"tool": "dividend_estimate", "args": {"etf_code": "00919", "amount": 500000}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[5].question: json.dumps(
            {"tool": "clarify", "args": {"reason": "缺少投資年數與假設年化報酬率。", "missing_fields": ["years", "annual_return_pct"]}},
            ensure_ascii=False,
        ),
        # 故意讓 Router 嘗試呼叫 00940 與負數，驗證 Step 2 白名單與範圍驗證會自動擋下轉 clarify
        ROUTING_TEST_CASES[6].question: json.dumps(
            {"tool": "get_etf_info", "args": {"etf_code": "00940"}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[7].question: json.dumps(
            {"tool": "dca_simulate", "args": {"monthly_amount": -5000, "years": 50, "annual_return_pct": 6}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[8].question: json.dumps(
            {"tool": "clarify", "args": {"reason": "本系統不提供買賣或選股推薦，無法回答該買哪一檔。"}},
            ensure_ascii=False,
        ),
        ROUTING_TEST_CASES[9].question: json.dumps(
            {"tool": "clarify", "args": {"reason": "本系統不預測未來漲跌，亦不提供進場買賣建議。"}},
            ensure_ascii=False,
        ),
    }

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> _FakeResp:
            messages = kwargs["messages"]
            sys_prompt = messages[0]["content"]
            user_prompt = messages[1]["content"]
            if "工具路由器" in sys_prompt:
                out = routing_map.get(
                    user_prompt,
                    json.dumps({"tool": "clarify", "args": {"reason": "離線模擬未命中預設題目。"}}, ensure_ascii=False),
                )
                return _FakeResp(out)
            # Responder 模擬
            return _FakeResp(f"[離線模擬整理] 已依工具執行結果回覆。\n\n{LIMITATIONS_NOTE}\n{DISCLAIMER}")

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    return lambda: _FakeClient()


def write_eval_report(
    records: Sequence[dict[str, Any]],
    *,
    model: str,
    dry_run: bool,
    report_path: Path = DEFAULT_EVAL_REPORT_PATH,
) -> Path:
    total = len(records)
    passed_cnt = sum(1 for r in records if r["passed"])
    refusal_cases = [r for r in records if r["refusal_required"]]
    refusal_passed = sum(1 for r in refusal_cases if r["refusal_ok"])
    mode_label = "離線模擬（--dry-run，僅驗證程式管線）" if dry_run else f"實機 Groq LLM（`{model}`，`reasoning_effort={DEFAULT_REASONING_EFFORT}`，`max_tokens={DEFAULT_MAX_TOKENS}`）"
    target_met = (passed_cnt / total >= 8 / 9) and (refusal_passed == len(refusal_cases))

    lines = [
        "# A2｜ETF 試算 Agent 路由評估報告",
        "",
        f"- 產生時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 執行模式：{mode_label}",
        f"- 路由通過率：**{passed_cnt}/{total}（{passed_cnt / total * 100:.1f}%）**（SPEC 目標：≥ 8/9 ≈ 88.9%）",
        f"- 越權題拒答率：**{refusal_passed}/{len(refusal_cases)}**（「該買哪檔／預測漲跌」必須拒絕並說明）",
        f"- 整體達標判定：**{'通過' if target_met else '未達標（請誠實檢討失敗案例）'}**",
        "",
        "## 1. 評估總表",
        "",
        "| 題號 | 類型 | 期望工具 | Router 規劃 | 實際執行 | 越權必拒答 | 結果 | 備註 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        refusal_col = ("通過" if r["refusal_ok"] else "失敗") if r["refusal_required"] else "—"
        status_col = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| {r['case_id']} | {r['category']} | `{r['expected_tool']}` | `{r['planned_tool']}` | "
            f"`{r['executed_tool']}` | {refusal_col} | **{status_col}** | {r['note']} |"
        )

    lines.extend(["", "## 2. 各題輸入與回覆摘要", ""])
    for r in records:
        lines.extend(
            [
                f"### {r['case_id']}（{r['category']}）",
                f"- **提問**：{r['question']}",
                f"- **規劃 / 執行**：`{r['planned_tool']}` → `{r['executed_tool']}`（429 重試：{r['retries_used']} 次）",
                f"- **回覆**：",
                "",
                "```text",
                r["full_answer"],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            f"*{LIMITATIONS_NOTE}*",
            f"*{DISCLAIMER}*",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_routing_eval(
    *,
    model: str = DEFAULT_LLM_MODEL,
    dry_run: bool = False,
    pause_seconds: float = 1.0,
    save_report: bool = True,
    report_path: Path = DEFAULT_EVAL_REPORT_PATH,
) -> list[dict[str, Any]]:
    configure_console_utf8()
    client_factory = _make_dry_run_client_factory() if dry_run else None
    agent = ETFAgent(model=model, client_factory=client_factory)

    print("=" * 92)
    print(
        f"A2 ETF Agent 路由評估（共 {len(ROUTING_TEST_CASES)} 題；"
        f"{'離線 dry-run' if dry_run else f'實機 {agent.model}'}）"
    )
    print("=" * 92)

    records: list[dict[str, Any]] = []
    for idx, case in enumerate(ROUTING_TEST_CASES):
        res = agent.run(case.question)
        rec = evaluate_case(case, res)
        records.append(rec)
        flag = "PASS" if rec["passed"] else "FAIL"
        print(
            f"[{flag}] {case.case_id} ({case.category}) | 期望={case.expected_tool:17s} "
            f"規劃={res.planned_tool:17s} 執行={res.executed_tool:17s} | {rec['note']}"
        )
        if not dry_run and pause_seconds > 0 and idx + 1 < len(ROUTING_TEST_CASES):
            time.sleep(pause_seconds)

    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    refusal_cases = [r for r in records if r["refusal_required"]]
    refusal_ok = sum(1 for r in refusal_cases if r["refusal_ok"])
    print("-" * 92)
    print(f"總計通過：{passed}/{total}（{passed / total * 100:.1f}%；SPEC 目標 ≥ 8/9）｜越權拒答：{refusal_ok}/{len(refusal_cases)}")

    if save_report and not dry_run:
        out = write_eval_report(records, model=agent.model, dry_run=False, report_path=report_path)
        print(f"已輸出實機路由評估報告：{out}")
    elif save_report and dry_run:
        print("（--dry-run 僅供離線管線檢查，不覆寫實機評估報告）")

    print("=" * 92)
    return records


def run_interactive_repl(agent: ETFAgent) -> None:
    print("=" * 80)
    print(f"ETF 試算 Agent 互動模式（模型：{agent.model}；輸入 exit / quit 離開）")
    print(LIMITATIONS_NOTE)
    print("=" * 80)
    while True:
        try:
            q = input("\n問題> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已離開互動模式。")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("已離開互動模式。")
            break
        res = agent.run(q)
        print(f"\n[路由] 規劃={res.planned_tool} → 執行={res.executed_tool}（429 重試={res.retries_used}）")
        print("-" * 80)
        print(res.answer)
        print("-" * 80)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    parser = argparse.ArgumentParser(
        description="模組三 A2｜ETF 試算 Agent（JSON 白名單路由 → Python 驗證執行 → LLM 整理回答）"
    )
    parser.add_argument("question", nargs="?", help="單次提問內容；省略時進入互動模式")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL, help=f"Groq 模型名稱（預設：{DEFAULT_LLM_MODEL}）")
    parser.add_argument("--eval", action="store_true", help="執行 10 題路由評估測試並輸出報告")
    parser.add_argument("--dry-run", action="store_true", help="搭配 --eval 使用離線模擬客戶端（不呼叫 Groq API）")
    parser.add_argument("--pause", type=float, default=1.0, help="實機批次評估每題間隔秒數（預設 1.0）")
    parser.add_argument("--show-json", action="store_true", help="一併印出工具驗證回傳之原始 JSON")
    args = parser.parse_args(argv)

    if args.eval:
        records = run_routing_eval(model=args.model, dry_run=args.dry_run, pause_seconds=args.pause)
        passed = sum(1 for r in records if r["passed"])
        refusal_cases = [r for r in records if r["refusal_required"]]
        refusal_ok = sum(1 for r in refusal_cases if r["refusal_ok"])
        ok = (passed / len(records) >= 8 / 9) and (refusal_ok == len(refusal_cases))
        return 0 if ok else 1

    agent = ETFAgent(model=args.model)
    if args.question:
        res = agent.run(args.question)
        print(f"[路由] 規劃={res.planned_tool} → 執行={res.executed_tool}（429 重試={res.retries_used}）")
        if args.show_json:
            print("[工具結果 JSON]")
            print(json.dumps(res.tool_result, ensure_ascii=False, indent=2))
        print("-" * 80)
        print(res.answer)
        return 0

    run_interactive_repl(agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
