"""模組三 A1｜ETF 試算 Agent 工具庫與嚴格輸入 Schema 驗證（禁止 eval／exec）。

依 SPEC.md 第 0 節與第 3 節（A1）規格實作：
- 白名單工具：
  - 必做：`dca_simulate`（定期定額複利試算）、`get_etf_info`（查詢 ETF 基準資料）、`clarify`（資訊不足／驗證失敗／越權澄清）
  - 加分：`compare_fee`（多檔 ETF 內扣費用比較）、`dividend_estimate`（依固定參考殖利率試算年度／單次配息）
- 安全與驗證原則：
  - 嚴禁使用 `eval`／`exec`。
  - 嚴格檢查型別（排除 `bool` 偽裝為 `int`/`float`）、範圍（金額 > 0、年數 1–40、年化報酬率 -50%～50%）、
    ETF 代號白名單（`agent/etf_data.json` 內 8 檔：0050、006208、0056、00878、00919、00713、00692、00881）。
  - 負數、未知 ETF、缺參數、未知工具名稱一律回傳結構化 `clarify` 結果與明確錯誤說明。
- 限制揭露：單工具、無對話記憶、報酬率與殖利率皆為固定假設、不預測、不建議買賣。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ETF_DATA_PATH = REPO_ROOT / "agent" / "etf_data.json"

MIN_YEARS = 1
MAX_YEARS = 40
MAX_AMOUNT = 1_000_000_000.0  # 合理上限 10 億元，避免無意義極端溢位
MIN_RETURN_PCT = -50.0
MAX_RETURN_PCT = 50.0
MIN_YIELD_PCT = 0.0
MAX_YIELD_PCT = 30.0

DISCLAIMER = "僅供課程作業，非投資建議。"
LIMITATIONS_NOTE = "限制說明：單工具執行、無對話記憶、報酬率／殖利率為固定假設、不預測未來績效、不提供買賣建議。"


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_etf_database(data_path: Path = DEFAULT_ETF_DATA_PATH) -> dict[str, Any]:
    """讀取 agent/etf_data.json（基準日 2026/10/27）。"""
    if not data_path.is_file():
        raise FileNotFoundError(f"找不到 ETF 資料表：{data_path}")
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    etfs = data.get("etfs")
    if not isinstance(etfs, dict) or not etfs:
        raise ValueError(f"{data_path} 缺少有效的 etfs 字典")
    return data


_ETF_DB_CACHE: tuple[float, dict[str, Any]] | None = None


def get_etf_db(data_path: Path = DEFAULT_ETF_DATA_PATH) -> dict[str, Any]:
    global _ETF_DB_CACHE
    if data_path == DEFAULT_ETF_DATA_PATH:
        mtime = data_path.stat().st_mtime if data_path.is_file() else -1.0
        if _ETF_DB_CACHE is None or _ETF_DB_CACHE[0] != mtime:
            _ETF_DB_CACHE = (mtime, load_etf_database(data_path))
        return _ETF_DB_CACHE[1]
    return load_etf_database(data_path)


def get_etf_whitelist(data_path: Path = DEFAULT_ETF_DATA_PATH) -> tuple[str, ...]:
    return tuple(get_etf_db(data_path)["etfs"].keys())


class ToolValidationError(ValueError):
    """輸入 Schema 驗證錯誤（轉為 clarify 回應）。"""

    def __init__(self, reason: str, *, missing_fields: Sequence[str] = (), invalid_fields: Sequence[str] = ()) -> None:
        super().__init__(reason)
        self.reason = reason
        self.missing_fields = list(missing_fields)
        self.invalid_fields = list(invalid_fields)


# ------------------------------------------------------------------------------
# 嚴格型別與範圍驗證器（明確排除 bool，避免 isinstance(True, int) 陷阱）
# ------------------------------------------------------------------------------


def _require_number(
    args: dict[str, Any],
    field: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float:
    if field not in args or args[field] is None:
        raise ToolValidationError(f"缺少必要參數 `{field}`。", missing_fields=[field])
    val = args[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ToolValidationError(
            f"參數 `{field}` 型別錯誤（收到 {type(val).__name__}），必須為數值。",
            invalid_fields=[field],
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ToolValidationError(f"參數 `{field}` 必須為有限數值。", invalid_fields=[field])
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ToolValidationError(
            f"參數 `{field}` 必須大於 {min_exclusive:g}（收到 {fval:g}）。",
            invalid_fields=[field],
        )
    if min_inclusive is not None and fval < min_inclusive:
        raise ToolValidationError(
            f"參數 `{field}` 不得小於 {min_inclusive:g}（收到 {fval:g}）。",
            invalid_fields=[field],
        )
    if max_inclusive is not None and fval > max_inclusive:
        raise ToolValidationError(
            f"參數 `{field}` 不得大於 {max_inclusive:g}（收到 {fval:g}）。",
            invalid_fields=[field],
        )
    return fval


def _require_int_range(
    args: dict[str, Any],
    field: str,
    *,
    min_val: int,
    max_val: int,
) -> int:
    if field not in args or args[field] is None:
        raise ToolValidationError(f"缺少必要參數 `{field}`。", missing_fields=[field])
    val = args[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ToolValidationError(
            f"參數 `{field}` 型別錯誤（收到 {type(val).__name__}），必須為整數（{min_val}–{max_val}）。",
            invalid_fields=[field],
        )
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        raise ToolValidationError(
            f"參數 `{field}` 必須為整數（收到 {val}）。",
            invalid_fields=[field],
        )
    ival = int(val)
    if not (min_val <= ival <= max_val):
        raise ToolValidationError(
            f"參數 `{field}` 超出允許範圍（必須介於 {min_val} 至 {max_val}，收到 {ival}）。",
            invalid_fields=[field],
        )
    return ival


def _validate_etf_code(
    raw_code: Any,
    *,
    field: str = "etf_code",
    whitelist: Sequence[str],
) -> str:
    if raw_code is None:
        raise ToolValidationError(f"缺少必要參數 `{field}`。", missing_fields=[field])
    if not isinstance(raw_code, str):
        raise ToolValidationError(
            f"參數 `{field}` 必須為字串型別的 ETF 代號（例如 \"0050\"）。",
            invalid_fields=[field],
        )
    code = raw_code.strip().upper()
    if not code:
        raise ToolValidationError(f"參數 `{field}` 不得為空字串。", missing_fields=[field])
    if code not in whitelist:
        raise ToolValidationError(
            f"未知或未收錄之 ETF 代號 `{code}`。目前白名單僅支援：{', '.join(whitelist)}。",
            invalid_fields=[field],
        )
    return code


def _reject_unknown_keys(args: dict[str, Any], allowed: set[str], tool_name: str) -> None:
    extra = sorted(set(args.keys()) - allowed)
    if extra:
        raise ToolValidationError(
            f"工具 `{tool_name}` 收到未定義參數：{', '.join(extra)}。",
            invalid_fields=extra,
        )


# ------------------------------------------------------------------------------
# 必做與加分工具實作
# ------------------------------------------------------------------------------


def clarify(
    *,
    reason: str,
    missing_fields: Sequence[str] = (),
    invalid_fields: Sequence[str] = (),
    suggested_question: str | None = None,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """必做工具：當輸入缺少參數、超範圍、未知 ETF 或屬於越權投資建議時回傳明確澄清訊息。"""
    whitelist = list(get_etf_whitelist(data_path))
    return {
        "ok": False,
        "tool": "clarify",
        "status": "clarify",
        "reason": str(reason).strip() or "請補充必要試算條件。",
        "missing_fields": list(missing_fields),
        "invalid_fields": list(invalid_fields),
        "suggested_question": suggested_question
        or "請提供明確的試算參數（例如：每月投入金額、投資年數 1–40 年、假設年化報酬率或支援的 ETF 代號）。",
        "supported_etfs": whitelist,
        "limitations": LIMITATIONS_NOTE,
        "disclaimer": DISCLAIMER,
    }


def get_etf_info(
    args: dict[str, Any],
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """必做工具：查詢白名單內單一 ETF 的基準資料（基準日 2026/10/27）。"""
    _reject_unknown_keys(args, {"etf_code"}, "get_etf_info")
    db = get_etf_db(data_path)
    whitelist = list(db["etfs"].keys())
    code = _validate_etf_code(args.get("etf_code"), field="etf_code", whitelist=whitelist)
    info = dict(db["etfs"][code])
    return {
        "ok": True,
        "tool": "get_etf_info",
        "status": "ok",
        "asof": db["asof"],
        "returns_asof": db.get("returns_asof"),
        "etf": info,
        "limitations": LIMITATIONS_NOTE,
        "disclaimer": DISCLAIMER,
    }


def dca_simulate(
    args: dict[str, Any],
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """必做工具：固定年化報酬率假設下之每月定期定額（期末投入、按月複利）試算。

    公式（標準普通年金終值，與手算完全一致）：
    - 總期數 N = years * 12
    - 月報酬率 r_m = effective_annual_return_pct / 100 / 12
    - 若 r_m == 0：FV = P * N
    - 若 r_m != 0：FV = P * ((1 + r_m)^N - 1) / r_m
    """
    _reject_unknown_keys(
        args,
        {"monthly_amount", "years", "annual_return_pct", "etf_code", "deduct_fee"},
        "dca_simulate",
    )
    monthly_amount = _require_number(
        args, "monthly_amount", min_exclusive=0.0, max_inclusive=MAX_AMOUNT
    )
    years = _require_int_range(args, "years", min_val=MIN_YEARS, max_val=MAX_YEARS)
    annual_return_pct = _require_number(
        args,
        "annual_return_pct",
        min_inclusive=MIN_RETURN_PCT,
        max_inclusive=MAX_RETURN_PCT,
    )

    deduct_fee = args.get("deduct_fee", False)
    if not isinstance(deduct_fee, bool):
        raise ToolValidationError("參數 `deduct_fee` 必須為布林值（true/false）。", invalid_fields=["deduct_fee"])

    db = get_etf_db(data_path)
    whitelist = list(db["etfs"].keys())
    etf_info: dict[str, Any] | None = None
    etf_code_clean: str | None = None
    if args.get("etf_code") is not None:
        etf_code_clean = _validate_etf_code(args.get("etf_code"), field="etf_code", whitelist=whitelist)
        etf_info = db["etfs"][etf_code_clean]
    elif deduct_fee:
        raise ToolValidationError(
            "啟用 `deduct_fee=true` 時必須提供白名單內的 `etf_code` 以查詢年費率。",
            missing_fields=["etf_code"],
        )

    fee_pct = float(etf_info["total_fee_pct"]) if (deduct_fee and etf_info) else 0.0
    effective_annual_pct = annual_return_pct - fee_pct

    months = years * 12
    total_principal = monthly_amount * months
    monthly_rate = (effective_annual_pct / 100.0) / 12.0

    if abs(monthly_rate) < 1e-15:
        final_value = total_principal
    else:
        final_value = monthly_amount * (((1.0 + monthly_rate) ** months - 1.0) / monthly_rate)

    total_gain = final_value - total_principal
    total_return_pct = (total_gain / total_principal) * 100.0

    return {
        "ok": True,
        "tool": "dca_simulate",
        "status": "ok",
        "asof": db["asof"],
        "inputs": {
            "monthly_amount": monthly_amount,
            "years": years,
            "months": months,
            "annual_return_pct": annual_return_pct,
            "etf_code": etf_code_clean,
            "etf_name": etf_info["name"] if etf_info else None,
            "deduct_fee": deduct_fee,
            "applied_fee_pct": fee_pct,
            "effective_annual_return_pct": round(effective_annual_pct, 6),
        },
        "result": {
            "total_principal": round(total_principal, 2),
            "final_value": round(final_value, 2),
            "total_gain": round(total_gain, 2),
            "total_return_pct": round(total_return_pct, 2),
            "final_value_exact": final_value,
        },
        "formula": "FV = P * ((1 + r_m)^N - 1) / r_m（期末投入、按月複利；r_m = 有效年化報酬率 / 12）",
        "limitations": LIMITATIONS_NOTE,
        "disclaimer": DISCLAIMER,
    }


def compare_fee(
    args: dict[str, Any],
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """加分工具：比較 2–8 檔白名單 ETF 在固定本金與年數下之估計內扣費用（經理費＋保管費）。"""
    _reject_unknown_keys(args, {"etf_codes", "principal", "years"}, "compare_fee")

    raw_codes = args.get("etf_codes")
    if raw_codes is None:
        raise ToolValidationError("缺少必要參數 `etf_codes`（至少 2 檔 ETF 代號清單）。", missing_fields=["etf_codes"])
    if not isinstance(raw_codes, list):
        raise ToolValidationError("參數 `etf_codes` 必須為陣列（例如 [\"0050\", \"0056\"]）。", invalid_fields=["etf_codes"])

    db = get_etf_db(data_path)
    whitelist = list(db["etfs"].keys())
    clean_codes: list[str] = []
    for item in raw_codes:
        c = _validate_etf_code(item, field="etf_codes", whitelist=whitelist)
        if c not in clean_codes:
            clean_codes.append(c)

    if len(clean_codes) < 2:
        raise ToolValidationError(
            "比較費用至少需要 2 檔不重複的白名單 ETF 代號。",
            invalid_fields=["etf_codes"],
        )

    principal = _require_number(args, "principal", min_exclusive=0.0, max_inclusive=MAX_AMOUNT)
    years = _require_int_range(args, "years", min_val=MIN_YEARS, max_val=MAX_YEARS)

    items: list[dict[str, Any]] = []
    for code in clean_codes:
        info = db["etfs"][code]
        total_fee_pct = float(info["total_fee_pct"])
        annual_fee = principal * (total_fee_pct / 100.0)
        total_fee = annual_fee * years
        items.append(
            {
                "code": code,
                "name": info["name"],
                "category": info["category"],
                "management_fee_pct": float(info["management_fee_pct"]),
                "custody_fee_pct": float(info["custody_fee_pct"]),
                "total_fee_pct": total_fee_pct,
                "estimated_annual_fee": round(annual_fee, 2),
                "estimated_total_fee": round(total_fee, 2),
                "estimated_total_fee_exact": total_fee,
            }
        )

    items.sort(key=lambda x: (x["total_fee_pct"], x["code"]))
    lowest = items[0]
    highest = items[-1]
    max_diff_total = highest["estimated_total_fee_exact"] - lowest["estimated_total_fee_exact"]

    return {
        "ok": True,
        "tool": "compare_fee",
        "status": "ok",
        "asof": db["asof"],
        "inputs": {"etf_codes": clean_codes, "principal": principal, "years": years},
        "comparison": items,
        "summary": {
            "lowest_fee_etf": f"{lowest['code']} {lowest['name']} ({lowest['total_fee_pct']}%)",
            "highest_fee_etf": f"{highest['code']} {highest['name']} ({highest['total_fee_pct']}%)",
            "max_total_fee_diff": round(max_diff_total, 2),
        },
        "formula": "年費用 = 本金 × 總年費率(%)；總費用估計 = 年費用 × 年數（假設本金固定、未含淨值漲跌與換股成本）",
        "limitations": LIMITATIONS_NOTE,
        "disclaimer": DISCLAIMER,
    }


def dividend_estimate(
    args: dict[str, Any],
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """加分工具：以固定參考殖利率（或使用者指定假設殖利率）試算單一 ETF 之年度／單次配息金額。"""
    _reject_unknown_keys(args, {"etf_code", "amount", "custom_yield_pct"}, "dividend_estimate")
    db = get_etf_db(data_path)
    whitelist = list(db["etfs"].keys())
    code = _validate_etf_code(args.get("etf_code"), field="etf_code", whitelist=whitelist)
    amount = _require_number(args, "amount", min_exclusive=0.0, max_inclusive=MAX_AMOUNT)

    info = db["etfs"][code]
    if args.get("custom_yield_pct") is not None:
        yield_pct = _require_number(
            args, "custom_yield_pct", min_inclusive=MIN_YIELD_PCT, max_inclusive=MAX_YIELD_PCT
        )
        yield_source = "使用者自訂假設殖利率"
    else:
        yield_pct = float(info["ref_yield_pct"])
        yield_source = f"基準日 {db['asof']} 參考殖利率假設"

    payouts = int(info["payouts_per_year"])
    if payouts <= 0:
        return {
            "ok": True,
            "tool": "dividend_estimate",
            "status": "ok",
            "asof": db["asof"],
            "inputs": {
                "etf_code": code,
                "etf_name": info["name"],
                "etf_type": info.get("etf_type", "被動式"),
                "amount": amount,
                "yield_pct": 0.0,
                "yield_source": "該 ETF 採不配息（自動再投入）設計",
                "dividend_freq": info["dividend_freq"],
                "payouts_per_year": 0,
                "dividend_months": info["dividend_months"],
            },
            "result": {
                "estimated_annual_dividend": 0.0,
                "estimated_per_payout_dividend": 0.0,
                "estimated_monthly_equivalent": 0.0,
                "estimated_annual_dividend_exact": 0.0,
            },
            "note": f"{code} {info['name']} 採不配息設計（股利自動滾入淨值再投資），不發放現金股利。",
            "formula": "不配息 ETF 之現金配息試算為 0 元（股利自動再投入淨值）",
            "limitations": LIMITATIONS_NOTE,
            "disclaimer": DISCLAIMER,
        }

    annual_div = amount * (yield_pct / 100.0)
    per_payout_div = annual_div / payouts
    monthly_equiv = annual_div / 12.0

    return {
        "ok": True,
        "tool": "dividend_estimate",
        "status": "ok",
        "asof": db["asof"],
        "inputs": {
            "etf_code": code,
            "etf_name": info["name"],
            "amount": amount,
            "yield_pct": yield_pct,
            "yield_source": yield_source,
            "dividend_freq": info["dividend_freq"],
            "payouts_per_year": payouts,
            "dividend_months": info["dividend_months"],
        },
        "result": {
            "estimated_annual_dividend": round(annual_div, 2),
            "estimated_per_payout_dividend": round(per_payout_div, 2),
            "estimated_monthly_equivalent": round(monthly_equiv, 2),
            "estimated_annual_dividend_exact": annual_div,
        },
        "formula": "預估年配息 = 投入金額 × 假設殖利率(%)；單次配息 = 年配息 / 每年配息次數",
        "limitations": LIMITATIONS_NOTE,
        "disclaimer": DISCLAIMER,
    }


# ------------------------------------------------------------------------------
# 白名單派發入口（供 A2 agent.py 呼叫；禁止 eval/exec）
# ------------------------------------------------------------------------------

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "dca_simulate": {
        "description": "在固定年化報酬率假設下，試算每月定期定額投資之累積總投入與期末終值。",
        "required": ["monthly_amount", "years", "annual_return_pct"],
        "optional": ["etf_code", "deduct_fee"],
    },
    "get_etf_info": {
        "description": "查詢白名單內單一 ETF 的經理費、保管費、配息頻率與追蹤指數（基準日 2026/10/27）。",
        "required": ["etf_code"],
        "optional": [],
    },
    "compare_fee": {
        "description": "比較 2–8 檔白名單 ETF 在指定本金與年數下之估計內扣費用。",
        "required": ["etf_codes", "principal", "years"],
        "optional": [],
    },
    "dividend_estimate": {
        "description": "依固定參考殖利率或自訂殖利率假設，試算單一 ETF 之年度與單次配息金額。",
        "required": ["etf_code", "amount"],
        "optional": ["custom_yield_pct"],
    },
    "clarify": {
        "description": "當參數缺漏、超出範圍、ETF 不在白名單或詢問買賣建議時，回傳澄清或拒答訊息。",
        "required": ["reason"],
        "optional": ["missing_fields", "suggested_question"],
    },
}

_DISPATCH_TABLE: dict[str, Callable[..., dict[str, Any]]] = {
    "dca_simulate": dca_simulate,
    "get_etf_info": get_etf_info,
    "compare_fee": compare_fee,
    "dividend_estimate": dividend_estimate,
}


def execute_tool_call(
    tool_call: dict[str, Any],
    *,
    data_path: Path = DEFAULT_ETF_DATA_PATH,
) -> dict[str, Any]:
    """解析 LLM 產出之單一工具 JSON（`{"tool": ..., "args": {...}}`），白名單驗證並執行。"""
    if not isinstance(tool_call, dict):
        return clarify(reason="工具呼叫格式錯誤，必須為 JSON 物件。", data_path=data_path)

    tool_name = tool_call.get("tool")
    args = tool_call.get("args")

    if not isinstance(tool_name, str) or not tool_name.strip():
        return clarify(reason="缺少有效的 `tool` 名稱。", missing_fields=["tool"], data_path=data_path)

    tool_name = tool_name.strip()
    if tool_name == "clarify":
        if not isinstance(args, dict):
            args = {}
        return clarify(
            reason=str(args.get("reason") or "請補充必要試算條件。"),
            missing_fields=args.get("missing_fields") if isinstance(args.get("missing_fields"), list) else (),
            suggested_question=str(args["suggested_question"]) if args.get("suggested_question") else None,
            data_path=data_path,
        )

    handler = _DISPATCH_TABLE.get(tool_name)
    if handler is None:
        return clarify(
            reason=f"不允許或未知的工具 `{tool_name}`。僅支援白名單工具：{', '.join(TOOL_SCHEMAS.keys())}。",
            invalid_fields=["tool"],
            data_path=data_path,
        )

    if not isinstance(args, dict):
        return clarify(
            reason=f"工具 `{tool_name}` 的 `args` 必須為 JSON 物件。",
            invalid_fields=["args"],
            data_path=data_path,
        )

    try:
        return handler(args, data_path=data_path)
    except ToolValidationError as err:
        return clarify(
            reason=err.reason,
            missing_fields=err.missing_fields,
            invalid_fields=err.invalid_fields,
            data_path=data_path,
        )


def run_self_verification() -> bool:
    """A1 驗收自檢：3 組固定手算案例核對（誤差 < 1e-6）＋異常／邊界輸入皆走 clarify。"""
    configure_console_utf8()
    print("=" * 88)
    print("A1 ETF 試算工具庫驗收自檢（3 組固定手算案例 ＋ 異常輸入驗證）")
    print("=" * 88)

    # --- 3 組固定輸入與手算對照 ---
    # 案例 1：每月 10,000 元、10 年（120 期）、固定年化 6%（r_m = 0.005）
    # 手算：FV = 10000 * ((1.005^120 - 1) / 0.005) = 1,638,793.4678...
    r1 = execute_tool_call(
        {"tool": "dca_simulate", "args": {"monthly_amount": 10000, "years": 10, "annual_return_pct": 6.0}}
    )
    hand1 = 10000.0 * (((1.0 + 0.06 / 12.0) ** 120 - 1.0) / (0.06 / 12.0))
    err1 = abs(r1["result"]["final_value_exact"] - hand1)
    assert r1["ok"] and err1 < 1e-6
    print(f"[手算 1] dca_simulate(10,000/月, 10年, 6%): 程式={r1['result']['final_value']:,.2f} vs 手算={hand1:,.2f} (誤差 {err1:.2e}) -> 通過")

    # 案例 2：compare_fee(["0050", "0056"], 1,000,000 元, 10 年)
    # 手算：0050 (0.14%) = 14,000；0056 (0.335%) = 33,500；差額 = 19,500
    r2 = execute_tool_call(
        {"tool": "compare_fee", "args": {"etf_codes": ["0050", "0056"], "principal": 1_000_000, "years": 10}}
    )
    hand2_0050 = 1_000_000 * 0.0014 * 10
    hand2_0056 = 1_000_000 * 0.00335 * 10
    hand2_diff = hand2_0056 - hand2_0050
    by_code = {x["code"]: x["estimated_total_fee_exact"] for x in r2["comparison"]}
    err2 = max(abs(by_code["0050"] - hand2_0050), abs(by_code["0056"] - hand2_0056), abs(r2["summary"]["max_total_fee_diff"] - hand2_diff))
    assert r2["ok"] and err2 < 1e-6
    print(
        f"[手算 2] compare_fee(0050 vs 0056, 100萬, 10年): "
        f"0050={by_code['0050']:,.2f} / 0056={by_code['0056']:,.2f} / 差額={r2['summary']['max_total_fee_diff']:,.2f} (誤差 {err2:.2e}) -> 通過"
    )

    # 案例 3：dividend_estimate("00878", 500,000 元)
    # 手算：00878 參考殖利率 7.0%、季配（4次）-> 年配息 35,000、單季 8,750
    r3 = execute_tool_call(
        {"tool": "dividend_estimate", "args": {"etf_code": "00878", "amount": 500_000}}
    )
    hand3_ann = 500_000 * 0.07
    hand3_qtr = hand3_ann / 4.0
    err3 = max(
        abs(r3["result"]["estimated_annual_dividend_exact"] - hand3_ann),
        abs(r3["result"]["estimated_per_payout_dividend"] - hand3_qtr),
    )
    assert r3["ok"] and err3 < 1e-6
    print(
        f"[手算 3] dividend_estimate(00878, 50萬, 7.0% 季配): "
        f"年配息={r3['result']['estimated_annual_dividend']:,.2f} / 單季={r3['result']['estimated_per_payout_dividend']:,.2f} (誤差 {err3:.2e}) -> 通過"
    )

    # --- 異常輸入全數走 clarify 測試 ---
    bad_cases = [
        ("負數金額", {"tool": "dca_simulate", "args": {"monthly_amount": -5000, "years": 10, "annual_return_pct": 6}}),
        ("年數超範圍(0)", {"tool": "dca_simulate", "args": {"monthly_amount": 5000, "years": 0, "annual_return_pct": 6}}),
        ("年數超範圍(41)", {"tool": "dca_simulate", "args": {"monthly_amount": 5000, "years": 41, "annual_return_pct": 6}}),
        ("未知 ETF(00940)", {"tool": "get_etf_info", "args": {"etf_code": "00940"}}),
        ("缺少必要參數", {"tool": "dca_simulate", "args": {"monthly_amount": 5000}}),
        ("布林偽裝整數", {"tool": "dca_simulate", "args": {"monthly_amount": 5000, "years": True, "annual_return_pct": 5}}),
        ("未知工具名稱", {"tool": "exec_shell", "args": {"cmd": "rm -rf"}}),
    ]
    print("-" * 88)
    for label, call in bad_cases:
        res = execute_tool_call(call)
        assert not res["ok"] and res["tool"] == "clarify" and res["status"] == "clarify"
        print(f"[異常攔截] {label:16s} -> tool=clarify | 原因：{res['reason']}")

    print("=" * 88)
    print(f"全部驗收通過！支援 ETF 白名單（{len(get_etf_whitelist())} 檔）：{', '.join(get_etf_whitelist())}")
    print(f"免責聲明：{DISCLAIMER}")
    return True


if __name__ == "__main__":
    run_self_verification()
