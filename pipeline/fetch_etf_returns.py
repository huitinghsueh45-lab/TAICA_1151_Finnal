"""模組三擴充｜FinMind 自動抓取白名單 ETF 價量與股利並計算「含息還原年度／年化報酬率」。

依 SPEC.md 第 0 節與 AGENTS.md 規則實作：
1. 金鑰安全：僅從環境變數 `FINMIND_TOKEN` 讀取（HTTP `Authorization: Bearer`），絕不寫入程式碼或 log。
2. 免費資料集：僅呼叫 FinMind 免費資料集 `TaiwanStockPrice` 與 `TaiwanStockDividend`
   （不使用需付費權限之 `TaiwanStockPriceAdj`）。
3. 含息＋分割還原演算法：
   - 台灣證交所／櫃買中心每日回報 `close` 與 `spread`（漲跌價差），當日除權息／分割平盤參考價
     `ref_t = close_t - spread_t`。
   - 正常交易日 `ref_t == close_{t-1}`；除息日 `ref_t == close_{t-1} - 現金股利`；
     分割日（如 0050 1 拆 4）`ref_t == close_{t-1} / 分割倍數`。
   - 因此單日含息還原乘數 `factor_t = close_t / ref_t` 可同時正確處理除息再投入與分割，
     並搭配 `TaiwanStockDividend` 交叉紀錄股利發放次數。
4. 節流與斷點：
   - 滾動上限 <= 500 次／小時、間隔 1.0 秒；暫存 CSV 於 `data/raw/etf_{代號}_{資料集}.csv`
     （已列入 `.gitignore`），支援斷點續抓（加 `--force` 可強制更新）。
   - 遇 4xx／403 立即停止並印出已完成清單與原因，嚴禁重試。
5. 誠實揭露：
   - 上市未滿一年（< 365 日曆天）之新掛牌 ETF（如部分主動式 ETF），`cagr_pct` 填 `null`
     不強行年化外推，改提供 `since_inception_return_pct` 並標註上市起始日。
   - 所有歷史報酬率僅供回顧參考，不代表未來表現，亦不取代使用者於試算時自行設定之固定假設。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
ETF_DATA_PATH = REPO_ROOT / "agent" / "etf_data.json"
RAW_DIR = REPO_ROOT / "data" / "raw"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
DEFAULT_START_DATE = "2021-01-01"
MAX_REQUESTS_PER_HOUR = 500
MIN_INTERVAL_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 30
DISCLAIMER = "僅供課程作業，非投資建議。"


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


class FinMindFatalError(RuntimeError):
    """遇到 FinMind 4xx／403 或 API 拒絕時立即中止（嚴禁重試）。"""


class RateLimiter:
    def __init__(self, max_per_hour: int = MAX_REQUESTS_PER_HOUR, min_interval: float = MIN_INTERVAL_SECONDS) -> None:
        self.max_per_hour = max_per_hour
        self.min_interval = min_interval
        self._timestamps: deque[float] = deque()

    def wait_if_needed(self) -> None:
        now = time.monotonic()
        while self._timestamps and (now - self._timestamps[0]) >= 3600.0:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_per_hour:
            sleep_for = 3600.0 - (now - self._timestamps[0]) + 1.0
            print(f"[節流] 已達每小時上限 {self.max_per_hour} 次，等待 {sleep_for:.1f} 秒...", flush=True)
            time.sleep(sleep_for)
        elif self._timestamps:
            elapsed = now - self._timestamps[-1]
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
        self._timestamps.append(time.monotonic())


def get_finmind_token() -> str:
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "找不到環境變數 `FINMIND_TOKEN`。\n"
            "請先於目前 PowerShell 視窗執行：$env:FINMIND_TOKEN = \"你的_FINMIND_TOKEN\"\n"
            "（依 SPEC.md 第 0.2 節，金鑰不得寫入程式碼或 log）"
        )
    return token


def fetch_dataset(
    session: requests.Session,
    limiter: RateLimiter,
    token: str,
    dataset: str,
    stock_id: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """呼叫 FinMind API；遇 4xx/403 立即拋出 FinMindFatalError，不重試。"""
    limiter.wait_if_needed()
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
        "end_date": end_date,
    }
    try:
        resp = session.get(
            FINMIND_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        safe_err = str(exc).replace(token, "[REDACTED]")
        raise FinMindFatalError(f"網路請求失敗（{stock_id}/{dataset}）：{safe_err}") from None

    if 400 <= resp.status_code < 500:
        body_preview = resp.text[:240].replace(token, "[REDACTED]")
        raise FinMindFatalError(
            f"FinMind 回傳 HTTP {resp.status_code}（{stock_id}/{dataset}），依規則立即停止不重試：{body_preview}"
        )
    if resp.status_code != 200:
        body_preview = resp.text[:240].replace(token, "[REDACTED]")
        raise FinMindFatalError(
            f"FinMind 非預期狀態碼 HTTP {resp.status_code}（{stock_id}/{dataset}）：{body_preview}"
        )

    payload = resp.json()
    api_status = payload.get("status")
    if api_status != 200:
        msg = str(payload.get("msg", "")).replace(token, "[REDACTED]")
        raise FinMindFatalError(
            f"FinMind API 回傳非 200（status={api_status}，{stock_id}/{dataset}），立即停止：{msg}"
        )

    rows = payload.get("data") or []
    return pd.DataFrame(rows)


def compute_total_return_stats(
    price_df: pd.DataFrame,
    dividend_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """依 TaiwanStockPrice（含 spread）與 TaiwanStockDividend 計算含息＋分割還原報酬率。"""
    if price_df is None or price_df.empty:
        return {
            "status": "no_price_data",
            "first_trade_date": None,
            "last_trade_date": None,
            "trading_days": 0,
            "span_years": 0.0,
            "annual_returns_pct": {},
            "cagr_pct": None,
            "since_inception_return_pct": None,
            "dividend_events_count": 0,
            "method": "FinMind TaiwanStockPrice（依每日平盤參考價 close - spread 計算含息＋分割還原總報酬）",
            "note": "FinMind 目前尚無此代號交易價量資料（可能為尚未掛牌或資料尚未收錄）。",
        }

    df = price_df.copy()
    for col in ("close", "spread"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = float("nan")

    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0].copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    if len(df) < 2:
        first_d = str(df["date"].iloc[0]) if len(df) == 1 else None
        return {
            "status": "insufficient_days",
            "first_trade_date": first_d,
            "last_trade_date": first_d,
            "trading_days": int(len(df)),
            "span_years": 0.0,
            "annual_returns_pct": {},
            "cagr_pct": None,
            "since_inception_return_pct": None,
            "dividend_events_count": 0,
            "method": "FinMind TaiwanStockPrice（含息＋分割還原總報酬）",
            "note": "交易日數不足 2 日，暫無法計算報酬率。",
        }

    # 整理現金股利事件數（供交叉驗證與紀錄）
    div_by_date: dict[str, float] = {}
    div_count = 0
    if dividend_df is not None and not dividend_df.empty:
        ddf = dividend_df.copy()
        cash_cols = [
            c for c in ("CashEarningsDistribution", "CashStatutorySurplus") if c in ddf.columns
        ]
        if cash_cols:
            cash_total = sum(pd.to_numeric(ddf[c], errors="coerce").fillna(0.0) for c in cash_cols)
            date_col = (
                "CashExDividendTradingDate"
                if "CashExDividendTradingDate" in ddf.columns
                else "date"
            )
            for dt_val, amt in zip(ddf[date_col], cash_total):
                if float(amt) > 0:
                    div_count += 1
                    ds = str(dt_val or "").strip()[:10]
                    if len(ds) == 10:
                        div_by_date[ds] = div_by_date.get(ds, 0.0) + float(amt)

    # 逐日累乘含息＋分割還原財富指數（Wealth Index）
    # 注意：台灣證交所於除息日以「X」標示，FinMind 的 TaiwanStockPrice 會將當日 spread 填為 0.0；
    # 若直接用 ref = close - spread 會把除息日報酬歸零。
    # 因此採三層精確優先序：
    #   1) 除息日（TaiwanStockDividend 記載 cash_d > 0 且非分割日）：
    #      依證交所報酬指數標準公式，以除息平盤參考價 ref_div = c_prev - cash_d 計算 factor = c_curr / ref_div。
    #   2) 股票分割／反分割日（如 0050 2025-06-18 1 拆 4，單日收盤跳動 > 35%）：
    #      以 FinMind 回報之平盤參考價 ref = c_curr - spread 計算 factor = c_curr / ref。
    #   3) 一般交易日：直接以 c_curr / c_prev 計算。
    closes = df["close"].to_numpy(dtype=float)
    spreads = df["spread"].to_numpy(dtype=float)
    dates = df["date"].tolist()

    wealth = [1.0]
    for i in range(1, len(df)):
        c_curr = closes[i]
        c_prev = closes[i - 1]
        sp = spreads[i]
        cash_d = div_by_date.get(dates[i], 0.0)
        is_split_jump = c_prev > 0 and abs(c_curr / c_prev - 1.0) > 0.35

        factor: float | None = None
        if cash_d > 0 and not is_split_jump and c_prev > cash_d:
            ref_div = c_prev - cash_d
            factor = c_curr / ref_div
        elif is_split_jump and math.isfinite(sp):
            ref = c_curr - sp
            if ref > 0 and abs(c_curr / ref - 1.0) <= 0.45:
                factor = c_curr / ref

        if factor is None:
            factor = c_curr / c_prev if c_prev > 0 else 1.0

        wealth.append(wealth[-1] * factor)

    df["wealth"] = wealth
    df["year"] = df["date"].str.slice(0, 4)

    first_date = dates[0]
    last_date = dates[-1]
    span_days = (date.fromisoformat(last_date) - date.fromisoformat(first_date)).days
    span_years = span_days / 365.25

    total_ret_pct = (wealth[-1] / wealth[0] - 1.0) * 100.0
    # 上市滿 1 年才計算年化（CAGR），避免新掛牌數月之短期績效被誇張外推
    cagr_pct: float | None = None
    if span_days >= 365 and wealth[-1] > 0:
        cagr_pct = ((wealth[-1] / wealth[0]) ** (1.0 / span_years) - 1.0) * 100.0

    # 計算各日曆年度含息報酬率（基準為前一年最後交易日；若為上市首年則基準為該檔首個交易日）
    years_sorted = sorted(df["year"].unique().tolist())
    annual_returns_pct: dict[str, float] = {}
    partial_years: list[str] = []

    prev_year_end_wealth: float | None = None
    for idx_y, yr in enumerate(years_sorted):
        sub = df[df["year"] == yr]
        end_w = float(sub["wealth"].iloc[-1])
        if idx_y == 0:
            base_w = float(sub["wealth"].iloc[0])
            first_y_date = str(sub["date"].iloc[0])
            if first_y_date > f"{yr}-01-15":
                partial_years.append(yr)
        else:
            base_w = prev_year_end_wealth if prev_year_end_wealth else float(sub["wealth"].iloc[0])

        yr_ret = (end_w / base_w - 1.0) * 100.0 if base_w > 0 else 0.0
        annual_returns_pct[yr] = round(yr_ret, 2)
        prev_year_end_wealth = end_w

    if last_date < f"{years_sorted[-1]}-12-25" and years_sorted[-1] not in partial_years:
        partial_years.append(years_sorted[-1])

    notes: list[str] = [f"統計區間 {first_date}～{last_date}（{len(df)} 個交易日，約 {span_years:.2f} 年）。"]
    if partial_years:
        notes.append(f"非完整年度：{', '.join(partial_years)}（自掛牌首日或統計截至日計算）。")
    if cagr_pct is None:
        notes.append("掛牌未滿 1 年，不計算年化報酬率（僅列成立以來累積報酬）。")
    notes.append("過去含息績效僅供回顧參考，不代表未來表現。")

    return {
        "status": "ok",
        "first_trade_date": first_date,
        "last_trade_date": last_date,
        "trading_days": int(len(df)),
        "span_years": round(span_years, 2),
        "annual_returns_pct": annual_returns_pct,
        "partial_years": partial_years,
        "cagr_pct": round(cagr_pct, 2) if cagr_pct is not None else None,
        "since_inception_return_pct": round(total_ret_pct, 2),
        "dividend_events_count": div_count,
        "method": "FinMind TaiwanStockPrice ＋ TaiwanStockDividend（除息日以 c_t / (c_{t-1} - 現金股利) 還原，分割日以平盤參考價 close - spread 還原）",
        "note": " ".join(notes),
    }


def _read_cached_csv(csv_path: Path) -> pd.DataFrame:
    """安全讀取暫存 CSV；若為空檔（如不配息 ETF 尚無股利紀錄）回傳空 DataFrame。"""
    if csv_path.stat().st_size <= 4:
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def run_dry_run_self_test() -> bool:
    """離線數學驗證：測試正常交易日、除息日（含 FinMind 真實 spread=0.0 情境）與 1 拆 4 股票分割日。"""
    # 模擬一檔跨 2 年 ETF：
    # 2024-01-02 收 100
    # 2024-07-01 除息 5 元（平盤 95，當日收 96；實務上 FinMind 因證交所「X」標示回傳 spread=0.0 -> 必須仍用 96/95）
    # 2024-12-31 收 105.5（前收 96 -> spread = +9.5 -> 當日 105.5/96）
    # 2025-06-18 1 拆 4 分割（平盤 105.5/4 = 26.375，當日收 26.375 -> spread = 0 -> 單日 0%）
    # 2025-12-31 收 29.0125（前收 26.375 -> spread = +2.6375 -> 當日 +10%）
    syn_price = pd.DataFrame(
        [
            {"date": "2024-01-02", "close": 100.0, "spread": 0.0},
            {"date": "2024-07-01", "close": 96.0, "spread": 0.0},
            {"date": "2024-12-31", "close": 105.5, "spread": 9.5},
            {"date": "2025-06-18", "close": 26.375, "spread": 0.0},
            {"date": "2025-12-31", "close": 29.0125, "spread": 2.6375},
        ]
    )
    syn_div = pd.DataFrame(
        [{"date": "2024-07-01", "CashExDividendTradingDate": "2024-07-01", "CashEarningsDistribution": 5.0}]
    )
    stats = compute_total_return_stats(syn_price, syn_div)
    # 手算 2024：(96/95) * (105.5/96) - 1 = 105.5/95 - 1 = +11.0526% -> 11.05%
    # 手算 2025：1.0 * (29.0125 / 26.375) - 1 = +10.00%
    # 手算累積：(105.5/95) * 1.10 - 1 = +22.1579% -> 22.16%
    assert stats["status"] == "ok"
    assert abs(stats["annual_returns_pct"]["2024"] - 11.05) < 1e-6, stats
    assert abs(stats["annual_returns_pct"]["2025"] - 10.00) < 1e-6, stats
    assert abs(stats["since_inception_return_pct"] - 22.16) < 1e-6, stats
    assert stats["cagr_pct"] is not None
    assert stats["dividend_events_count"] == 1
    print(
        f"[離線驗證通過] 除息＋1拆4分割還原測試：2024={stats['annual_returns_pct']['2024']}%、"
        f"2025={stats['annual_returns_pct']['2025']}%、累積={stats['since_inception_return_pct']}%、"
        f"年化={stats['cagr_pct']}%"
    )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    parser = argparse.ArgumentParser(
        description="使用 FinMind 免費資料集抓取白名單 ETF 價量與股利，計算含息還原年度報酬率並回寫 agent/etf_data.json"
    )
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help=f"起始日期（預設 {DEFAULT_START_DATE}）")
    parser.add_argument("--end-date", default=date.today().isoformat(), help="結束日期（預設今日）")
    parser.add_argument("--force", action="store_true", help="忽略 data/raw/ 既有快取重新抓取")
    parser.add_argument("--dry-run", action="store_true", help="僅執行離線除息與分割還原數學驗證，不呼叫 FinMind")
    args = parser.parse_args(argv)

    if args.dry_run:
        run_dry_run_self_test()
        return 0

    token: str | None = None
    with ETF_DATA_PATH.open("r", encoding="utf-8") as f:
        etf_db = json.load(f)

    etfs: dict[str, dict[str, Any]] = etf_db["etfs"]
    codes = list(etfs.keys())
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    limiter = RateLimiter()
    session = requests.Session()
    completed: list[str] = []
    api_calls = 0
    cache_hits = 0

    print("=" * 94)
    print(f"FinMind ETF 含息還原報酬率抓取與計算（共 {len(codes)} 檔；區間 {args.start_date} ～ {args.end_date}）")
    print("=" * 94)

    try:
        for code in codes:
            price_csv = RAW_DIR / f"etf_{code}_TaiwanStockPrice.csv"
            div_csv = RAW_DIR / f"etf_{code}_TaiwanStockDividend.csv"

            if price_csv.is_file() and not args.force:
                price_df = _read_cached_csv(price_csv)
                cache_hits += 1
            else:
                if token is None:
                    token = get_finmind_token()
                price_df = fetch_dataset(
                    session, limiter, token, "TaiwanStockPrice", code, args.start_date, args.end_date
                )
                price_df.to_csv(price_csv, index=False, encoding="utf-8")
                api_calls += 1

            if div_csv.is_file() and not args.force:
                div_df = _read_cached_csv(div_csv)
                cache_hits += 1
            else:
                if token is None:
                    token = get_finmind_token()
                div_df = fetch_dataset(
                    session, limiter, token, "TaiwanStockDividend", code, args.start_date, args.end_date
                )
                div_df.to_csv(div_csv, index=False, encoding="utf-8")
                api_calls += 1

            stats = compute_total_return_stats(price_df, div_df)
            etfs[code]["historical_returns"] = stats
            completed.append(code)

            cagr_str = f"{stats['cagr_pct']:+.2f}%" if stats["cagr_pct"] is not None else "N/A(未滿1年)"
            tot_str = (
                f"{stats['since_inception_return_pct']:+.2f}%"
                if stats["since_inception_return_pct"] is not None
                else "無資料"
            )
            print(
                f"[{code:6s}] {etfs[code]['name']:10s} ({etfs[code]['etf_type']}) | "
                f"{str(stats['first_trade_date'] or '—'):10s}～{str(stats['last_trade_date'] or '—'):10s} "
                f"({stats['trading_days']:4d}日) | 累積={tot_str:>8s} | 年化={cagr_str:>12s}"
            )
    except FinMindFatalError as exc:
        print("\n" + "!" * 94, file=sys.stderr)
        print(f"[立即停止] {exc}", file=sys.stderr)
        print(f"已完成清單（{len(completed)}/{len(codes)}）：{', '.join(completed) or '無'}", file=sys.stderr)
        print("!" * 94, file=sys.stderr)
        return 1

    etf_db["returns_asof"] = datetime.now().strftime("%Y-%m-%d")
    with ETF_DATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(etf_db, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("-" * 94)
    print(f"已回寫 {ETF_DATA_PATH}（returns_asof={etf_db['returns_asof']}）")
    print(f"本次 FinMind 請求：{api_calls} 次｜快取沿用：{cache_hits} 檔｜完成：{len(completed)}/{len(codes)} 檔")
    print(DISCLAIMER)
    print("=" * 94)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
