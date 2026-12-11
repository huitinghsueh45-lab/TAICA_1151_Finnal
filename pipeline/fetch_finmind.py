"""P1｜抓取台灣 50 候選 50 檔近 5 年（含約 2 個月暖機）FinMind 原始資料。

設計原則（依 SPEC.md 第 0 節與 1.1、P1）：
1. FinMind token 僅從環境變數 FINMIND_TOKEN 讀取，以 HTTP Authorization Bearer 標頭傳送，
   絕不寫入程式碼、CSV 或 log，例外訊息亦自動遮罩 token。
2. 股票清單直接從 repo 根目錄的 real_data.json 讀取（與 W5 update_daily.py 完全一致），
   不自行硬編碼股票清單。
3. 資料集對應 W5 使用的三個 FinMind 資料集（涵蓋全部 8 項特徵與 5 日標籤）：
   - TaiwanStockPrice（收盤價、高低點、成交量）
   - TaiwanStockInstitutionalInvestorsBuySell（外資與投信買賣超）
   - TaiwanStockMarginPurchaseShortSale（融資餘額增減）
   每檔每資料集一次請求抓完整區間（50 × 3 = 150 次請求）。
4. 自我節流：以滾動 1 小時視窗限制每小時不超過 500 次請求（並記錄時間戳記於
   data/raw/.rate_limit_log.json，跨重跑亦有效），且每次請求間隔至少 1 秒。
5. 斷點續抓：每抓完單檔單資料集即以原子寫入存至 data/raw/{代號}_{資料集}.csv；
   重跑時自動跳過已存在檔案，不重複請求。
6. 遇 4xx／403（無論 HTTP 狀態碼或 FinMind JSON status）或外部 API 錯誤時，
   立即停止、不重試，並印出錯誤原因與已完成清單。
7. 結束時輸出完整摘要表（每檔資料列數、起訖日期、缺漏資料集、缺漏率與上市較晚／
   交易日偏少提示）。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import requests

API_URL = "https://api.finmindtrade.com/api/v4/data"
ENV_TOKEN_NAME = "FINMIND_TOKEN"

# 沿用 W5 update_daily.py 所使用的三個 FinMind 資料集（已涵蓋全部 8 項特徵與標籤）
DEFAULT_DATASETS: tuple[str, ...] = (
    "TaiwanStockPrice",
    "TaiwanStockInstitutionalInvestorsBuySell",
    "TaiwanStockMarginPurchaseShortSale",
)

# 當 API 合法回傳 status=200 且 data=[] 時的後備欄位表頭，避免後續 pandas.read_csv 發生 EmptyDataError
FALLBACK_HEADERS: dict[str, list[str]] = {
    "TaiwanStockPrice": [
        "date",
        "stock_id",
        "Trading_Volume",
        "Trading_money",
        "open",
        "max",
        "min",
        "close",
        "spread",
        "Trading_turnover",
    ],
    "TaiwanStockInstitutionalInvestorsBuySell": [
        "date",
        "stock_id",
        "buy",
        "name",
        "sell",
    ],
    "TaiwanStockMarginPurchaseShortSale": [
        "date",
        "stock_id",
        "MarginPurchaseBuy",
        "MarginPurchaseCashRepayment",
        "MarginPurchaseLimit",
        "MarginPurchaseSell",
        "MarginPurchaseTodayBalance",
        "MarginPurchaseYesterdayBalance",
        "Note",
        "OffsetLoanAndShort",
        "ShortSaleBuy",
        "ShortSaleCashRepayment",
        "ShortSaleLimit",
        "ShortSaleSell",
        "ShortSaleTodayBalance",
        "ShortSaleYesterdayBalance",
    ],
}

DATASET_SHORT_LABELS: dict[str, str] = {
    "TaiwanStockPrice": "Price",
    "TaiwanStockInstitutionalInvestorsBuySell": "Inst",
    "TaiwanStockMarginPurchaseShortSale": "Margin",
}

MAX_ALLOWED_PER_HOUR = 500
RATE_WINDOW_SECONDS = 3600.0
DEFAULT_MIN_INTERVAL = 1.0
DEFAULT_YEARS = 5
DEFAULT_WARMUP_DAYS = 65  # 約 2 個月（≈ 45 個交易日），足以覆蓋 20 日均線＋20 日視窗暖機
DEFAULT_TIMEOUT = 60

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STOCKS_SOURCE = REPO_ROOT / "real_data.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SUMMARY_MD = REPO_ROOT / "docs" / "p1_fetch_summary.md"
RATE_LIMIT_LOG_NAME = ".rate_limit_log.json"
SUMMARY_JSON_NAME = "fetch_summary.json"


class FinMindAPIError(RuntimeError):
    """FinMind API 錯誤（遇 4xx/403 或其他異常時立即中止，不得重試）。"""

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        api_status: int | None = None,
        is_4xx: bool = False,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.api_status = api_status
        self.is_4xx = is_4xx


def configure_console_utf8() -> None:
    """避免 Windows 主控台預設編碼造成中文輸出失敗。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def sanitize_text(text: str, secret: str = "") -> str:
    """移除文字中可能殘留的敏感 token。"""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def subtract_years(base_date: dt.date, years: int) -> dt.date:
    """將日期往前推指定年數，妥善處理閏年 2/29。"""
    target_year = base_date.year - years
    try:
        return base_date.replace(year=target_year)
    except ValueError:
        return dt.date(target_year, 2, 28)


def compute_date_range(
    *,
    end_date: dt.date | None = None,
    years: int = DEFAULT_YEARS,
    warmup_days: int = DEFAULT_WARMUP_DAYS,
    start_date_override: str | None = None,
    end_date_override: str | None = None,
) -> tuple[str, str]:
    """計算抓取起訖日期（預設近 5 年＋約 2 個月暖機）。"""
    if end_date_override:
        end = dt.date.fromisoformat(end_date_override)
    else:
        end = end_date or dt.date.today()

    if start_date_override:
        start = dt.date.fromisoformat(start_date_override)
    else:
        if years <= 0:
            raise ValueError("years 必須為正整數")
        if warmup_days < 0:
            raise ValueError("warmup_days 不得為負數")
        start = subtract_years(end, years) - dt.timedelta(days=warmup_days)

    if start > end:
        raise ValueError(f"起始日期 ({start}) 不得晚於結束日期 ({end})")
    return start.isoformat(), end.isoformat()


def load_stocks_from_real_data(source_path: Path) -> list[dict[str, str]]:
    """從 real_data.json 讀取與 W5 一致的 50 檔股票清單（不硬編碼）。"""
    if not source_path.is_file():
        raise FileNotFoundError(f"找不到股票清單來源檔：{source_path}")

    with source_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    raw_stocks = payload.get("stocks")
    if not isinstance(raw_stocks, list) or not raw_stocks:
        raise ValueError(f"{source_path} 缺少有效的 stocks 清單")

    stocks: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_stocks):
        if not isinstance(item, dict) or not item.get("id"):
            raise ValueError(f"{source_path} 第 {idx} 筆股票缺少 id 欄位")
        sid = str(item["id"]).strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        name = str(item.get("name", "")).strip()
        stocks.append({"id": sid, "name": name})

    if not stocks:
        raise ValueError(f"{source_path} 無法解析出任何有效股票代號")
    return stocks


class HourlyRateLimiter:
    """滾動 1 小時視窗自我節流器（上限 <= 500 次/小時）＋基本請求間隔。"""

    def __init__(
        self,
        *,
        max_per_hour: int = MAX_ALLOWED_PER_HOUR,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        window_seconds: float = RATE_WINDOW_SECONDS,
        state_file: Path | None = None,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (1 <= max_per_hour <= MAX_ALLOWED_PER_HOUR):
            raise ValueError(
                f"max_per_hour 必須介於 1 與 {MAX_ALLOWED_PER_HOUR} 之間，收到：{max_per_hour}"
            )
        if min_interval < 0:
            raise ValueError("min_interval 不得為負數")

        self.max_per_hour = max_per_hour
        self.min_interval = min_interval
        self.window_seconds = window_seconds
        self.state_file = state_file
        self.clock = clock
        self.sleeper = sleeper
        self.timestamps: list[float] = []
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_file or not self.state_file.is_file():
            return
        try:
            with self.state_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                now = self.clock()
                self.timestamps = sorted(
                    float(ts)
                    for ts in data
                    if isinstance(ts, (int, float)) and (now - float(ts)) < self.window_seconds
                )
        except Exception:
            self.timestamps = []

    def _save_state(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(self.timestamps, f)
            os.replace(tmp_path, self.state_file)
        except Exception:
            pass

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self.timestamps = [ts for ts in self.timestamps if ts > cutoff]

    def recent_count(self) -> int:
        self._prune(self.clock())
        return len(self.timestamps)

    def acquire(self) -> None:
        """在發送下一次 API 請求前等待至符合節流規則，並記錄本次請求時間。"""
        now = self.clock()
        self._prune(now)

        # 1. 滾動 1 小時上限檢查（嚴格 <= max_per_hour）
        while len(self.timestamps) >= self.max_per_hour:
            oldest = self.timestamps[0]
            wait_sec = (oldest + self.window_seconds) - now + 0.5
            if wait_sec > 0:
                print(
                    f"[節流] 最近 1 小時已請求 {len(self.timestamps)}/{self.max_per_hour} 次，"
                    f"等待 {wait_sec:.1f} 秒後繼續...",
                    flush=True,
                )
                self.sleeper(wait_sec)
            now = self.clock()
            self._prune(now)

        # 2. 連續請求最小間隔
        if self.timestamps and self.min_interval > 0:
            elapsed = now - self.timestamps[-1]
            if elapsed < self.min_interval:
                self.sleeper(self.min_interval - elapsed)
                now = self.clock()
                self._prune(now)

        self.timestamps.append(now)
        self._save_state()


def _parse_int_status(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def fetch_dataset(
    session: requests.Session,
    *,
    token: str,
    dataset: str,
    stock_id: str,
    start_date: str,
    end_date: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict[str, Any]]:
    """單次請求抓取單檔單資料集完整區間；遇任何 4xx/403 或錯誤立即拋出例外（不重試）。"""
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
        "end_date": end_date,
    }

    try:
        resp = session.get(API_URL, headers=headers, params=params, timeout=timeout)
    except requests.RequestException as exc:
        safe_err = sanitize_text(str(exc), token)
        raise FinMindAPIError(f"網路請求例外（{stock_id} / {dataset}）：{safe_err}") from None

    # 嘗試解析 JSON，便於在 HTTP 4xx 時也取出 FinMind 的具體 msg
    payload: dict[str, Any] | None = None
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            payload = parsed
    except ValueError:
        payload = None

    api_status = _parse_int_status(payload.get("status")) if payload else None
    api_msg = sanitize_text(str(payload.get("msg", "")), token) if payload else ""
    body_preview = sanitize_text(resp.text[:200].replace("\n", " "), token)

    # 1. HTTP 4xx（含 400/401/402/403/404/429）：立即停止，絕不重試
    if 400 <= resp.status_code < 500:
        detail = api_msg or body_preview or resp.reason
        raise FinMindAPIError(
            f"HTTP {resp.status_code} 客戶端／額度／封鎖錯誤（{stock_id} / {dataset}）：{detail}",
            http_status=resp.status_code,
            api_status=api_status,
            is_4xx=True,
        )

    # 2. 其他非 200 HTTP 狀態（例如 5xx）：依規則立即停止並回報，不重試
    if resp.status_code != 200:
        detail = api_msg or body_preview or resp.reason
        raise FinMindAPIError(
            f"HTTP {resp.status_code} 非預期回應（{stock_id} / {dataset}）：{detail}",
            http_status=resp.status_code,
            api_status=api_status,
            is_4xx=False,
        )

    if payload is None:
        raise FinMindAPIError(
            f"回應內容非合法 JSON（{stock_id} / {dataset}）：{body_preview}",
            http_status=resp.status_code,
        )

    # 3. FinMind JSON 內的 status 4xx（常見於 400 TokenIllegal、402 超額、403 IP banned）
    if api_status is not None and 400 <= api_status < 500:
        raise FinMindAPIError(
            f"FinMind API status={api_status}（{stock_id} / {dataset}）：{api_msg or '未提供詳細訊息'}",
            http_status=resp.status_code,
            api_status=api_status,
            is_4xx=True,
        )

    if api_status != 200:
        raise FinMindAPIError(
            f"FinMind API 回傳非 200 狀態 status={payload.get('status')}（{stock_id} / {dataset}）："
            f"{api_msg or '未提供詳細訊息'}",
            http_status=resp.status_code,
            api_status=api_status,
            is_4xx=False,
        )

    rows = payload.get("data")
    if not isinstance(rows, list):
        raise FinMindAPIError(
            f"FinMind API 回應缺少 data 清單（{stock_id} / {dataset}）",
            http_status=resp.status_code,
            api_status=api_status,
        )
    return rows


def write_rows_to_csv_atomic(
    out_path: Path,
    rows: list[dict[str, Any]],
    dataset: str,
) -> None:
    """以原子寫入（先寫暫存檔再 os.replace）存成 CSV，避免中斷產生半成品。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        fieldnames: list[str] = []
        seen_fields: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen_fields:
                    seen_fields.add(key)
                    fieldnames.append(key)
    else:
        fieldnames = list(FALLBACK_HEADERS.get(dataset, ["date", "stock_id"]))

    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            if rows:
                writer.writerows(rows)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def inspect_csv(csv_path: Path) -> dict[str, Any]:
    """讀取單一 CSV 檔，計算列數與日期起訖（僅依賴標準函式庫 csv）。"""
    if not csv_path.is_file():
        return {"exists": False, "rows": 0, "min_date": None, "max_date": None}

    row_count = 0
    min_date: str | None = None
    max_date: str | None = None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            dval = (row.get("date") or "").strip()
            if dval:
                if min_date is None or dval < min_date:
                    min_date = dval
                if max_date is None or dval > max_date:
                    max_date = dval

    return {
        "exists": True,
        "rows": row_count,
        "min_date": min_date,
        "max_date": max_date,
    }


def build_summary(
    stocks: Sequence[dict[str, str]],
    datasets: Sequence[str],
    out_dir: Path,
    *,
    requested_start: str,
    requested_end: str,
) -> dict[str, Any]:
    """彙整所有股票與資料集的實際檔案狀態、列數、起訖日期、缺漏率與異常提示。"""
    per_stock: list[dict[str, Any]] = []
    price_row_counts: list[int] = []

    total_expected_files = len(stocks) * len(datasets)
    existing_nonempty_files = 0
    empty_files = 0
    missing_files = 0

    for stock in stocks:
        sid = stock["id"]
        name = stock.get("name", "")
        ds_stats: dict[str, dict[str, Any]] = {}
        missing_or_empty: list[str] = []

        for ds in datasets:
            info = inspect_csv(out_dir / f"{sid}_{ds}.csv")
            ds_stats[ds] = info
            if not info["exists"]:
                missing_files += 1
                missing_or_empty.append(f"{ds}(未抓取)")
            elif info["rows"] == 0:
                empty_files += 1
                missing_or_empty.append(f"{ds}(0筆)")
            else:
                existing_nonempty_files += 1

        # 起訖日期優先以 TaiwanStockPrice 為主，若缺少則取其他資料集聯集
        price_info = ds_stats.get("TaiwanStockPrice")
        if price_info and price_info["rows"] > 0:
            start_d = price_info["min_date"]
            end_d = price_info["max_date"]
            price_row_counts.append(price_info["rows"])
        else:
            mins = [v["min_date"] for v in ds_stats.values() if v["min_date"]]
            maxs = [v["max_date"] for v in ds_stats.values() if v["max_date"]]
            start_d = min(mins) if mins else None
            end_d = max(maxs) if maxs else None

        per_stock.append(
            {
                "id": sid,
                "name": name,
                "datasets": ds_stats,
                "total_rows": sum(v["rows"] for v in ds_stats.values()),
                "start_date": start_d,
                "end_date": end_d,
                "missing_datasets": missing_or_empty,
                "notes": [],
            }
        )

    # 偵測上市較晚或交易日數明顯偏少（可能停牌）
    median_price_rows = statistics.median(price_row_counts) if price_row_counts else 0
    late_threshold = (
        dt.date.fromisoformat(requested_start) + dt.timedelta(days=30)
    ).isoformat()

    flagged_stocks: list[dict[str, Any]] = []
    for entry in per_stock:
        notes: list[str] = []
        price_info = entry["datasets"].get("TaiwanStockPrice")
        if entry["start_date"] and entry["start_date"] > late_threshold:
            notes.append(f"起始日較晚({entry['start_date']})")
        if (
            price_info
            and price_info["rows"] > 0
            and median_price_rows > 0
            and price_info["rows"] < median_price_rows * 0.90
        ):
            notes.append(
                f"Price列數偏少({price_info['rows']}/{int(median_price_rows)})"
            )
        entry["notes"] = notes
        if entry["missing_datasets"] or notes:
            flagged_stocks.append(entry)

    complete_stocks = sum(1 for e in per_stock if not e["missing_datasets"])
    missing_rate = (
        (missing_files + empty_files) / total_expected_files
        if total_expected_files > 0
        else 0.0
    )

    return {
        "requested_start": requested_start,
        "requested_end": requested_end,
        "datasets": list(datasets),
        "total_stocks": len(stocks),
        "complete_stocks": complete_stocks,
        "total_expected_files": total_expected_files,
        "existing_nonempty_files": existing_nonempty_files,
        "empty_files": empty_files,
        "missing_files": missing_files,
        "missing_rate": missing_rate,
        "median_price_rows": int(median_price_rows) if median_price_rows else 0,
        "per_stock": per_stock,
        "flagged_stocks": flagged_stocks,
    }


def print_summary_table(
    summary: dict[str, Any],
    *,
    fetched_this_run: int,
    skipped_this_run: int,
) -> None:
    """列印易讀的摘要表（每檔資料列數、起訖日期、缺漏資料集與整體統計）。"""
    datasets: list[str] = summary["datasets"]
    short_names = [DATASET_SHORT_LABELS.get(ds, ds) for ds in datasets]

    print("\n" + "=" * 96)
    print("P1 資料抓取摘要表")
    print("=" * 96)
    print(
        f"目標區間：{summary['requested_start']} ~ {summary['requested_end']} | "
        f"股票數：{summary['total_stocks']} | 資料集：{', '.join(datasets)}"
    )
    print(
        f"本次實際請求：{fetched_this_run} 次 | 斷點續抓略過：{skipped_this_run} 檔 | "
        f"完整無缺股票：{summary['complete_stocks']}/{summary['total_stocks']}"
    )
    print(
        f"檔案狀態：有效非空 {summary['existing_nonempty_files']}/{summary['total_expected_files']}、"
        f"空檔(0筆) {summary['empty_files']}、未抓取 {summary['missing_files']} | "
        f"缺漏率：{summary['missing_rate']:.2%}"
    )
    if summary["median_price_rows"]:
        print(f"Price 交易日數中位數：{summary['median_price_rows']} 筆")
    print("-" * 96)

    header_cols = (
        ["代號", "名稱"]
        + [f"{sn}列數" for sn in short_names]
        + ["總列數", "起始日期", "結束日期", "缺漏資料集", "備註"]
    )
    print(" | ".join(header_cols))
    print("-" * 96)

    for item in summary["per_stock"]:
        ds_counts = [str(item["datasets"][ds]["rows"]) for ds in datasets]
        missing_str = ", ".join(item["missing_datasets"]) if item["missing_datasets"] else "無"
        notes_str = "；".join(item["notes"]) if item["notes"] else "-"
        row_cols = (
            [item["id"], item["name"]]
            + ds_counts
            + [
                str(item["total_rows"]),
                item["start_date"] or "-",
                item["end_date"] or "-",
                missing_str,
                notes_str,
            ]
        )
        print(" | ".join(row_cols))

    print("-" * 96)
    flagged = summary["flagged_stocks"]
    if flagged:
        print(f"缺漏／上市較晚／交易日偏少明細（共 {len(flagged)} 檔）：")
        for item in flagged:
            parts: list[str] = []
            if item["missing_datasets"]:
                parts.append("缺漏=" + ", ".join(item["missing_datasets"]))
            if item["notes"]:
                parts.append("提示=" + "；".join(item["notes"]))
            print(f"  - {item['id']} {item['name']}：{' | '.join(parts)}")
    else:
        print("所有 50 檔股票與資料集皆完整，無缺漏或起始日異常。")

    print("=" * 96)
    print("免責聲明：僅供課程作業，非投資建議。")


def render_summary_markdown(
    summary: dict[str, Any],
    *,
    fetched_this_run: int,
    skipped_this_run: int,
    generated_at: str | None = None,
) -> str:
    """將抓取摘要轉換為 GitHub Flavored Markdown 報告。"""
    datasets: list[str] = summary["datasets"]
    short_names = [DATASET_SHORT_LABELS.get(ds, ds) for ds in datasets]
    ts = generated_at or dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime(
        "%Y-%m-%d %H:%M（台灣時間）"
    )

    lines: list[str] = [
        "# P1 資料抓取摘要表（台灣 50 候選 50 檔｜近 5 年＋約 2 個月暖機）",
        "",
        f"- **產出時間**：{ts}",
        f"- **目標區間**：`{summary['requested_start']}` ～ `{summary['requested_end']}`",
        f"- **股票來源**：`real_data.json`（與 W5 一致，共 {summary['total_stocks']} 檔）",
        f"- **資料集**：{', '.join(f'`{ds}`' for ds in datasets)}",
        f"- **本次實際請求**：{fetched_this_run} 次｜**斷點續抓略過**：{skipped_this_run} 檔",
        f"- **完整無缺股票**：{summary['complete_stocks']} / {summary['total_stocks']} 檔",
        (
            f"- **檔案狀態**：有效非空 {summary['existing_nonempty_files']} / "
            f"{summary['total_expected_files']}、空檔（0 筆）{summary['empty_files']}、"
            f"未抓取 {summary['missing_files']}（**缺漏率：{summary['missing_rate']:.2%}**）"
        ),
    ]
    if summary["median_price_rows"]:
        lines.append(f"- **Price 交易日數中位數**：{summary['median_price_rows']} 筆")

    if summary["existing_nonempty_files"] == 0 and summary["missing_files"] == summary["total_expected_files"]:
        lines.extend(
            [
                "",
                "> **狀態說明**：目前 `data/raw/` 尚未執行線上抓取（需先設定環境變數 `FINMIND_TOKEN`）。"
                "請設定 `FINMIND_TOKEN` 後執行 `python pipeline/fetch_finmind.py`，完成後本檔將自動更新為實際抓取結果。",
            ]
        )

    lines.extend(["", "## 各股抓取結果明細", ""])

    header_cols = (
        ["代號", "名稱"]
        + [f"{sn} 列數" for sn in short_names]
        + ["總列數", "起始日期", "結束日期", "缺漏資料集", "備註"]
    )
    align_cols = (
        [":---:", "---"]
        + ["---:" for _ in short_names]
        + ["---:", ":---:", ":---:", "---", "---"]
    )
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(align_cols) + " |")

    for item in summary["per_stock"]:
        ds_counts = [str(item["datasets"][ds]["rows"]) for ds in datasets]
        missing_str = (
            ", ".join(item["missing_datasets"]) if item["missing_datasets"] else "無"
        )
        notes_str = "；".join(item["notes"]) if item["notes"] else "-"
        row_cols = (
            [item["id"], item["name"]]
            + ds_counts
            + [
                str(item["total_rows"]),
                item["start_date"] or "-",
                item["end_date"] or "-",
                missing_str,
                notes_str,
            ]
        )
        lines.append("| " + " | ".join(row_cols) + " |")

    lines.extend(["", "## 缺漏／上市較晚／交易日偏少說明", ""])
    flagged = summary["flagged_stocks"]
    if not flagged:
        lines.append("所有 50 檔股票與資料集皆完整，無缺漏、上市較晚或交易日異常情形。")
    elif summary["existing_nonempty_files"] == 0 and summary["missing_files"] == summary["total_expected_files"]:
        lines.append(
            f"目前全部 {summary['total_stocks']} 檔（{summary['total_expected_files']} 個檔案）尚未抓取；"
            "待設定 `FINMIND_TOKEN` 並執行 `python pipeline/fetch_finmind.py` 後，此區將自動列出實際缺漏、停牌或上市較晚個股。"
        )
    else:
        lines.append(f"共偵測到 **{len(flagged)}** 檔有缺漏、起始日較晚或交易日數偏少：")
        lines.append("")
        for item in flagged:
            parts: list[str] = []
            if item["missing_datasets"]:
                parts.append("缺漏：" + ", ".join(item["missing_datasets"]))
            if item["notes"]:
                parts.append("提示：" + "；".join(item["notes"]))
            lines.append(f"- **{item['id']} {item['name']}**：{'｜'.join(parts)}")

    lines.extend(["", "---", "", "*免責聲明：僅供課程作業，非投資建議。*", ""])
    return "\n".join(lines)


def write_summary_markdown(
    md_path: Path,
    summary: dict[str, Any],
    *,
    fetched_this_run: int,
    skipped_this_run: int,
) -> None:
    """以原子寫入方式輸出 Markdown 摘要檔。"""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_summary_markdown(
        summary,
        fetched_this_run=fetched_this_run,
        skipped_this_run=skipped_this_run,
    )
    tmp_path = md_path.with_name(f".{md_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp_path, md_path)


def print_abort_report(
    err: FinMindAPIError,
    *,
    failed_stock: dict[str, str],
    failed_dataset: str,
    completed_this_run: Sequence[str],
    skipped_existing: Sequence[str],
) -> None:
    """遇 4xx/403 或 API 異常停止時，印出明確原因與已完成清單。"""
    print("\n" + "!" * 96, file=sys.stderr)
    print("[立即停止] FinMind API 請求失敗（不重試）", file=sys.stderr)
    print("!" * 96, file=sys.stderr)
    print(f"失敗標的：{failed_stock['id']} {failed_stock.get('name', '')} / {failed_dataset}", file=sys.stderr)
    if err.http_status is not None:
        print(f"HTTP 狀態碼：{err.http_status}", file=sys.stderr)
    if err.api_status is not None:
        print(f"FinMind status：{err.api_status}", file=sys.stderr)
    print(f"失敗原因：{err}", file=sys.stderr)

    if err.http_status == 403 or err.api_status == 403:
        print(
            "說明：FinMind 回傳 403（可能為 IP 暫時封鎖或權限拒絕），請勿繼續重試，"
            "確認 token 有效並等待封鎖解除後再重新執行（重跑會自動斷點續抓）。",
            file=sys.stderr,
        )
    elif err.http_status == 402 or err.api_status == 402:
        print(
            "說明：FinMind 回傳 402（每小時請求額度已用完），請等下個小時額度重置後再重跑（自動續抓）。",
            file=sys.stderr,
        )

    all_done = list(skipped_existing) + list(completed_this_run)
    print(
        f"\n已完成清單（共 {len(all_done)} 檔；先前已存在 {len(skipped_existing)} 檔、"
        f"本次新完成 {len(completed_this_run)} 檔）：",
        file=sys.stderr,
    )
    if all_done:
        for name in all_done:
            print(f"  - {name}", file=sys.stderr)
    else:
        print("  （尚無已完成檔案）", file=sys.stderr)

    print("提示：修正原因或待額度重置後，直接重跑相同指令即可從斷點續抓。", file=sys.stderr)
    print("!" * 96, file=sys.stderr)


def run_fetch(
    *,
    stocks_source: Path = DEFAULT_STOCKS_SOURCE,
    out_dir: Path = DEFAULT_OUT_DIR,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    years: int = DEFAULT_YEARS,
    warmup_days: int = DEFAULT_WARMUP_DAYS,
    start_date_override: str | None = None,
    end_date_override: str | None = None,
    max_per_hour: int = MAX_ALLOWED_PER_HOUR,
    min_interval: float = DEFAULT_MIN_INTERVAL,
    timeout: int = DEFAULT_TIMEOUT,
    summary_only: bool = False,
    summary_md_path: Path | None = DEFAULT_SUMMARY_MD,
    session: requests.Session | None = None,
    rate_limiter: HourlyRateLimiter | None = None,
    today: dt.date | None = None,
) -> int:
    """執行 P1 抓取流程，回傳退出碼（0 成功、1 設定錯誤、2 API 失敗中止）。"""
    stocks = load_stocks_from_real_data(stocks_source)
    start_date, end_date = compute_date_range(
        end_date=today,
        years=years,
        warmup_days=warmup_days,
        start_date_override=start_date_override,
        end_date_override=end_date_override,
    )

    if summary_only:
        summary = build_summary(
            stocks,
            datasets,
            out_dir,
            requested_start=start_date,
            requested_end=end_date,
        )
        print_summary_table(summary, fetched_this_run=0, skipped_this_run=0)
        if summary_md_path is not None:
            write_summary_markdown(
                summary_md_path,
                summary,
                fetched_this_run=0,
                skipped_this_run=0,
            )
            print(f"摘要 Markdown 已儲存：{summary_md_path}")
        return 0

    token = os.environ.get(ENV_TOKEN_NAME, "").strip()
    if not token:
        print(
            f"[錯誤] 找不到環境變數 {ENV_TOKEN_NAME}。依規格書規定，FinMind token 只能從環境變數讀取。\n"
            f"請先設定後再執行，例如：\n"
            f'  PowerShell: $env:{ENV_TOKEN_NAME} = "你的_TOKEN"; python pipeline/fetch_finmind.py\n'
            f'  Bash/Colab: export {ENV_TOKEN_NAME}="你的_TOKEN" && python pipeline/fetch_finmind.py',
            file=sys.stderr,
        )
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    limiter = rate_limiter or HourlyRateLimiter(
        max_per_hour=max_per_hour,
        min_interval=min_interval,
        state_file=out_dir / RATE_LIMIT_LOG_NAME,
    )

    total_tasks = len(stocks) * len(datasets)
    print(
        f"開始抓取 FinMind 資料：股票 {len(stocks)} 檔（來源：{stocks_source.name}）× "
        f"{len(datasets)} 資料集 = {total_tasks} 檔"
    )
    print(
        f"日期區間：{start_date} ~ {end_date} | 輸出目錄：{out_dir} | "
        f"自我節流上限：{limiter.max_per_hour} 次/小時（最小間隔 {limiter.min_interval:.1f} 秒）",
        flush=True,
    )

    completed_this_run: list[str] = []
    skipped_existing: list[str] = []

    owns_session = session is None
    sess = session or requests.Session()
    try:
        for s_idx, stock in enumerate(stocks, start=1):
            sid = stock["id"]
            sname = stock.get("name", "")
            for ds in datasets:
                filename = f"{sid}_{ds}.csv"
                out_path = out_dir / filename

                # 斷點續抓：已存在檔案直接跳過
                if out_path.is_file():
                    skipped_existing.append(filename)
                    continue

                limiter.acquire()
                try:
                    rows = fetch_dataset(
                        sess,
                        token=token,
                        dataset=ds,
                        stock_id=sid,
                        start_date=start_date,
                        end_date=end_date,
                        timeout=timeout,
                    )
                except FinMindAPIError as err:
                    print_abort_report(
                        err,
                        failed_stock=stock,
                        failed_dataset=ds,
                        completed_this_run=completed_this_run,
                        skipped_existing=skipped_existing,
                    )
                    return 2

                write_rows_to_csv_atomic(out_path, rows, ds)
                completed_this_run.append(filename)

                dates = [str(r.get("date", "")).strip() for r in rows if r.get("date")]
                span = f"{min(dates)} ~ {max(dates)}" if dates else "無資料"
                print(
                    f"[{s_idx:>2}/{len(stocks)}] {sid} {sname} | {ds}: {len(rows)} 筆 ({span}) -> {filename}",
                    flush=True,
                )
    finally:
        if owns_session:
            sess.close()

    summary = build_summary(
        stocks,
        datasets,
        out_dir,
        requested_start=start_date,
        requested_end=end_date,
    )
    print_summary_table(
        summary,
        fetched_this_run=len(completed_this_run),
        skipped_this_run=len(skipped_existing),
    )

    # 將摘要同步存至 data/raw/fetch_summary.json（該目錄已列入 .gitignore）
    summary_path = out_dir / SUMMARY_JSON_NAME
    tmp_summary = out_dir / f".{SUMMARY_JSON_NAME}.tmp"
    with tmp_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    os.replace(tmp_summary, summary_path)
    print(f"摘要 JSON 已儲存：{summary_path}")

    if summary_md_path is not None:
        write_summary_markdown(
            summary_md_path,
            summary,
            fetched_this_run=len(completed_this_run),
            skipped_this_run=len(skipped_existing),
        )
        print(f"摘要 Markdown 已儲存：{summary_md_path}")

    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="抓取台灣 50 候選 50 檔近 5 年（含約 2 個月暖機）FinMind 原始資料（P1）。"
    )
    parser.add_argument(
        "--stocks-source",
        type=Path,
        default=DEFAULT_STOCKS_SOURCE,
        help="股票清單 JSON 來源（預設：real_data.json，與 W5 一致）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="CSV 輸出目錄（預設：data/raw）",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="要抓取的 FinMind 資料集清單（預設為 W5 使用的三個資料集）",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=DEFAULT_YEARS,
        help="回溯年數（預設：5；備案可改 3）",
    )
    parser.add_argument(
        "--warmup-days",
        type=int,
        default=DEFAULT_WARMUP_DAYS,
        help="額外往前抓取的暖機日曆天數（預設：65 天，約 2 個月）",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="手動指定起始日期（YYYY-MM-DD）；未指定時依 --years 與 --warmup-days 計算",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="手動指定結束日期（YYYY-MM-DD）；預設為今日",
    )
    parser.add_argument(
        "--max-per-hour",
        type=int,
        default=MAX_ALLOWED_PER_HOUR,
        help=f"每小時最大請求數（預設且上限：{MAX_ALLOWED_PER_HOUR}）",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=DEFAULT_MIN_INTERVAL,
        help=f"相鄰兩次請求的最小間隔秒數（預設：{DEFAULT_MIN_INTERVAL}）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"單次 HTTP 請求逾時秒數（預設：{DEFAULT_TIMEOUT}）",
    )
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=DEFAULT_SUMMARY_MD,
        help="摘要表 Markdown 輸出路徑（預設：docs/p1_fetch_summary.md）",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="不呼叫 API，僅掃描現有 data/raw 並輸出摘要表與 Markdown 檔案",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    args = parse_args(argv)
    try:
        return run_fetch(
            stocks_source=args.stocks_source,
            out_dir=args.out_dir,
            datasets=args.datasets,
            years=args.years,
            warmup_days=args.warmup_days,
            start_date_override=args.start_date,
            end_date_override=args.end_date,
            max_per_hour=args.max_per_hour,
            min_interval=args.min_interval,
            timeout=args.timeout,
            summary_only=args.summary_only,
            summary_md_path=args.summary_md,
        )
    except ValueError as exc:
        print(f"[參數錯誤] {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"[檔案錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
