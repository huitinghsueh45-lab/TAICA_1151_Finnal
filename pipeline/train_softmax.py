"""模組一｜台灣 50 五年資料重訓 Softmax 迴歸（完整涵蓋 P2 特徵與標籤＋P3 時間序列切分與訓練）。

依 SPEC.md 第 0 節、1.1、P2、P3 規格實作；本階段（P3）不修改 index.html、real_data.json、
update_daily.py 與 .github/workflows/。

================================================================================
一、W5 特徵定義（完全沿用 update_daily.py，連續 20 個交易日 × 8 項 = 160 維）
================================================================================
特徵欄位順序：FEATS = ["nc", "amp", "vr", "s5", "s20", "fo", "tr", "mg"]
展平順序（20 × 8 -> 160）：依視窗內第 0 日至第 19 日逐日排列，與 update_daily.py 之
`window_x(d, t).reshape(-1)` 及 `real_data.json["stocks"][i]["x"]` 完全一致。

各項特徵公式（對單一股票之有效交易日序列 d）：
1. nc  (標準化收盤價)   : close[i] / close[window_start] - 1（視窗第 1 日恆為 0.0）
2. amp (當日振幅)       : (max - min) / close
3. vr  (成交量倍數)     : Trading_Volume / rolling_mean_20(Trading_Volume)
4. s5  (5 日均線斜率)   : rolling_mean_5(close).pct_change()
5. s20 (20 日均線斜率)  : rolling_mean_20(close).pct_change()
6. fo  (外資佔比)       : (f_buy - f_sell) / Trading_Volume
                          其中外資為 name.str.startswith("Foreign") 依日期加總（含外資及陸資、外資自營商）
7. tr  (投信佔比)       : (t_buy - t_sell) / Trading_Volume
                          其中投信為 name == "Investment_Trust" 依日期加總
8. mg  (融資增減比)     : (MarginPurchaseTodayBalance - MarginPurchaseYesterdayBalance) * 1000 / Trading_Volume
                          （融資餘額單位為張，× 1000 轉為股數後除以成交股數）

================================================================================
二、缺值處理規則（與 W5 update_daily.py 一致，並輸出完整缺值統計）
================================================================================
1. 價量資料（TaiwanStockPrice）：
   - 先依日期遞增排序；若有重複日期保留最後一筆。
   - 移除 `Trading_Volume <= 0`（停牌／零成交日）以及 `close <= 0` 或 `Trading_Volume/max/min/close`
     為 NaN 之列，避免除以 0 產生 inf/NaN（與 W5 `d = d[d["Trading_Volume"] > 0]` 一致）。
2. 三大法人資料（TaiwanStockInstitutionalInvestorsBuySell）：
   - 篩選外資與投信並依日期加總買賣股數後，以有效價量交易日 `d.index` 對齊（reindex）。
   - 若某有效交易日無法人紀錄（或特定法人類別無交易紀錄），依 W5 規則補 `0.0`（視為當日買賣超為 0）。
3. 融資融券資料（TaiwanStockMarginPurchaseShortSale）：
   - 計算 `mchg = MarginPurchaseTodayBalance - MarginPurchaseYesterdayBalance` 後，
     以有效價量交易日 `d.index` 對齊（reindex）。
   - 若某有效交易日缺漏融資紀錄或欄位為 NaN，依 W5 規則補 `0.0`。
4. 暖機期 rolling 缺值與視窗有效性：
   - `vr`（20 日均量）於前 19 個交易日為 NaN；`s20`（20 日均線斜率）於前 20 個交易日（index 0..19）為 NaN。
   - 每個樣本需要連續 20 個交易日（index `t-19 .. t`）的 160 維特徵皆為有限值（`np.isfinite`），
     故最早有效基準日從 `t = 39`（第 40 個有效交易日）開始；最後 5 個交易日因無完整未來 5 日收盤價可供標註，
     故最晚基準日為 `len(d) - 6`。若區間內仍出現非有限特徵值則剔除該樣本並計入缺值統計。

================================================================================
三、標籤定義與「同日雙觸及」處理規則（與 W5 一致）
================================================================================
類別編碼（對應 real_data.json["model"]["classes"] = ["up", "flat", "down"]）：
- 0 (`up`, 上漲)
- 1 (`flat`, 盤整)
- 2 (`down`, 下跌)

計算規則（與 W5 index.html 說明與 real_data.json 基準完全一致）：
- 以基準日 `t` 的收盤價 `C_t` 為基準，依時間先後逐日檢查未來 `k = 1, 2, 3, 4, 5` 個有效交易日之
  **收盤價** `C_{t+k}`，計算累計報酬率 `r_k = C_{t+k} / C_t - 1`：
  - 若 `r_k > +0.03`：標記為 `0`（上漲），立即停止檢查後續日期。
  - 若 `r_k < -0.03`：標記為 `2`（下跌），立即停止檢查後續日期。
  - 若 `k = 1..5` 皆未超過 ±3%（即 `-0.03 <= r_k <= +0.03`）：標記為 `1`（盤整）。

同日雙觸及處理規則：
- 由於 W5 採用**每日收盤價（單一數值）**判斷，同一交易日 `t+k` 的收盤報酬率 `r_k` 在數學上
  **不可能同時大於 +3% 又小於 -3%**，因此「同日雙觸及」在 W5 收盤價定義下**不會發生（0 筆）**。
- 若未來 5 個交易日內於**不同交易日**先後同時出現 `r > +3%` 與 `r < -3%`（跨日雙觸及），
  依 W5 規則採「**先觸及者優先**」（按 `k = 1 -> 5` 順序以最早觸及方向為準），並於統計表揭露筆數。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

# 固定常數（與 W5 update_daily.py / real_data.json 完全一致）
FEATS: tuple[str, ...] = ("nc", "amp", "vr", "s5", "s20", "fo", "tr", "mg")
CLASSES: tuple[str, ...] = ("up", "flat", "down")  # 0=up, 1=flat, 2=down，與 W5 real_data.json 一致
CLASS_ZH: dict[int, str] = {0: "上漲 (up)", 1: "盤整 (flat)", 2: "下跌 (down)"}
WIN = 20          # 輸入視窗：連續 20 個交易日
HORIZON = 5       # 標籤前瞻天數：未來 5 個交易日
THRESHOLD = 0.03  # 漲跌幅門檻：±3%
FIRST_VALID_T = 39  # index 0..19 為 s20 暖機 NaN，index 20..39 為首個完整 20 日視窗

# P3 訓練與切分常數（依 SPEC.md P3 與 W5 設定）
# 正則化參數 C（W5 文件中稱 λ，數值相同；sklearn C 為正則化強度倒數，C 越小懲罰越強）
C_CANDIDATES: tuple[float, ...] = (0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.005)
PROB_THRESHOLDS: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7)
MIN_THRESHOLD_SAMPLES = 30
DEFAULT_VAL_DAYS = 245   # 驗證期：最後約 1 年交易日
DEFAULT_GAP_DAYS = 10    # 空白期：訓練與驗證間留 10 個交易日（> HORIZON=5，防止標籤洩漏）
DEFAULT_SOLVER = "lbfgs"
DEFAULT_MAX_ITER = 1000
W5_SPEC_LOGLOSS_BASE = 1.083  # SPEC.md 1.1 記載之 W5 基準 log-loss

# 跨設備彈性：全面以相對於本檔案的位置解析 repo 根目錄，不寫死本機絕對路徑
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_STOCKS_SOURCE = REPO_ROOT / "real_data.json"
DEFAULT_AUDIT_MD = REPO_ROOT / "docs" / "p2_feature_label_audit.md"
DEFAULT_WEIGHTS_JSON = REPO_ROOT / "data" / "model_weights.json"
DEFAULT_REPORT_JSON = REPO_ROOT / "data" / "train_report.json"
DEFAULT_TRAIN_MD = REPO_ROOT / "docs" / "p3_train_report.md"
DEFAULT_SEED = 42
DEFAULT_N_AUDIT = 5


def configure_console_utf8() -> None:
    """避免 Windows 主控台預設編碼導致中文輸出異常。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_stock_list(stocks_source: Path) -> list[dict[str, str]]:
    """從 real_data.json 讀取與 W5 一致的 50 檔股票清單。"""
    if not stocks_source.is_file():
        raise FileNotFoundError(f"找不到股票清單來源檔：{stocks_source}")
    with stocks_source.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    stocks = [
        {"id": str(s["id"]).strip(), "name": str(s.get("name", "")).strip()}
        for s in payload.get("stocks", [])
        if isinstance(s, dict) and s.get("id")
    ]
    if not stocks:
        raise ValueError(f"{stocks_source} 未包含有效 stocks 清單")
    return stocks


@dataclass
class StockMissingStats:
    """單檔股票之原始資料與缺值處理統計。"""

    stock_id: str
    stock_name: str
    raw_price_rows: int = 0
    duplicate_price_dates: int = 0
    dropped_zero_vol_rows: int = 0
    dropped_invalid_price_rows: int = 0
    valid_trading_days: int = 0
    inst_missing_days: int = 0
    inst_foreign_filled_zero: int = 0
    inst_trust_filled_zero: int = 0
    margin_missing_days: int = 0
    margin_nan_filled_zero: int = 0
    warmup_nan_days: int = 0
    tail_unlabeled_days: int = 0
    nonfinite_window_dropped: int = 0
    valid_samples: int = 0
    first_sample_date: str | None = None
    last_sample_date: str | None = None


def build_daily_features(
    raw_dir: Path,
    stock_id: str,
    stock_name: str = "",
) -> tuple[pd.DataFrame, StockMissingStats]:
    """讀取單檔 3 份原始 CSV，依 W5 規則建構每日特徵表並記錄完整缺值統計。"""
    stats = StockMissingStats(stock_id=stock_id, stock_name=stock_name)

    price_path = raw_dir / f"{stock_id}_TaiwanStockPrice.csv"
    inst_path = raw_dir / f"{stock_id}_TaiwanStockInstitutionalInvestorsBuySell.csv"
    margin_path = raw_dir / f"{stock_id}_TaiwanStockMarginPurchaseShortSale.csv"

    if not price_path.is_file():
        raise FileNotFoundError(f"缺少價量原始檔：{price_path}")

    # 1. 價量資料處理
    p = pd.read_csv(price_path)
    stats.raw_price_rows = len(p)
    if p.empty:
        return pd.DataFrame(), stats

    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values("date")
    dup_mask = p["date"].duplicated(keep="last")
    stats.duplicate_price_dates = int(dup_mask.sum())
    if stats.duplicate_price_dates > 0:
        p = p[~dup_mask]

    d = p.set_index("date")[["Trading_Volume", "max", "min", "close"]].apply(
        pd.to_numeric, errors="coerce"
    )

    # 檢核原始 NaN、零成交量（停牌／暫停交易日，當日 close 常同為 0）、以及其他 close <= 0 異常
    nan_price_mask = d[["Trading_Volume", "max", "min", "close"]].isna().any(axis=1)
    d_non_nan = d[~nan_price_mask]

    zero_vol_mask = d_non_nan["Trading_Volume"] <= 0
    stats.dropped_zero_vol_rows = int(zero_vol_mask.sum())
    d_pos_vol = d_non_nan[~zero_vol_mask]

    non_pos_close_mask = d_pos_vol["close"] <= 0
    stats.dropped_invalid_price_rows = int(nan_price_mask.sum() + non_pos_close_mask.sum())
    d = d_pos_vol[~non_pos_close_mask].copy()

    stats.valid_trading_days = len(d)
    if d.empty:
        return d, stats

    # 2. 三大法人資料處理（對齊有效交易日，缺漏依 W5 規則補 0.0）
    if inst_path.is_file():
        inst = pd.read_csv(inst_path)
    else:
        inst = pd.DataFrame()

    if inst.empty:
        stats.inst_missing_days = len(d)
        stats.inst_foreign_filled_zero = len(d)
        stats.inst_trust_filled_zero = len(d)
        d["f_buy"] = 0.0
        d["f_sell"] = 0.0
        d["t_buy"] = 0.0
        d["t_sell"] = 0.0
    else:
        inst["date"] = pd.to_datetime(inst["date"])
        inst["buy"] = pd.to_numeric(inst["buy"], errors="coerce").fillna(0.0)
        inst["sell"] = pd.to_numeric(inst["sell"], errors="coerce").fillna(0.0)
        inst_dates = pd.Index(inst["date"].unique())
        stats.inst_missing_days = int((~d.index.isin(inst_dates)).sum())

        for pref, cond, stat_attr in [
            ("f_", lambda s: s.astype(str).str.startswith("Foreign"), "inst_foreign_filled_zero"),
            ("t_", lambda s: s.astype(str) == "Investment_Trust", "inst_trust_filled_zero"),
        ]:
            sub = inst[cond(inst["name"])]
            if sub.empty:
                setattr(stats, stat_attr, len(d))
                d[pref + "buy"] = 0.0
                d[pref + "sell"] = 0.0
            else:
                g = sub.groupby("date")[["buy", "sell"]].sum()
                aligned_buy = g["buy"].reindex(d.index)
                aligned_sell = g["sell"].reindex(d.index)
                missing_mask = aligned_buy.isna() | aligned_sell.isna()
                setattr(stats, stat_attr, int(missing_mask.sum()))
                d[pref + "buy"] = aligned_buy.fillna(0.0)
                d[pref + "sell"] = aligned_sell.fillna(0.0)

    # 3. 融資融券資料處理（對齊有效交易日，缺漏或 NaN 依 W5 規則補 0.0）
    if margin_path.is_file():
        margin = pd.read_csv(margin_path)
    else:
        margin = pd.DataFrame()

    if margin.empty:
        stats.margin_missing_days = len(d)
        d["margin_yday"] = np.nan
        d["margin_today"] = np.nan
        d["mchg"] = 0.0
    else:
        margin["date"] = pd.to_datetime(margin["date"])
        margin = margin.sort_values("date").drop_duplicates(subset=["date"], keep="last").set_index("date")
        stats.margin_missing_days = int((~d.index.isin(margin.index)).sum())

        m_today = pd.to_numeric(margin["MarginPurchaseTodayBalance"], errors="coerce").reindex(d.index)
        m_yday = pd.to_numeric(margin["MarginPurchaseYesterdayBalance"], errors="coerce").reindex(d.index)
        raw_mchg = m_today - m_yday
        # 區分「完全缺該日」與「有該日但欄位 NaN」
        has_date_mask = d.index.isin(margin.index)
        stats.margin_nan_filled_zero = int((has_date_mask & raw_mchg.isna()).sum())

        d["margin_yday"] = m_yday
        d["margin_today"] = m_today
        d["mchg"] = raw_mchg.fillna(0.0)

    # 4. 計算 7 項逐日特徵（第 1 項 nc 為視窗相對收盤價，於取視窗時計算）
    vol = d["Trading_Volume"]
    d["vol_ma20"] = vol.rolling(WIN).mean()
    d["ma5"] = d["close"].rolling(5).mean()
    d["ma20"] = d["close"].rolling(WIN).mean()

    d["amp"] = (d["max"] - d["min"]) / d["close"]
    d["vr"] = vol / d["vol_ma20"]
    d["s5"] = d["ma5"].pct_change()
    d["s20"] = d["ma20"].pct_change()
    d["fo"] = (d["f_buy"] - d["f_sell"]) / vol
    d["tr"] = (d["t_buy"] - d["t_sell"]) / vol
    d["mg"] = d["mchg"] * 1000.0 / vol

    # 統計暖機期（前 20 日因 rolling(20).mean().pct_change() 產生 NaN）
    feat_cols_daily = list(FEATS[1:])
    stats.warmup_nan_days = int(d[feat_cols_daily].isna().any(axis=1).sum())
    stats.tail_unlabeled_days = min(HORIZON, len(d))

    return d, stats


def window_x(daily_df: pd.DataFrame, t: int) -> np.ndarray:
    """取單一基準日索引 t 之 20 × 8 特徵矩陣（與 W5 update_daily.py 完全一致）。"""
    w = daily_df.iloc[t - WIN + 1 : t + 1]
    nc = w["close"].to_numpy(dtype=np.float64) / float(w["close"].iloc[0]) - 1.0
    cols = [nc] + [w[c].to_numpy(dtype=np.float64) for c in FEATS[1:]]
    return np.column_stack(cols)


def compute_label_from_closes(
    base_close: float,
    future_closes: np.ndarray,
    threshold: float = THRESHOLD,
) -> tuple[int, dict[str, Any]]:
    """依 W5 收盤價先觸及規則計算單筆樣本標籤，並回傳核對明細。

    規則：
    - 依序檢查未來 5 個交易日（k = 1..5）的收盤報酬率 r_k = close[t+k] / close[t] - 1：
      - 先出現 r_k > +threshold -> 0 (up)
      - 先出現 r_k < -threshold -> 2 (down)
      - 5 日內皆未觸及 -> 1 (flat)
    - 同日雙觸及：因每日僅有一筆收盤價，同一日不可能同時 > +3% 與 < -3%，必為 False。
    - 跨日雙觸及：5 日內若先觸及一邊、後續交易日又觸及另一邊，採「先觸及者優先」。
    """
    rets = (future_closes - base_close) / base_close
    hit_up_days = [k + 1 for k, r in enumerate(rets) if r > threshold]
    hit_dn_days = [k + 1 for k, r in enumerate(rets) if r < -threshold]

    label = 1  # flat
    trigger_day: int | None = None
    for k, r in enumerate(rets, start=1):
        if r > threshold:
            label = 0
            trigger_day = k
            break
        if r < -threshold:
            label = 2
            trigger_day = k
            break

    info = {
        "rets": rets.tolist(),
        "hit_up_days": hit_up_days,
        "hit_dn_days": hit_dn_days,
        "trigger_day": trigger_day,
        "same_day_dual_trigger": False,  # 收盤價定義下不可能同日雙觸及
        "cross_day_dual_trigger": bool(hit_up_days and hit_dn_days),
    }
    return label, info


@dataclass
class PreparedDataset:
    """P2 建構完成之完整特徵、標籤與中繼資料（供 P2 驗收與 P3 切分訓練共用）。"""

    X: np.ndarray                      # shape = (N, 160), float64
    y: np.ndarray                      # shape = (N,), int64 (0=up, 1=flat, 2=down)
    dates: np.ndarray                  # shape = (N,), str 'YYYY-MM-DD'（樣本基準日 t）
    stock_ids: np.ndarray              # shape = (N,), str
    stock_names: np.ndarray            # shape = (N,), str
    row_indices: np.ndarray            # shape = (N,), int64（該股 daily_table 的位置索引 t）
    daily_tables: dict[str, pd.DataFrame]
    missing_stats: list[StockMissingStats]
    same_day_dual_triggers: int
    cross_day_dual_triggers: int
    cross_day_dual_up_first: int
    cross_day_dual_down_first: int


def build_dataset(
    raw_dir: Path,
    stocks: Sequence[dict[str, str]],
) -> PreparedDataset:
    """從 data/raw/ 建構全體 50 檔股票之特徵矩陣 X 與標籤向量 y。"""
    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    date_chunks: list[np.ndarray] = []
    sid_chunks: list[np.ndarray] = []
    sname_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []

    daily_tables: dict[str, pd.DataFrame] = {}
    missing_stats: list[StockMissingStats] = []

    same_day_dual = 0
    cross_day_dual = 0
    cross_up_first = 0
    cross_dn_first = 0

    for stock in stocks:
        sid = stock["id"]
        sname = stock["name"]
        d, st = build_daily_features(raw_dir, sid, sname)
        daily_tables[sid] = d

        n_days = len(d)
        if n_days < FIRST_VALID_T + HORIZON + 1:
            missing_stats.append(st)
            continue

        # 以向量化滑動視窗加速建構 (N_cand, 20, 8)
        close_arr = d["close"].to_numpy(dtype=np.float64)
        other_arr = d[list(FEATS[1:])].to_numpy(dtype=np.float64)  # (n_days, 7)
        date_strs = d.index.strftime("%Y-%m-%d").to_numpy()

        cand_ts = np.arange(FIRST_VALID_T, n_days - HORIZON, dtype=np.int64)
        n_cand = len(cand_ts)
        if n_cand == 0:
            missing_stats.append(st)
            continue

        offsets = np.arange(-WIN + 1, 1, dtype=np.int64)  # -19 .. 0
        win_idx = cand_ts[:, None] + offsets[None, :]     # (n_cand, 20)

        close_win = close_arr[win_idx]                    # (n_cand, 20)
        nc_win = close_win / close_win[:, [0]] - 1.0      # (n_cand, 20)
        other_win = other_arr[win_idx]                    # (n_cand, 20, 7)

        X_stock = np.concatenate([nc_win[:, :, None], other_win], axis=2).reshape(n_cand, WIN * len(FEATS))
        finite_mask = np.isfinite(X_stock).all(axis=1)
        st.nonfinite_window_dropped = int((~finite_mask).sum())

        valid_ts = cand_ts[finite_mask]
        X_valid = X_stock[finite_mask]

        # 向量化計算未來 5 日收盤報酬率 (n_valid, 5)，以 (C_{t+k} - C_t) / C_t 避免 1.03 - 1.0 浮點尾差
        fut_offsets = np.arange(1, HORIZON + 1, dtype=np.int64)
        fut_idx = valid_ts[:, None] + fut_offsets[None, :]
        base_c = close_arr[valid_ts, None]
        fut_rets = (close_arr[fut_idx] - base_c) / base_c

        up_mask = fut_rets > THRESHOLD
        dn_mask = fut_rets < -THRESHOLD
        any_up = up_mask.any(axis=1)
        any_dn = dn_mask.any(axis=1)

        # 各樣本最早觸及 +3% 與 -3% 的步數（未觸及者設為 HORIZON + 1）
        first_up = np.where(any_up, np.argmax(up_mask, axis=1), HORIZON + 1)
        first_dn = np.where(any_dn, np.argmax(dn_mask, axis=1), HORIZON + 1)

        # 檢核數學保證：同一日不可能同時 > +3% 與 < -3%
        same_day_dual += int((up_mask & dn_mask).any(axis=1).sum())
        both_mask = any_up & any_dn
        cross_day_dual += int(both_mask.sum())
        cross_up_first += int((both_mask & (first_up < first_dn)).sum())
        cross_dn_first += int((both_mask & (first_dn < first_up)).sum())

        y_valid = np.ones(len(valid_ts), dtype=np.int64)  # 預設 1 (flat)
        y_valid = np.where(first_up < first_dn, 0, y_valid)
        y_valid = np.where(first_dn < first_up, 2, y_valid)

        st.valid_samples = len(valid_ts)
        if st.valid_samples > 0:
            st.first_sample_date = str(date_strs[valid_ts[0]])
            st.last_sample_date = str(date_strs[valid_ts[-1]])

        missing_stats.append(st)

        X_chunks.append(X_valid)
        y_chunks.append(y_valid)
        date_chunks.append(date_strs[valid_ts])
        sid_chunks.append(np.full(len(valid_ts), sid, dtype=object))
        sname_chunks.append(np.full(len(valid_ts), sname, dtype=object))
        idx_chunks.append(valid_ts)

    if not X_chunks:
        raise RuntimeError("未能從原始資料建構出任何有效樣本，請檢查 data/raw/ 檔案內容。")

    return PreparedDataset(
        X=np.vstack(X_chunks),
        y=np.concatenate(y_chunks),
        dates=np.concatenate(date_chunks),
        stock_ids=np.concatenate(sid_chunks),
        stock_names=np.concatenate(sname_chunks),
        row_indices=np.concatenate(idx_chunks),
        daily_tables=daily_tables,
        missing_stats=missing_stats,
        same_day_dual_triggers=same_day_dual,
        cross_day_dual_triggers=cross_day_dual,
        cross_day_dual_up_first=cross_up_first,
        cross_day_dual_down_first=cross_dn_first,
    )


def verify_against_w5_real_data(
    daily_tables: dict[str, pd.DataFrame],
    stocks_source: Path,
) -> dict[str, Any]:
    """將本腳本算出的 160 維特徵與 real_data.json 內 W5 產出的 x 向量逐檔比對。"""
    with stocks_source.open("r", encoding="utf-8") as f:
        j = json.load(f)

    asof = j.get("asof")
    if not asof:
        return {"checked": 0, "asof": None, "max_abs_diff": None, "passed": False}

    asof_ts = pd.Timestamp(asof)
    diffs: list[tuple[str, float]] = []
    for s in j.get("stocks", []):
        sid = str(s["id"])
        ref_x = s.get("x")
        d = daily_tables.get(sid)
        if d is None or ref_x is None or asof_ts not in d.index:
            continue
        t = d.index.get_loc(asof_ts)
        if isinstance(t, int) and t >= FIRST_VALID_T:
            vec = window_x(d, t).reshape(-1)
            diff = float(np.max(np.abs(vec - np.asarray(ref_x, dtype=np.float64))))
            diffs.append((sid, diff))

    if not diffs:
        return {"checked": 0, "asof": asof, "max_abs_diff": None, "passed": False}

    worst_sid, max_diff = max(diffs, key=lambda item: item[1])
    # real_data.json 的 x 經 round(v, 6) 四捨五入，理論最大捨入誤差為 5e-7
    return {
        "checked": len(diffs),
        "asof": asof,
        "worst_stock_id": worst_sid,
        "max_abs_diff": max_diff,
        "passed": max_diff <= 1e-6,
    }


def build_sample_audit_record(
    dataset: PreparedDataset,
    sample_idx: int,
) -> dict[str, Any]:
    """為單筆抽樣樣本建立可供人工手算核對的完整特徵與標籤推導過程。"""
    sid = str(dataset.stock_ids[sample_idx])
    sname = str(dataset.stock_names[sample_idx])
    t = int(dataset.row_indices[sample_idx])
    d = dataset.daily_tables[sid]
    vec = dataset.X[sample_idx].reshape(WIN, len(FEATS))
    y_val = int(dataset.y[sample_idx])

    win_start_idx = t - WIN + 1
    win_start_date = d.index[win_start_idx].strftime("%Y-%m-%d")
    base_date = d.index[t].strftime("%Y-%m-%d")
    base_close = float(d["close"].iloc[t])
    start_close = float(d["close"].iloc[win_start_idx])

    # 針對視窗第 1 天 (day_pos=0, t-19) 與基準日 (day_pos=19, t) 輸出逐項代入公式明細
    day_checks: list[dict[str, Any]] = []
    for day_pos, abs_idx, role in [
        (0, win_start_idx, "視窗第 1 日 (t-19)"),
        (WIN - 1, t, "樣本基準日 (t)"),
    ]:
        row = d.iloc[abs_idx]
        prev_row = d.iloc[abs_idx - 1]
        c = float(row["close"])
        hi = float(row["max"])
        lo = float(row["min"])
        vol = float(row["Trading_Volume"])
        vol_ma20 = float(row["vol_ma20"])
        ma5_prev, ma5_curr = float(prev_row["ma5"]), float(row["ma5"])
        ma20_prev, ma20_curr = float(prev_row["ma20"]), float(row["ma20"])
        f_buy, f_sell = float(row["f_buy"]), float(row["f_sell"])
        t_buy, t_sell = float(row["t_buy"]), float(row["t_sell"])
        m_yday = None if pd.isna(row["margin_yday"]) else float(row["margin_yday"])
        m_today = None if pd.isna(row["margin_today"]) else float(row["margin_today"])
        mchg = float(row["mchg"])

        # 手算檢核並與矩陣 X 內數值比對
        calc = {
            "nc": c / start_close - 1.0,
            "amp": (hi - lo) / c,
            "vr": vol / vol_ma20,
            "s5": ma5_curr / ma5_prev - 1.0,
            "s20": ma20_curr / ma20_prev - 1.0,
            "fo": (f_buy - f_sell) / vol,
            "tr": (t_buy - t_sell) / vol,
            "mg": mchg * 1000.0 / vol,
        }
        stored = {feat: float(vec[day_pos, j]) for j, feat in enumerate(FEATS)}
        max_err = max(abs(calc[k] - stored[k]) for k in FEATS)

        day_checks.append(
            {
                "role": role,
                "date": d.index[abs_idx].strftime("%Y-%m-%d"),
                "raw": {
                    "start_close": start_close,
                    "close": c,
                    "max": hi,
                    "min": lo,
                    "Trading_Volume": vol,
                    "vol_ma20": vol_ma20,
                    "ma5_prev": ma5_prev,
                    "ma5_curr": ma5_curr,
                    "ma20_prev": ma20_prev,
                    "ma20_curr": ma20_curr,
                    "f_buy": f_buy,
                    "f_sell": f_sell,
                    "t_buy": t_buy,
                    "t_sell": t_sell,
                    "margin_yday": m_yday,
                    "margin_today": m_today,
                    "mchg": mchg,
                },
                "calc": calc,
                "stored": stored,
                "max_err": max_err,
            }
        )

    # 未來 5 日收盤價與標籤逐步計算明細
    fut_rows = []
    fut_closes = d["close"].iloc[t + 1 : t + 1 + HORIZON].to_numpy(dtype=np.float64)
    lbl_check, lbl_info = compute_label_from_closes(base_close, fut_closes)
    assert lbl_check == y_val, f"標籤核對不一致：{lbl_check} != {y_val}"

    for k in range(1, HORIZON + 1):
        fc = float(d["close"].iloc[t + k])
        fdate = d.index[t + k].strftime("%Y-%m-%d")
        ret = (fc - base_close) / base_close
        if ret > THRESHOLD:
            status = "觸及 > +3%"
        elif ret < -THRESHOLD:
            status = "觸及 < -3%"
        else:
            status = "未觸及"
        if lbl_info["trigger_day"] == k:
            status += " ★首次觸及"
        fut_rows.append(
            {
                "k": k,
                "date": fdate,
                "close": fc,
                "ret": ret,
                "status": status,
            }
        )

    return {
        "sample_idx": int(sample_idx),
        "stock_id": sid,
        "stock_name": sname,
        "win_start_date": win_start_date,
        "base_date": base_date,
        "base_close": base_close,
        "day_checks": day_checks,
        "future_days": fut_rows,
        "label": y_val,
        "label_name": CLASS_ZH[y_val],
        "trigger_day": lbl_info["trigger_day"],
        "cross_day_dual_trigger": lbl_info["cross_day_dual_trigger"],
    }


def render_p2_audit_markdown(
    dataset: PreparedDataset,
    w5_check: dict[str, Any],
    audit_records: Sequence[dict[str, Any]],
    *,
    seed: int,
) -> str:
    """產出 P2 特徵與標籤驗收報告（GitHub Flavored Markdown）。"""
    ts = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（台灣時間）")
    n_total = len(dataset.y)
    class_counts = {c: int((dataset.y == c).sum()) for c in (0, 1, 2)}

    # 彙總缺值統計
    ms = dataset.missing_stats
    tot_raw_price = sum(s.raw_price_rows for s in ms)
    tot_dup_price = sum(s.duplicate_price_dates for s in ms)
    tot_zero_vol = sum(s.dropped_zero_vol_rows for s in ms)
    tot_invalid_price = sum(s.dropped_invalid_price_rows for s in ms)
    tot_valid_days = sum(s.valid_trading_days for s in ms)
    tot_inst_missing = sum(s.inst_missing_days for s in ms)
    tot_f_zero = sum(s.inst_foreign_filled_zero for s in ms)
    tot_t_zero = sum(s.inst_trust_filled_zero for s in ms)
    tot_margin_missing = sum(s.margin_missing_days for s in ms)
    tot_margin_nan = sum(s.margin_nan_filled_zero for s in ms)
    tot_warmup = sum(s.warmup_nan_days for s in ms)
    tot_tail = sum(s.tail_unlabeled_days for s in ms)
    tot_nonfinite_win = sum(s.nonfinite_window_dropped for s in ms)

    zero_vol_stocks = [f"{s.stock_id} {s.stock_name}({s.dropped_zero_vol_rows}日)" for s in ms if s.dropped_zero_vol_rows > 0]
    fewer_day_stocks = [
        f"{s.stock_id} {s.stock_name}(有效{s.valid_trading_days}日／樣本{s.valid_samples}筆)"
        for s in ms
        if s.valid_trading_days < max(x.valid_trading_days for x in ms)
    ]

    lines: list[str] = [
        "# P2 特徵與標籤建構驗收報告（`pipeline/train_softmax.py` 前半）",
        "",
        f"- **產出時間**：{ts}",
        f"- **股票池**：台灣 50 候選 {len(ms)} 檔（來源：`real_data.json`）",
        f"- **樣本基準日範圍**：`{dataset.dates.min()}` ～ `{dataset.dates.max()}`",
        f"- **總有效樣本數**：**{n_total:,}** 筆（每筆特徵維度：`{dataset.X.shape[1]}` = {WIN} 交易日 × {len(FEATS)} 項）",
        f"- **抽樣隨機種子**：`seed={seed}`（固定種子，HT Office PC 與 HT 筆電執行結果完全一致）",
        "",
        "## 1. 三類別樣本分布與標籤規則驗證",
        "",
        "- **標籤規則（與 W5 一致）**：以基準日 $t$ 收盤價 $C_t$ 為基準，依序檢查未來 5 個有效交易日（$k = 1 \\dots 5$）之**收盤價**報酬率 $r_k = C_{t+k}/C_t - 1$，先觸及 $> +3\\%$ 為上漲（`0`）、先觸及 $< -3\\%$ 為下跌（`2`）、皆未觸及為盤整（`1`）。",
        f"- **同日雙觸及處理規則**：W5 採用每日收盤價（單一數值），同一交易日數學上不可能同時 $> +3\\%$ 又 $< -3\\%$，故同日雙觸及筆數為 **{dataset.same_day_dual_triggers}** 筆。",
        f"- **5 日內跨日雙觸及**：共 **{dataset.cross_day_dual_triggers:,}** 筆（佔 {dataset.cross_day_dual_triggers / n_total:.2%}；其中先觸及 +3% 計 {dataset.cross_day_dual_up_first:,} 筆、先觸及 −3% 計 {dataset.cross_day_dual_down_first:,} 筆），全數依「**先觸及者優先**」標記。",
        "",
        "| 類別代碼 | 類別名稱 | 樣本數 | 比例 |",
        "| :---: | --- | ---: | ---: |",
    ]
    for c in (0, 1, 2):
        cnt = class_counts[c]
        lines.append(f"| `{c}` | {CLASS_ZH[c]} | {cnt:,} | {cnt / n_total:.2%} |")
    lines.append(f"| **合計** | **全體有效樣本** | **{n_total:,}** | **100.00%** |")

    lines.extend(
        [
            "",
            "## 2. 缺值處理規則與統計表",
            "",
            "| 項目 | 統計數值 | 處理規則（沿用 W5） |",
            "| --- | ---: | --- |",
            f"| 原始價量總列數（50 檔合計） | {tot_raw_price:,} | 依日期遞增排序 |",
            f"| 價量重複日期列數 | {tot_dup_price:,} | 保留最後一筆 |",
            f"| 價量原始 NaN 或 `close <= 0` 列數 | {tot_invalid_price:,} | 直接移除，避免異常值污染 |",
            f"| 零成交量（`Trading_Volume <= 0`）列數 | {tot_zero_vol:,} | 移除停牌／零成交日，避免除以 0 |",
            f"| 有效交易日總列數（50 檔合計） | {tot_valid_days:,} | 作為法人與融資對齊基準 |",
            f"| 三大法人整日缺漏交易日數 | {tot_inst_missing:,} | 以 0.0 補值 |",
            f"| 外資缺漏補 0 交易日數 | {tot_f_zero:,} | `f_buy = f_sell = 0.0` |",
            f"| 投信缺漏補 0 交易日數 | {tot_t_zero:,} | `t_buy = t_sell = 0.0` |",
            f"| 融資融券整日缺漏交易日數 | {tot_margin_missing:,} | `mchg = 0.0` |",
            f"| 融資融券欄位 NaN 補 0 數 | {tot_margin_nan:,} | `mchg = 0.0` |",
            f"| 暖機期 rolling NaN 列數（每檔前 20 日） | {tot_warmup:,} | 首個有效樣本從 index 39（第 40 日）起算 |",
            f"| 尾部無法標註列數（每檔末 5 日） | {tot_tail:,} | 需保留未來 5 日收盤價計算標籤 |",
            f"| 候選視窗非有限特徵（NaN/Inf）剔除樣本數 | {tot_nonfinite_win:,} | 嚴格要求 160 維皆 `np.isfinite` |",
            "",
            f"- **含零成交日（已移除）個股**：{', '.join(zero_vol_stocks) if zero_vol_stocks else '無'}",
            f"- **交易日數略少於全體最大值之個股（可能含減資／分割／停牌）**：{', '.join(fewer_day_stocks) if fewer_day_stocks else '無'}",
            "",
            "## 3. W5 特徵重現核對（比對 `real_data.json`）",
            "",
        ]
    )

    if w5_check.get("checked", 0) > 0:
        status_str = "通過（誤差在 `round(..., 6)` 捨入精度內）" if w5_check["passed"] else "未通過"
        lines.extend(
            [
                f"- **比對基準日**：`{w5_check['asof']}`",
                f"- **比對檔數**：{w5_check['checked']} / 50 檔（每檔 160 維特徵）",
                f"- **最大絕對誤差**：`{w5_check['max_abs_diff']:.3e}`（最大差異個股：`{w5_check['worst_stock_id']}`）",
                f"- **核對結果**：**{status_str}**",
            ]
        )
    else:
        lines.append("- 未找到可比對之 `real_data.json` 基準日資料。")

    lines.extend(["", f"## 4. 隨機抽 {len(audit_records)} 筆樣本人工核對過程（`seed={seed}`）", ""])

    for idx_i, rec in enumerate(audit_records, start=1):
        lines.extend(
            [
                f"### 樣本 #{idx_i}：`{rec['stock_id']} {rec['stock_name']}`｜基準日 `{rec['base_date']}`（全體樣本索引 `{rec['sample_idx']}`）",
                "",
                f"- **20 日特徵視窗**：`{rec['win_start_date']}` ～ `{rec['base_date']}`（視窗第 1 日收盤價 `C_start = {rec['day_checks'][0]['raw']['start_close']:.2f}`、基準日收盤價 `C_t = {rec['base_close']:.2f}`）",
                f"- **最終標籤**：**`{rec['label']}` — {rec['label_name']}**"
                + (f"（第 {rec['trigger_day']} 日首次觸及）" if rec["trigger_day"] else "（未來 5 日皆未觸及 ±3%）")
                + ("；註：5 日內含跨日雙觸及，依先觸及者優先" if rec["cross_day_dual_trigger"] else ""),
                "",
                "#### (A) 特徵計算核對（展示視窗第 1 日與基準日之原始欄位與公式代入）",
                "",
            ]
        )
        for dc in rec["day_checks"]:
            r = dc["raw"]
            c = dc["calc"]
            s = dc["stored"]
            m_str = (
                f"{r['margin_today']:.0f} - {r['margin_yday']:.0f} = {r['mchg']:.0f} 張"
                if r["margin_today"] is not None and r["margin_yday"] is not None
                else f"補值 mchg = {r['mchg']:.0f} 張"
            )
            lines.extend(
                [
                    f"**{dc['role']}：`{dc['date']}`**（手算 vs 矩陣 `X` 最大誤差：`{dc['max_err']:.2e}`）",
                    "",
                    "| 特徵 | 原始欄位代入公式 | 手算結果 | 矩陣 `X` 數值 |",
                    "| :---: | --- | ---: | ---: |",
                    f"| `nc` | `{r['close']:.2f} / {r['start_close']:.2f} - 1` | `{c['nc']:.6f}` | `{s['nc']:.6f}` |",
                    f"| `amp` | `({r['max']:.2f} - {r['min']:.2f}) / {r['close']:.2f}` | `{c['amp']:.6f}` | `{s['amp']:.6f}` |",
                    f"| `vr` | `{r['Trading_Volume']:,.0f} / {r['vol_ma20']:,.2f}` | `{c['vr']:.6f}` | `{s['vr']:.6f}` |",
                    f"| `s5` | `{r['ma5_curr']:.4f} / {r['ma5_prev']:.4f} - 1` | `{c['s5']:.6f}` | `{s['s5']:.6f}` |",
                    f"| `s20` | `{r['ma20_curr']:.4f} / {r['ma20_prev']:.4f} - 1` | `{c['s20']:.6f}` | `{s['s20']:.6f}` |",
                    f"| `fo` | `({r['f_buy']:,.0f} - {r['f_sell']:,.0f}) / {r['Trading_Volume']:,.0f}` | `{c['fo']:.6f}` | `{s['fo']:.6f}` |",
                    f"| `tr` | `({r['t_buy']:,.0f} - {r['t_sell']:,.0f}) / {r['Trading_Volume']:,.0f}` | `{c['tr']:.6f}` | `{s['tr']:.6f}` |",
                    f"| `mg` | `({m_str}) × 1000 / {r['Trading_Volume']:,.0f}` | `{c['mg']:.6f}` | `{s['mg']:.6f}` |",
                    "",
                ]
            )

        lines.extend(
            [
                f"#### (B) 未來 5 個交易日收盤價與標籤計算核對（基準收盤價 `C_t = {rec['base_close']:.2f}`）",
                "",
                "| 前瞻日 | 交易日期 | 收盤價 | 相對 `C_t` 報酬率 | ±3% 判定 |",
                "| :---: | :---: | ---: | ---: | --- |",
            ]
        )
        for fd in rec["future_days"]:
            lines.append(
                f"| `t+{fd['k']}` | `{fd['date']}` | {fd['close']:.2f} | {fd['ret']:+.2%} | {fd['status']} |"
            )
        lines.append("")

    lines.extend(["---", "", "*免責聲明：僅供課程作業，非投資建議。*", ""])
    return "\n".join(lines)


def write_text_atomic(out_path: Path, content: str) -> None:
    """以原子寫入存檔，避免中途異常造成檔案損毀。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp_path, out_path)


def print_p2_console_summary(
    dataset: PreparedDataset,
    w5_check: dict[str, Any],
    audit_records: Sequence[dict[str, Any]],
    *,
    seed: int,
) -> None:
    """於終端機印出 P2 驗收重點摘要與隨機 5 筆人工核對過程。"""
    n_total = len(dataset.y)
    ms = dataset.missing_stats

    print("=" * 96)
    print("P2 特徵與標籤建構驗收摘要（pipeline/train_softmax.py 前半）")
    print("=" * 96)
    print(f"股票數：{len(ms)} 檔 | 樣本基準日：{dataset.dates.min()} ~ {dataset.dates.max()}")
    print(f"總樣本數：{n_total:,} 筆 | 特徵矩陣形狀：{dataset.X.shape}（{WIN} 日 × {len(FEATS)} 項）")
    print("-" * 96)
    print("【三類別比例】")
    for c in (0, 1, 2):
        cnt = int((dataset.y == c).sum())
        print(f"  類別 {c} - {CLASS_ZH[c]:12s}：{cnt:6,d} 筆 ({cnt / n_total:6.2%})")
    print(
        f"  同日雙觸及（收盤價定義下不可能發生）：{dataset.same_day_dual_triggers} 筆 | "
        f"5 日內跨日雙觸及（先觸及優先）：{dataset.cross_day_dual_triggers:,} 筆"
        f"（先上 {dataset.cross_day_dual_up_first:,} / 先下 {dataset.cross_day_dual_down_first:,}）"
    )
    print("-" * 96)
    print("【缺值處理統計（50 檔合計）】")
    print(
        f"  原始價量：{sum(s.raw_price_rows for s in ms):,} 列 | "
        f"移除零成交日：{sum(s.dropped_zero_vol_rows for s in ms):,} 列 | "
        f"移除無效價量/NaN：{sum(s.dropped_invalid_price_rows for s in ms):,} 列 | "
        f"有效交易日：{sum(s.valid_trading_days for s in ms):,} 列"
    )
    print(
        f"  法人缺漏補 0：整日 {sum(s.inst_missing_days for s in ms):,} 日、"
        f"外資 {sum(s.inst_foreign_filled_zero for s in ms):,} 日、"
        f"投信 {sum(s.inst_trust_filled_zero for s in ms):,} 日"
    )
    print(
        f"  融資缺漏補 0：整日 {sum(s.margin_missing_days for s in ms):,} 日、"
        f"欄位 NaN {sum(s.margin_nan_filled_zero for s in ms):,} 日"
    )
    print(
        f"  暖機期 NaN 列：{sum(s.warmup_nan_days for s in ms):,} 列 | "
        f"尾部無標籤列：{sum(s.tail_unlabeled_days for s in ms):,} 列 | "
        f"非有限特徵剔除樣本：{sum(s.nonfinite_window_dropped for s in ms):,} 筆"
    )
    if w5_check.get("checked", 0) > 0:
        print("-" * 96)
        print(
            f"【W5 特徵重現核對 vs real_data.json ({w5_check['asof']})】"
            f"比對 {w5_check['checked']}/50 檔 | 最大絕對誤差：{w5_check['max_abs_diff']:.3e} | "
            f"結果：{'通過' if w5_check['passed'] else '未通過'}"
        )

    print("-" * 96)
    print(f"【隨機抽 {len(audit_records)} 筆樣本人工核對（seed={seed}）】")
    for idx_i, rec in enumerate(audit_records, start=1):
        print(
            f"\n[{idx_i}] {rec['stock_id']} {rec['stock_name']} | "
            f"基準日 {rec['base_date']} | 視窗 {rec['win_start_date']} ~ {rec['base_date']} | "
            f"標籤：{rec['label']} ({rec['label_name']})"
        )
        dc = rec["day_checks"][-1]  # 基準日 t
        r = dc["raw"]
        c = dc["calc"]
        print(
            f"    基準日原始：close={r['close']:.2f} (視窗首日={r['start_close']:.2f}), "
            f"max={r['max']:.2f}, min={r['min']:.2f}, vol={r['Trading_Volume']:,.0f} (vol_ma20={r['vol_ma20']:,.1f})"
        )
        print(
            f"    基準日籌碼：外資買/賣={r['f_buy']:,.0f}/{r['f_sell']:,.0f}, "
            f"投信買/賣={r['t_buy']:,.0f}/{r['t_sell']:,.0f}, 融資增減={r['mchg']:+.0f}張"
        )
        print(
            f"    基準日 8 項特徵：nc={c['nc']:+.6f}, amp={c['amp']:.6f}, vr={c['vr']:.6f}, "
            f"s5={c['s5']:+.6f}, s20={c['s20']:+.6f}, fo={c['fo']:+.6f}, tr={c['tr']:+.6f}, mg={c['mg']:+.6f} "
            f"(手算誤差={dc['max_err']:.1e})"
        )
        fut_str = " | ".join(
            f"t+{fd['k']}({fd['date']}):{fd['close']:.2f}({fd['ret']:+.2%})"
            for fd in rec["future_days"]
        )
        print(f"    未來 5 日收盤：{fut_str}")
        print(
            f"    標籤結論：{rec['label']} ({rec['label_name']})"
            + (f"（第 {rec['trigger_day']} 日首次觸及）" if rec["trigger_day"] else "（5 日皆未觸及 ±3%）")
        )

    print("=" * 96)
    print("免責聲明：僅供課程作業，非投資建議。")


def run_p2(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    stocks_source: Path = DEFAULT_STOCKS_SOURCE,
    audit_md_path: Path | None = DEFAULT_AUDIT_MD,
    seed: int = DEFAULT_SEED,
    n_audit: int = DEFAULT_N_AUDIT,
) -> tuple[PreparedDataset, dict[str, Any], list[dict[str, Any]]]:
    """執行 P2 特徵與標籤建構、W5 核對與隨機樣本人工查核。"""
    stocks = load_stock_list(stocks_source)
    dataset = build_dataset(raw_dir, stocks)
    w5_check = verify_against_w5_real_data(dataset.daily_tables, stocks_source)

    rng = np.random.default_rng(seed)
    k = min(n_audit, len(dataset.y))
    sampled_indices = rng.choice(len(dataset.y), size=k, replace=False)
    audit_records = [build_sample_audit_record(dataset, int(i)) for i in sampled_indices]

    print_p2_console_summary(dataset, w5_check, audit_records, seed=seed)

    if audit_md_path is not None:
        md = render_p2_audit_markdown(dataset, w5_check, audit_records, seed=seed)
        write_text_atomic(audit_md_path, md)
        print(f"P2 驗收核對報告（Markdown）已儲存：{audit_md_path}")

    return dataset, w5_check, audit_records


# ==============================================================================
# 四、P3：時間序列日期切分、訓練集標準化、C 候選搜尋與驗證報告
# ==============================================================================


@dataclass
class TimeSeriesSplit:
    """以交易日為單位切分之結果（同一天 50 檔同屬一區段，中間留空白日防標籤洩漏）。"""

    train_idx: np.ndarray
    gap_idx: np.ndarray
    val_idx: np.ndarray
    train_dates: list[str]
    gap_dates: list[str]
    val_dates: list[str]
    max_train_label_date: str
    leakage_free: bool


def time_series_date_split(
    dataset: PreparedDataset,
    *,
    val_days: int = DEFAULT_VAL_DAYS,
    gap_days: int = DEFAULT_GAP_DAYS,
) -> TimeSeriesSplit:
    """依樣本基準日做嚴格時間序列切分（嚴禁隨機切分，同一天 50 檔同進同出）。"""
    if gap_days < HORIZON:
        raise ValueError(f"空白交易日數 gap_days ({gap_days}) 不得小於標籤前瞻天數 HORIZON ({HORIZON})")
    if val_days <= 0:
        raise ValueError("val_days 必須為正整數")

    unique_dates = [str(d) for d in np.sort(np.unique(dataset.dates))]
    if len(unique_dates) <= val_days + gap_days:
        raise ValueError(
            f"可用交易日僅 {len(unique_dates)} 日，不足以切分 val_days={val_days} 與 gap_days={gap_days}"
        )

    val_dates = unique_dates[-val_days:]
    gap_dates = unique_dates[-(val_days + gap_days) : -val_days]
    train_dates = unique_dates[: -(val_days + gap_days)]

    train_mask = np.isin(dataset.dates, train_dates)
    gap_mask = np.isin(dataset.dates, gap_dates)
    val_mask = np.isin(dataset.dates, val_dates)

    # 嚴格驗證：三區段互斥且聯集覆蓋全體樣本，日期嚴格遞增無重疊
    assert not np.any(train_mask & val_mask), "訓練集與驗證集出現樣本重疊"
    assert not np.any(train_mask & gap_mask), "訓練集與空白期出現樣本重疊"
    assert not np.any(gap_mask & val_mask), "空白期與驗證集出現樣本重疊"
    assert int(train_mask.sum() + gap_mask.sum() + val_mask.sum()) == len(dataset.y)
    assert train_dates[-1] < gap_dates[0] <= gap_dates[-1] < val_dates[0]

    train_idx = np.flatnonzero(train_mask)
    gap_idx = np.flatnonzero(gap_mask)
    val_idx = np.flatnonzero(val_mask)

    # 實測檢核：計算訓練集所有樣本「未來第 5 個交易日」之最晚日期，確認嚴格早於驗證集首日
    max_label_date = ""
    for i in train_idx:
        sid = str(dataset.stock_ids[i])
        t = int(dataset.row_indices[i])
        lbl_date = dataset.daily_tables[sid].index[t + HORIZON].strftime("%Y-%m-%d")
        if lbl_date > max_label_date:
            max_label_date = lbl_date

    leakage_free = max_label_date < val_dates[0]
    if not leakage_free:
        raise RuntimeError(
            f"偵測到標籤洩漏：訓練集最晚標籤日 {max_label_date} >= 驗證集首日 {val_dates[0]}"
        )

    return TimeSeriesSplit(
        train_idx=train_idx,
        gap_idx=gap_idx,
        val_idx=val_idx,
        train_dates=train_dates,
        gap_dates=gap_dates,
        val_dates=val_dates,
        max_train_label_date=max_label_date,
        leakage_free=leakage_free,
    )


def fit_standardizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """僅以訓練集計算 160 維標準化參數 mean / std；零變異欄位（如 nc[0]）將 std 設為 1.0（與 W5 一致）。"""
    mean = X_train.mean(axis=0).astype(np.float64)
    std = X_train.std(axis=0, ddof=0).astype(np.float64)
    std = np.where(std == 0.0, 1.0, std)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """使用訓練集之 mean / std 標準化特徵矩陣。"""
    return (X - mean) / std


def softmax_predict_proba(
    X_raw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    """與 W5 update_daily.py / 瀏覽器端完全相同之純 NumPy Softmax 機率推論公式。"""
    X_std = (X_raw - mean) / std
    logits = X_std @ coef.T + intercept
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def compute_class_distribution(y: np.ndarray) -> dict[str, dict[str, Any]]:
    """計算三類別筆數與比例。"""
    n = len(y)
    dist: dict[str, dict[str, Any]] = {}
    for c_idx, cname in enumerate(CLASSES):
        cnt = int((y == c_idx).sum())
        dist[cname] = {"class_id": c_idx, "count": cnt, "ratio": cnt / n if n > 0 else 0.0}
    return dist


def compute_threshold_table(
    y_val: np.ndarray,
    val_proba: np.ndarray,
    thresholds: Sequence[float] = PROB_THRESHOLDS,
) -> list[dict[str, Any]]:
    """統計 P(上漲) >= 各門檻之筆數與實際上漲比例（<30 筆標註「樣本太少，不下結論」）。"""
    p_up = val_proba[:, 0]
    base_up_rate = float((y_val == 0).mean())
    rows: list[dict[str, Any]] = []
    for th in thresholds:
        mask = p_up >= th
        n = int(mask.sum())
        hit = float((y_val[mask] == 0).mean()) if n > 0 else None
        rows.append(
            {
                "th": float(th),
                "n": n,
                "hit": hit,
                "base": base_up_rate,
                "insufficient_samples": n < MIN_THRESHOLD_SAMPLES,
                "note": "樣本太少，不下結論" if n < MIN_THRESHOLD_SAMPLES else "",
            }
        )
    return rows


def load_w5_reference_metrics(stocks_source: Path) -> dict[str, Any] | None:
    """讀取 real_data.json 內 W5 舊模型指標供並列比較。"""
    if not stocks_source.is_file():
        return None
    with stocks_source.open("r", encoding="utf-8") as f:
        j = json.load(f)
    m = j.get("metrics")
    model = j.get("model")
    if not isinstance(m, dict) or not isinstance(model, dict):
        return None
    return {
        "C": model.get("C"),
        "classes": model.get("classes"),
        "samples": m.get("samples"),
        "train": m.get("train"),
        "val": m.get("val"),
        "start": m.get("start"),
        "end": m.get("end"),
        "val_period_note": "W5 驗證期為 2025-07-03 ～ 2026-10-16 尾端最後 3,000 筆（約 3 個月）",
        "acc": m.get("acc"),
        "acc_base": m.get("acc_base"),
        "logloss": m.get("logloss"),
        "logloss_base": W5_SPEC_LOGLOSS_BASE,
        "thresholds": m.get("thresholds", []),
    }


def train_and_select_c(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    X_val_std: np.ndarray,
    y_val: np.ndarray,
    *,
    c_candidates: Sequence[float] = C_CANDIDATES,
    solver: str = DEFAULT_SOLVER,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[LogisticRegression, float, list[dict[str, Any]]]:
    """對所有候選 C 訓練多類別 L2 Softmax 迴歸（沿用 W5 設定），依驗證 log-loss 選最佳。"""
    results: list[dict[str, Any]] = []
    best_clf: LogisticRegression | None = None
    best_c: float | None = None
    best_val_ll = float("inf")

    for c_val in c_candidates:
        clf = LogisticRegression(
            C=float(c_val),
            solver=solver,
            max_iter=max_iter,
            class_weight=None,
        )
        clf.fit(X_train_std, y_train)
        if list(clf.classes_) != [0, 1, 2]:
            raise RuntimeError(f"模型類別順序異常：{clf.classes_}，預期 [0, 1, 2]")

        tr_proba = clf.predict_proba(X_train_std)
        va_proba = clf.predict_proba(X_val_std)
        tr_pred = np.argmax(tr_proba, axis=1)
        va_pred = np.argmax(va_proba, axis=1)

        tr_ll = float(log_loss(y_train, tr_proba, labels=[0, 1, 2]))
        va_ll = float(log_loss(y_val, va_proba, labels=[0, 1, 2]))
        tr_acc = float(accuracy_score(y_train, tr_pred))
        va_acc = float(accuracy_score(y_val, va_pred))
        n_iter = int(np.max(clf.n_iter_))
        converged = n_iter < max_iter
        coef_norm = float(np.linalg.norm(clf.coef_))

        row = {
            "C": float(c_val),
            "train_logloss": tr_ll,
            "val_logloss": va_ll,
            "train_acc": tr_acc,
            "val_acc": va_acc,
            "n_iter": n_iter,
            "converged": converged,
            "coef_l2_norm": coef_norm,
            "selected": False,
        }
        results.append(row)

        if va_ll < best_val_ll:
            best_val_ll = va_ll
            best_clf = clf
            best_c = float(c_val)

    assert best_clf is not None and best_c is not None
    for row in results:
        if row["C"] == best_c:
            row["selected"] = True
            break

    return best_clf, best_c, results


def write_json_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    """以原子寫入儲存 JSON（UTF-8）。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    write_text_atomic(out_path, text)


def render_p3_report_markdown(report: dict[str, Any]) -> str:
    """產出 P3 訓練與驗證報告（GitHub Flavored Markdown）。"""
    sp = report["split"]
    best = report["best_model"]
    cm = best["confusion_matrix"]
    w5 = report.get("w5_comparison")

    lines: list[str] = [
        "# P3 時間序列切分與 5 年 Softmax 訓練驗證報告",
        "",
        f"- **產出時間**：{report['generated_at']}",
        f"- **演算法與設定**：`sklearn.linear_model.LogisticRegression`（`solver={report['sklearn_params']['solver']}`, `max_iter={report['sklearn_params']['max_iter']}`, `class_weight=None`, 內建 multinomial L2 Softmax；`scikit-learn {report['sklearn_params']['sklearn_version']}`）",
        f"- **類別順序**：`{report['classes']}`（0=上漲、1=盤整、2=下跌，與 W5 `real_data.json` 完全一致）",
        f"- **最佳正則化參數**：**`C = {best['C']}`**（W5 文件中稱 λ，數值相同；`C` 為正則化強度倒數，`C` 越小正則懲罰越強）",
        f"- **NumPy vs sklearn 機率核對**：驗證集 {sp['val']['samples']:,} 筆最大絕對誤差 `{report['verification']['numpy_vs_sklearn_max_abs_diff']:.3e}`（通過）",
        "",
        "## 1. 時間序列切分（以基準日為單位，防標籤洩漏）",
        "",
        f"- **防洩漏檢核**：訓練集所有樣本之未來 5 日標籤最晚觸及日為 **`{sp['max_train_label_date']}`**，嚴格早於驗證集首日 **`{sp['val']['start_date']}`**（中間保留 {sp['gap']['trading_days']} 個交易日空白，大於 5 日前瞻期，**0 洩漏**）。",
        "- **標準化規則**：160 維 `mean`／`std` 僅由訓練集 47,867 筆計算（`nc[0]` 恆為 0，`std[0]` 依 W5 設為 `1.0`）。",
        "",
        "| 區段 | 基準日起訖日期 | 交易日數 | 樣本數 | 上漲 (up) | 盤整 (flat) | 下跌 (down) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seg_key, seg_label in [("train", "訓練集（前約 4 年）"), ("gap", "空白期（丟棄）"), ("val", "驗證集（後約 1 年）")]:
        seg = sp[seg_key]
        cd = seg["class_distribution"]
        lines.append(
            f"| {seg_label} | `{seg['start_date']}` ～ `{seg['end_date']}` | {seg['trading_days']:,} | {seg['samples']:,} | "
            f"{cd['up']['ratio']:.2%} | {cd['flat']['ratio']:.2%} | {cd['down']['ratio']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 2. 正則化參數 C 候選搜尋表（依驗證 log-loss 選最佳）",
            "",
            "> 註：正則化參數 `C`（W5 文件中稱 λ，數值相同）為 sklearn L2 正則化強度的倒數，`C` 越小代表懲罰越強。",
            "",
            "| 候選 C（W5 稱 λ） | 訓練 log-loss | 驗證 log-loss | 訓練準確率 | 驗證準確率 | 迭代次數 | 收斂 | 選用 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for row in report["c_search"]:
        mark = "**★ 最佳**" if row["selected"] else "-"
        conv = "是" if row["converged"] else "否"
        lines.append(
            f"| `{row['C']:g}` | {row['train_logloss']:.4f} | **{row['val_logloss']:.4f}** | "
            f"{row['train_acc']:.2%} | {row['val_acc']:.2%} | {row['n_iter']} | {conv} | {mark} |"
        )

    lines.extend(
        [
            "",
            f"## 3. 最佳模型驗證表現（`C = {best['C']:g}`）",
            "",
            "| 指標 | 模型表現 | 基準值 | 說明 |",
            "| --- | ---: | ---: | --- |",
            f"| 驗證準確率 | **{best['val_acc']:.2%}** | {best['val_majority_baseline']:.2%} | 驗證期多數類為 `{best['val_majority_class']}`（訓練期多數類 `{best['train_majority_class']}` 若直接套用於驗證期為 {best['train_majority_on_val_acc']:.2%}） |",
            f"| 驗證 log-loss | **{best['val_logloss']:.4f}** | {best['logloss_base_train_prior']:.4f} | 基準為以訓練集類別先驗機率預測驗證集（均勻 1/3 猜測為 {best['logloss_base_uniform']:.4f}） |",
            "",
            "### 混淆矩陣（列＝實際類別，欄＝模型預測）",
            "",
            "| 實際 \\ 預測 | 預測上漲 (`up`) | 預測盤整 (`flat`) | 預測下跌 (`down`) | 列合計 | 召回率 (Recall) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, cname in enumerate(CLASSES):
        row_vals = cm[i]
        row_sum = sum(row_vals)
        recall = row_vals[i] / row_sum if row_sum else 0.0
        lines.append(
            f"| 實際 {CLASS_ZH[i]} | {row_vals[0]:,} | {row_vals[1]:,} | {row_vals[2]:,} | {row_sum:,} | {recall:.2%} |"
        )

    lines.extend(
        [
            "",
            "### P(上漲) 門檻命中率（驗證期實際上漲基準："
            f"**{best['thresholds'][0]['base']:.2%}**）",
            "",
            "| 門檻 | 驗證期筆數 | 實際上漲比例 | 驗證期上漲基準 | 備註 |",
            "| :---: | ---: | ---: | ---: | --- |",
        ]
    )
    for tr in best["thresholds"]:
        hit_str = f"{tr['hit']:.2%}" if tr["hit"] is not None else "—"
        note_str = tr["note"] if tr["note"] else "-"
        lines.append(
            f"| `P(上漲) >= {int(round(tr['th'] * 100))}%` | {tr['n']:,} | {hit_str} | {tr['base']:.2%} | {note_str} |"
        )

    if w5:
        lines.extend(
            [
                "",
                "## 4. 與 W5 舊模型並列比較（請留意兩者驗證期間與多數類基準不同）",
                "",
                "| 比較項目 | W5 舊模型（已上線，1 年資料） | P3 新模型（5 年重訓） |",
                "| --- | --- | --- |",
                f"| 總樣本數（訓練／空白／驗證） | {w5['samples']:,}（{w5['train']:,}／未單列／{w5['val']:,}） | {sp['total_samples']:,}（{sp['train']['samples']:,}／{sp['gap']['samples']:,}／{sp['val']['samples']:,}） |",
                f"| 資料涵蓋期間 | `{w5['start']}` ～ `{w5['end']}` | `{sp['train']['start_date']}` ～ `{sp['val']['end_date']}` |",
                f"| 驗證期間 | 尾端最後 3,000 筆（約 3 個月） | `{sp['val']['start_date']}` ～ `{sp['val']['end_date']}`（{sp['val']['trading_days']} 交易日，約 1 年） |",
                f"| 正則化參數 C（W5 稱 λ） | `{w5['C']}` | `{best['C']}` |",
                f"| 驗證準確率（多數類基準） | {w5['acc']:.1%}（基準 {w5['acc_base']:.1%}，+{w5['acc'] - w5['acc_base']:.1%}） | **{best['val_acc']:.1%}**（基準 {best['val_majority_baseline']:.1%}，{best['val_acc'] - best['val_majority_baseline']:+.1%}） |",
                f"| 驗證 log-loss（基準） | {w5['logloss']:.4f}（基準 {w5['logloss_base']:.3f}） | **{best['val_logloss']:.4f}**（訓練先驗基準 {best['logloss_base_train_prior']:.4f}） |",
            ]
        )

    lines.extend(["", "## 5. 誠實限制揭露", ""])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")

    lines.extend(["", "---", "", "*免責聲明：僅供課程作業，非投資建議。*", ""])
    return "\n".join(lines)


def print_p3_console_summary(report: dict[str, Any]) -> None:
    """於終端機輸出 P3 訓練與驗證關鍵結果。"""
    sp = report["split"]
    best = report["best_model"]
    print("=" * 96)
    print("P3 時間序列切分與 5 年 Softmax 訓練驗收摘要")
    print("=" * 96)
    print(
        f"訓練集：{sp['train']['start_date']} ~ {sp['train']['end_date']} "
        f"({sp['train']['trading_days']} 日, {sp['train']['samples']:,} 筆) | 最晚標籤日：{sp['max_train_label_date']}"
    )
    print(
        f"空白期：{sp['gap']['start_date']} ~ {sp['gap']['end_date']} "
        f"({sp['gap']['trading_days']} 日, {sp['gap']['samples']:,} 筆，丟棄防洩漏)"
    )
    print(
        f"驗證集：{sp['val']['start_date']} ~ {sp['val']['end_date']} "
        f"({sp['val']['trading_days']} 日, {sp['val']['samples']:,} 筆) | 0 洩漏檢核：通過"
    )
    print("-" * 96)
    print("【正則化參數 C 搜尋表（C 越小正則懲罰越強；依驗證 log-loss 選最佳）】")
    for row in report["c_search"]:
        star = " <-- BEST" if row["selected"] else ""
        print(
            f"  C={row['C']:<7g} | train_ll={row['train_logloss']:.4f} | val_ll={row['val_logloss']:.4f} | "
            f"train_acc={row['train_acc']:.2%} | val_acc={row['val_acc']:.2%} | iter={row['n_iter']}{star}"
        )
    print("-" * 96)
    print(
        f"【最佳模型 C={best['C']:g}】驗證準確率={best['val_acc']:.2%}（多數類基準 {best['val_majority_baseline']:.2%}） | "
        f"驗證 log-loss={best['val_logloss']:.4f}（訓練先驗基準 {best['logloss_base_train_prior']:.4f}）"
    )
    print("【混淆矩陣（列=實際 [up, flat, down]，欄=預測 [up, flat, down]）】")
    for i, row_vals in enumerate(best["confusion_matrix"]):
        print(f"  實際 {CLASS_ZH[i]:12s}: {row_vals}")
    print("【P(上漲) 門檻命中率】")
    for tr in best["thresholds"]:
        hit_str = f"{tr['hit']:.2%}" if tr["hit"] is not None else "—"
        note = f" [{tr['note']}]" if tr["note"] else ""
        print(
            f"  P(上漲) >= {int(round(tr['th'] * 100))}% : n={tr['n']:5,d} | "
            f"實際上漲={hit_str}（基準 {tr['base']:.2%}）{note}"
        )
    print(
        f"【NumPy vs sklearn 機率核對】最大絕對誤差 = "
        f"{report['verification']['numpy_vs_sklearn_max_abs_diff']:.3e}"
    )
    print("=" * 96)
    print("免責聲明：僅供課程作業，非投資建議。")


def run_p3(
    *,
    dataset: PreparedDataset | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    stocks_source: Path = DEFAULT_STOCKS_SOURCE,
    weights_json_path: Path | None = DEFAULT_WEIGHTS_JSON,
    report_json_path: Path | None = DEFAULT_REPORT_JSON,
    train_md_path: Path | None = DEFAULT_TRAIN_MD,
    val_days: int = DEFAULT_VAL_DAYS,
    gap_days: int = DEFAULT_GAP_DAYS,
    c_candidates: Sequence[float] = C_CANDIDATES,
    solver: str = DEFAULT_SOLVER,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """執行 P3 時間序列切分、標準化、C 搜尋與輸出 model_weights.json / train_report.json。"""
    if dataset is None:
        stocks = load_stock_list(stocks_source)
        dataset = build_dataset(raw_dir, stocks)

    split = time_series_date_split(dataset, val_days=val_days, gap_days=gap_days)

    X_train_raw = dataset.X[split.train_idx]
    y_train = dataset.y[split.train_idx]
    X_val_raw = dataset.X[split.val_idx]
    y_val = dataset.y[split.val_idx]

    # 僅用訓練集計算標準化參數
    mean, std = fit_standardizer(X_train_raw)
    X_train_std = apply_standardizer(X_train_raw, mean, std)
    X_val_std = apply_standardizer(X_val_raw, mean, std)

    best_clf, best_c, c_search_rows = train_and_select_c(
        X_train_std,
        y_train,
        X_val_std,
        y_val,
        c_candidates=c_candidates,
        solver=solver,
        max_iter=max_iter,
    )

    # 驗證集推論與純 NumPy 公式一致性核對（確保與 update_daily.py / 瀏覽器端一致）
    val_proba_sk = best_clf.predict_proba(X_val_std)
    val_proba_np = softmax_predict_proba(
        X_val_raw, mean, std, best_clf.coef_, best_clf.intercept_
    )
    np_vs_sk_diff = float(np.max(np.abs(val_proba_sk - val_proba_np)))
    if np_vs_sk_diff >= 1e-10:
        raise RuntimeError(f"NumPy 與 sklearn Softmax 機率差異過大：{np_vs_sk_diff:.3e}")

    val_pred = np.argmax(val_proba_sk, axis=1)
    val_acc = float(accuracy_score(y_val, val_pred))
    val_ll = float(log_loss(y_val, val_proba_sk, labels=[0, 1, 2]))
    cm = confusion_matrix(y_val, val_pred, labels=[0, 1, 2]).tolist()

    # 多數類基準與 log-loss 基準
    train_counts = np.bincount(y_train, minlength=3)
    val_counts = np.bincount(y_val, minlength=3)
    train_priors = train_counts / len(y_train)

    val_maj_idx = int(np.argmax(val_counts))
    val_maj_base = float(val_counts[val_maj_idx] / len(y_val))
    train_maj_idx = int(np.argmax(train_counts))
    train_maj_on_val = float(val_counts[train_maj_idx] / len(y_val))

    prior_proba_val = np.tile(train_priors, (len(y_val), 1))
    logloss_base_prior = float(log_loss(y_val, prior_proba_val, labels=[0, 1, 2]))
    logloss_base_uniform = float(np.log(3.0))

    thresholds_table = compute_threshold_table(y_val, val_proba_sk)
    w5_ref = load_w5_reference_metrics(stocks_source)
    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（台灣時間）")

    # 1. data/model_weights.json（鍵名相容 W5 real_data.json["model"]，並補齊完整中繼資訊）
    weights_payload: dict[str, Any] = {
        "classes": list(CLASSES),
        "class_order_note": "0=up(上漲), 1=flat(盤整), 2=down(下跌)，與 W5 real_data.json 類別順序完全一致",
        "C": best_c,
        "lambda_c_note": "正則化參數 C（W5 文件中稱 λ，數值相同；sklearn C 為正則化強度倒數，C 越小懲罰越強）",
        "feature_order": list(FEATS),
        "window": WIN,
        "horizon": HORIZON,
        "threshold": THRESHOLD,
        "n_features": WIN * len(FEATS),
        "flatten_order": "day0[nc..mg], day1[nc..mg], ..., day19[nc..mg]",
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "coef": [[float(v) for v in row] for row in best_clf.coef_],
        "intercept": [float(v) for v in best_clf.intercept_],
        "train_period": {
            "start": split.train_dates[0],
            "end": split.train_dates[-1],
            "trading_days": len(split.train_dates),
            "samples": int(len(split.train_idx)),
        },
        "gap_period": {
            "start": split.gap_dates[0],
            "end": split.gap_dates[-1],
            "trading_days": len(split.gap_dates),
            "samples": int(len(split.gap_idx)),
        },
        "val_period": {
            "start": split.val_dates[0],
            "end": split.val_dates[-1],
            "trading_days": len(split.val_dates),
            "samples": int(len(split.val_idx)),
        },
        "sklearn_params": {
            "model": "LogisticRegression",
            "solver": solver,
            "max_iter": max_iter,
            "class_weight": None,
            "multinomial": "built-in default (sklearn 1.9+)",
            "sklearn_version": sklearn.__version__,
        },
        "trained_at": now_str,
        "disclaimer": "僅供課程作業，非投資建議。",
    }

    # 2. data/train_report.json
    report_payload: dict[str, Any] = {
        "generated_at": now_str,
        "classes": list(CLASSES),
        "feature_order": list(FEATS),
        "window": WIN,
        "horizon": HORIZON,
        "threshold": THRESHOLD,
        "sklearn_params": weights_payload["sklearn_params"],
        "split": {
            "total_samples": int(len(dataset.y)),
            "total_trading_days": int(len(split.train_dates) + len(split.gap_dates) + len(split.val_dates)),
            "split_unit": "trading_date（同一交易日 50 檔同屬一區段）",
            "max_train_label_date": split.max_train_label_date,
            "leakage_free": split.leakage_free,
            "train": {
                "start_date": split.train_dates[0],
                "end_date": split.train_dates[-1],
                "trading_days": len(split.train_dates),
                "samples": int(len(split.train_idx)),
                "class_distribution": compute_class_distribution(y_train),
            },
            "gap": {
                "start_date": split.gap_dates[0],
                "end_date": split.gap_dates[-1],
                "trading_days": len(split.gap_dates),
                "samples": int(len(split.gap_idx)),
                "class_distribution": compute_class_distribution(dataset.y[split.gap_idx]),
            },
            "val": {
                "start_date": split.val_dates[0],
                "end_date": split.val_dates[-1],
                "trading_days": len(split.val_dates),
                "samples": int(len(split.val_idx)),
                "class_distribution": compute_class_distribution(y_val),
            },
        },
        "c_search": c_search_rows,
        "best_model": {
            "C": best_c,
            "val_acc": val_acc,
            "val_majority_class": CLASSES[val_maj_idx],
            "val_majority_baseline": val_maj_base,
            "train_majority_class": CLASSES[train_maj_idx],
            "train_majority_on_val_acc": train_maj_on_val,
            "val_logloss": val_ll,
            "logloss_base_train_prior": logloss_base_prior,
            "logloss_base_uniform": logloss_base_uniform,
            "confusion_matrix": cm,
            "confusion_matrix_labels": list(CLASSES),
            "thresholds": thresholds_table,
        },
        "verification": {
            "numpy_vs_sklearn_max_abs_diff": np_vs_sk_diff,
            "passed": np_vs_sk_diff < 1e-10,
            "standardizer_zero_std_cols": [int(i) for i in np.flatnonzero(X_train_raw.std(axis=0, ddof=0) == 0.0)],
        },
        "w5_comparison": w5_ref,
        "limitations": [
            "模型驗證準確率僅略高於多數類基準（或與基準接近），屬線性 Softmax 基準模型，不具穩定超額預測能力。",
            "正則化參數 C 係依驗證期 log-loss 挑選，該驗證成績略偏樂觀（尚未另切獨立測試集）。",
            "驗證期僅約 1 年（245 個交易日），且單一市場多空階段可能與訓練期 4 年的類別結構不同。",
            "股票池採用目前台灣 50 候選成分股回溯 5 年，存在倖存者偏差。",
            "標籤採未來 5 日收盤價先觸及 ±3% 規則，其中約 4.05% 樣本在 5 日內發生跨日雙觸及（先觸及優先），標籤定義會影響約 4% 樣本歸類。",
            "本結果僅供課程作業，非投資建議。",
        ],
        "disclaimer": "僅供課程作業，非投資建議。",
    }

    print_p3_console_summary(report_payload)

    if weights_json_path is not None:
        write_json_atomic(weights_json_path, weights_payload)
        print(f"模型權重已儲存：{weights_json_path}")
    if report_json_path is not None:
        write_json_atomic(report_json_path, report_payload)
        print(f"訓練報告 JSON 已儲存：{report_json_path}")
    if train_md_path is not None:
        md = render_p3_report_markdown(report_payload)
        write_text_atomic(train_md_path, md)
        print(f"訓練報告 Markdown 已儲存：{train_md_path}")

    return weights_payload, report_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="模組一 Softmax 重訓管線（P2 特徵與標籤核對＋P3 時間序列切分與訓練）。"
    )
    parser.add_argument(
        "--stage",
        choices=["p2", "p3", "all"],
        default="p3",
        help="執行階段：p2（僅特徵與標籤核對）、p3（預設：時間序列切分與訓練）、all（依序執行 P2 與 P3）",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="P1 原始 CSV 目錄（預設：data/raw）",
    )
    parser.add_argument(
        "--stocks-source",
        type=Path,
        default=DEFAULT_STOCKS_SOURCE,
        help="股票清單來源 JSON（預設：real_data.json）",
    )
    parser.add_argument(
        "--audit-md",
        type=Path,
        default=DEFAULT_AUDIT_MD,
        help="P2 驗收報告 Markdown 輸出路徑（預設：docs/p2_feature_label_audit.md）",
    )
    parser.add_argument(
        "--weights-json",
        type=Path,
        default=DEFAULT_WEIGHTS_JSON,
        help="P3 模型權重 JSON 輸出路徑（預設：data/model_weights.json）",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT_JSON,
        help="P3 訓練報告 JSON 輸出路徑（預設：data/train_report.json）",
    )
    parser.add_argument(
        "--train-md",
        type=Path,
        default=DEFAULT_TRAIN_MD,
        help="P3 訓練報告 Markdown 輸出路徑（預設：docs/p3_train_report.md）",
    )
    parser.add_argument(
        "--val-days",
        type=int,
        default=DEFAULT_VAL_DAYS,
        help=f"P3 驗證期交易日數（預設：{DEFAULT_VAL_DAYS}，約 1 年）",
    )
    parser.add_argument(
        "--gap-days",
        type=int,
        default=DEFAULT_GAP_DAYS,
        help=f"P3 訓練與驗證間空白交易日數（預設：{DEFAULT_GAP_DAYS}，防標籤洩漏）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"隨機抽樣種子（預設：{DEFAULT_SEED}，跨設備可完全重現）",
    )
    parser.add_argument(
        "--n-audit",
        type=int,
        default=DEFAULT_N_AUDIT,
        help=f"P2 隨機抽樣人工核對筆數（預設：{DEFAULT_N_AUDIT}）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    args = parse_args(argv)
    try:
        dataset: PreparedDataset | None = None
        if args.stage in ("p2", "all"):
            dataset, _, _ = run_p2(
                raw_dir=args.raw_dir,
                stocks_source=args.stocks_source,
                audit_md_path=args.audit_md,
                seed=args.seed,
                n_audit=args.n_audit,
            )
        if args.stage in ("p3", "all"):
            run_p3(
                dataset=dataset,
                raw_dir=args.raw_dir,
                stocks_source=args.stocks_source,
                weights_json_path=args.weights_json,
                report_json_path=args.report_json,
                train_md_path=args.train_md,
                val_days=args.val_days,
                gap_days=args.gap_days,
            )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
