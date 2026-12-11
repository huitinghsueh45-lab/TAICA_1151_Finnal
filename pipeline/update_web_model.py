"""P4｜將 P3 新訓練之 5 年 Softmax 模型權重與驗證指標寫入 real_data.json 並同步更新 index.html 內嵌快照。

說明：
- 沿用 update_daily.py 相同的欄位結構（asof / dates / rdays / model / metrics / stocks），
  讓每日更新流程 update_daily.py 可直接無縫使用新權重。
- 原始價量／法人／融資資料取自 P1 已抓齊的 data/raw/*.csv（離線重算最近 10 個交易日機率），
  不消耗額外 FinMind API 額度。
- 同步替換 index.html 內的 <script id="rd" type="application/json"> 備援快照，
  確保不論以 file:// 離線開啟或 GitHub Pages 線上開啟皆使用相同的 5 年重訓模型。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import train_softmax as ts  # noqa: E402

KEEP = 10  # 與 update_daily.py 一致：保留最近 10 個交易日
REAL_DATA_PATH = REPO_ROOT / "real_data.json"
INDEX_HTML_PATH = REPO_ROOT / "index.html"
WEIGHTS_PATH = REPO_ROOT / "data" / "model_weights.json"
REPORT_PATH = REPO_ROOT / "data" / "train_report.json"


def probs_from_model(
    x_mat: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    coef: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """與 update_daily.py 完全一致的單筆 Softmax 推論。"""
    lg = coef @ ((x_mat.reshape(-1) - mean) / std) + bias
    e = np.exp(lg - lg.max())
    return e / e.sum()


def build_updated_real_data(
    *,
    raw_dir: Path = ts.DEFAULT_RAW_DIR,
    real_data_path: Path = REAL_DATA_PATH,
    weights_path: Path = WEIGHTS_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """用 P3 權重與 data/raw/*.csv 重算 real_data.json 內容（結構完全相容 update_daily.py）。"""
    with real_data_path.open("r", encoding="utf-8") as f:
        old_rd = json.load(f)
    with weights_path.open("r", encoding="utf-8") as f:
        weights = json.load(f)
    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    mean = np.asarray(weights["mean"], dtype=np.float64)
    std = np.asarray(weights["std"], dtype=np.float64)
    coef = np.asarray(weights["coef"], dtype=np.float64)
    bias = np.asarray(weights["intercept"], dtype=np.float64)

    # 讀取 50 檔原始資料並建構每日特徵表（邏輯與 update_daily.py 完全一致）
    tabs: dict[str, pd.DataFrame] = {}
    for s in old_rd["stocks"]:
        sid = str(s["id"])
        d, _ = ts.build_daily_features(raw_dir, sid, str(s.get("name", "")))
        if len(d) >= 75 and np.isfinite(ts.window_x(d, len(d) - 1)).all():
            tabs[sid] = d

    if not tabs:
        raise RuntimeError("data/raw/ 未能讀出任何有效股票特徵表")

    ref = Counter(tuple(d.index[-70:].strftime("%Y-%m-%d")) for d in tabs.values()).most_common(1)[0][0]
    asof = ref[-1]

    stocks_out: list[dict[str, Any]] = []
    for s in old_rd["stocks"]:
        sid = str(s["id"])
        d = tabs.get(sid)
        if d is None or tuple(d.index[-70:].strftime("%Y-%m-%d")) != ref:
            raise RuntimeError(f"股票 {sid} 最近 70 日交易日期與主日曆不齊，請檢查 data/raw/")

        p_hist: list[list[float]] = []
        for o in range(KEEP - 1, -1, -1):
            p = probs_from_model(ts.window_x(d, len(d) - 1 - o), mean, std, coef, bias)
            u = round(float(p[0]) * 100, 1)
            dn = round(float(p[2]) * 100, 1)
            p_hist.append([u, round(100 - u - dn, 1), dn])

        def lots(b_col: str, s_col: str) -> list[list[int]]:
            return [
                [int(round(x / 1000)), int(round(y / 1000)), int(round((x - y) / 1000))]
                for x, y in zip(d[b_col].iloc[-(KEEP + 4) :], d[s_col].iloc[-(KEEP + 4) :])
            ]

        stocks_out.append(
            {
                "id": sid,
                "name": s["name"],
                "probs": p_hist[-1],
                "p": p_hist,
                "x": [round(float(v), 6) for v in ts.window_x(d, len(d) - 1).reshape(-1)],
                "px": [round(float(v), 2) for v in d["close"].iloc[-70:]],
                "vo": [round(float(v), 3) for v in d["vr"].iloc[-(KEEP + 19) :]],
                "fo": [round(float(v) * 100, 3) for v in d["fo"].iloc[-(KEEP + 19) :]],
                "tr": [round(float(v) * 100, 3) for v in d["tr"].iloc[-(KEEP + 19) :]],
                "fl": lots("f_buy", "f_sell"),
                "tl": lots("t_buy", "t_sell"),
            }
        )

    sp = report["split"]
    best = report["best_model"]
    w5 = report.get("w5_comparison") or {}

    new_model = {
        "classes": weights["classes"],
        "C": weights["C"],
        "mean": [round(float(v), 8) for v in weights["mean"]],
        "std": [round(float(v), 8) for v in weights["std"]],
        "coef": [[round(float(v), 8) for v in row] for row in weights["coef"]],
        "intercept": [round(float(v), 8) for v in weights["intercept"]],
    }

    # 重新以存入 real_data.json 的 8 位小數權重與 6 位小數 x 核對誤差，確認完全一致
    m_arr = np.asarray(new_model["mean"], dtype=np.float64)
    s_arr = np.asarray(new_model["std"], dtype=np.float64)
    c_arr = np.asarray(new_model["coef"], dtype=np.float64)
    b_arr = np.asarray(new_model["intercept"], dtype=np.float64)
    max_round_diff = 0.0
    for s_item in stocks_out:
        p_full = probs_from_model(np.asarray(s_item["x"], dtype=np.float64), mean, std, coef, bias)
        p_web = probs_from_model(np.asarray(s_item["x"], dtype=np.float64), m_arr, s_arr, c_arr, b_arr)
        max_round_diff = max(max_round_diff, float(np.max(np.abs(p_full - p_web))))
    if max_round_diff >= 1e-6:
        raise RuntimeError(f"8 位小數權重捨入後誤差過大：{max_round_diff:.3e}")

    new_metrics = {
        "samples": sp["total_samples"],
        "train": sp["train"]["samples"],
        "gap": sp["gap"]["samples"],
        "gap_days": sp["gap"]["trading_days"],
        "val": sp["val"]["samples"],
        "train_days": sp["train"]["trading_days"],
        "val_days": sp["val"]["trading_days"],
        "train_start": sp["train"]["start_date"],
        "train_end": sp["train"]["end_date"],
        "val_start": sp["val"]["start_date"],
        "val_end": sp["val"]["end_date"],
        "acc": best["val_acc"],
        "acc_base": best["val_majority_baseline"],
        "val_majority_class": best["val_majority_class"],
        "train_majority_class": best["train_majority_class"],
        "train_majority_on_val_acc": best["train_majority_on_val_acc"],
        "logloss": best["val_logloss"],
        "logloss_base": best["logloss_base_train_prior"],
        "logloss_uniform": best["logloss_base_uniform"],
        "confusion_matrix": best["confusion_matrix"],
        "thresholds": best["thresholds"],
        "stocks": len(stocks_out),
        "start": sp["train"]["start_date"],
        "end": sp["val"]["end_date"],
        "c_search": [
            {
                "C": r["C"],
                "val_logloss": round(r["val_logloss"], 4),
                "val_acc": round(r["val_acc"], 4),
                "selected": r["selected"],
            }
            for r in report["c_search"]
        ],
        "w5": {
            "C": w5.get("C", 0.0002),
            "samples": w5.get("samples", 13490),
            "train": w5.get("train", 10240),
            "val": w5.get("val", 3000),
            "start": w5.get("start", "2025-07-03"),
            "end": w5.get("end", "2026-10-16"),
            "acc": w5.get("acc", 0.491),
            "acc_base": w5.get("acc_base", 0.445),
            "logloss": w5.get("logloss", 0.9477),
            "logloss_base": w5.get("logloss_base", 1.083),
        },
    }

    now_tw = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（台灣時間）")
    return {
        "asof": asof,
        "dates": list(ref),
        "rdays": list(ref[-KEEP:]),
        "model": new_model,
        "metrics": new_metrics,
        "stocks": stocks_out,
        "updated": now_tw,
    }


def write_real_data_and_embed(
    new_rd: dict[str, Any],
    *,
    real_data_path: Path = REAL_DATA_PATH,
    index_html_path: Path = INDEX_HTML_PATH,
) -> None:
    """寫入 real_data.json 並更新 index.html 的內嵌 <script id="rd"> JSON 快照。"""
    compact_json = json.dumps(new_rd, ensure_ascii=False, separators=(",", ":"))
    tmp_rd = real_data_path.with_name(f".{real_data_path.name}.tmp")
    with tmp_rd.open("w", encoding="utf-8", newline="") as f:
        f.write(compact_json)
    os.replace(tmp_rd, real_data_path)

    html = index_html_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'(<script id="rd" type="application/json">)(.*?)(</script>)',
        flags=re.DOTALL,
    )
    if not pattern.search(html):
        raise RuntimeError('index.html 找不到 <script id="rd" type="application/json"> 標籤')

    updated_html = pattern.sub(lambda m: m.group(1) + compact_json + m.group(3), html, count=1)
    tmp_html = index_html_path.with_name(f".{index_html_path.name}.tmp")
    with tmp_html.open("w", encoding="utf-8", newline="\n") as f:
        f.write(updated_html)
    os.replace(tmp_html, index_html_path)


def main() -> int:
    ts.configure_console_utf8()
    new_rd = build_updated_real_data()
    write_real_data_and_embed(new_rd)
    print(
        f"已更新 real_data.json 與 index.html 內嵌快照："
        f"asof={new_rd['asof']}, 股票={len(new_rd['stocks'])} 檔, "
        f"C={new_rd['model']['C']}, val_acc={new_rd['metrics']['acc']:.2%}, "
        f"val_logloss={new_rd['metrics']['logloss']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
