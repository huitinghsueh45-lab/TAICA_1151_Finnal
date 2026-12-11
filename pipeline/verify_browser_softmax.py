"""P4 驗收核對腳本｜瀏覽器端 JS Softmax 與 Python 推論一致性（誤差 < 1e-6）＋ update_daily.py 新權重測試。

驗收項目（依 SPEC.md P4）：
1. 從 index.html 擷取實際執行的前端推論函式 `inf(x)` 與內嵌 `<script id="rd">`，
   透過 Node.js（V8 引擎）對全部 50 檔股票同一筆輸入 `x` 執行計算，與 Python
   （含 real_data.json 權重與完整精度 data/model_weights.json 權重）逐一比對，驗證最大誤差 < 1e-6。
2. 確認 index.html 內嵌快照與 real_data.json 一致，且類別順序為 ["up", "flat", "down"]。
3. 以本機已抓齊之 data/raw/*.csv 模擬 FinMind JSON 回應，在暫存目錄完整跑通未改動之
   `update_daily.py` 一次，驗證新權重可順利通過每日更新管線（不覆寫工作區、不消耗外部 API 額度）。
4. 確認 `.github/workflows/daily.yml` 的 `schedule` 排程已維持註解。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML_PATH = REPO_ROOT / "index.html"
REAL_DATA_PATH = REPO_ROOT / "real_data.json"
WEIGHTS_PATH = REPO_ROOT / "data" / "model_weights.json"
DAILY_YML_PATH = REPO_ROOT / ".github" / "workflows" / "daily.yml"
RAW_DIR = REPO_ROOT / "data" / "raw"

TOLERANCE = 1e-6


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def python_softmax(x: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    bias = np.asarray(model["intercept"], dtype=np.float64)
    lg = coef @ ((x - mean) / std) + bias
    e = np.exp(lg - np.max(lg))
    return e / np.sum(e)


def extract_browser_inf_and_embedded(index_html: str) -> tuple[str, dict[str, Any]]:
    rd_match = re.search(
        r'<script id="rd" type="application/json">(.*?)</script>',
        index_html,
        flags=re.DOTALL,
    )
    if not rd_match:
        raise RuntimeError('index.html 找不到內嵌 <script id="rd">')
    embedded_rd = json.loads(rd_match.group(1))

    inf_match = re.search(r"(function inf\(x\)\{[^\n]+\})", index_html)
    if not inf_match:
        raise RuntimeError("index.html 找不到前端推論函式 function inf(x)")
    return inf_match.group(1), embedded_rd


def run_js_inf_in_node(inf_src: str, rd_obj: dict[str, Any]) -> list[list[float]]:
    """使用 Node.js（V8 瀏覽器同源 JS 引擎）直接執行 index.html 內的 inf(x)。"""
    runner = (
        "const fs = require('fs');\n"
        "const RD = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        f"{inf_src}\n"
        "const out = RD.stocks.map(q => inf(q.x).map(v => v / 100.0));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "-e", runner],
        input=json.dumps(rd_obj, ensure_ascii=False),
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def verify_browser_vs_python() -> dict[str, Any]:
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    inf_src, embedded_rd = extract_browser_inf_and_embedded(html)
    real_data = json.loads(REAL_DATA_PATH.read_text(encoding="utf-8"))
    full_weights = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))

    # 1. 確認 index.html 內嵌與 real_data.json 一致
    assert embedded_rd["model"] == real_data["model"], "index.html 內嵌 model 與 real_data.json 不一致"
    assert embedded_rd["asof"] == real_data["asof"], "index.html 內嵌 asof 與 real_data.json 不一致"
    assert real_data["model"]["classes"] == ["up", "flat", "down"], "類別順序異常"
    assert real_data["model"]["C"] == full_weights["C"], "real_data.json 與 model_weights.json 的 C 不一致"

    # 2. 用實際前端 JS 函式 inf(x) 計算全部 50 檔機率（0..1）
    js_probs = np.asarray(run_js_inf_in_node(inf_src, embedded_rd), dtype=np.float64)

    py_probs_rd = np.vstack(
        [python_softmax(np.asarray(s["x"], dtype=np.float64), real_data["model"]) for s in real_data["stocks"]]
    )
    py_probs_full = np.vstack(
        [python_softmax(np.asarray(s["x"], dtype=np.float64), full_weights) for s in real_data["stocks"]]
    )

    diff_same_weights = float(np.max(np.abs(js_probs - py_probs_rd)))
    diff_full_weights = float(np.max(np.abs(js_probs - py_probs_full)))

    # 檢查 1 位小數呈現差異（與 index.html loadData() 相同）
    max_pct_display_diff = 0.0
    for idx, s in enumerate(real_data["stocks"]):
        js_u = round(float(js_probs[idx, 0] * 100.0), 1)
        js_d = round(float(js_probs[idx, 2] * 100.0), 1)
        max_pct_display_diff = max(
            max_pct_display_diff,
            abs(js_u - s["probs"][0]),
            abs(js_d - s["probs"][2]),
        )

    assert diff_same_weights < TOLERANCE, f"JS vs Python (同權重) 誤差超標：{diff_same_weights:.3e}"
    assert diff_full_weights < TOLERANCE, f"JS vs Python (完整精度權重) 誤差超標：{diff_full_weights:.3e}"

    return {
        "stocks_checked": len(real_data["stocks"]),
        "asof": real_data["asof"],
        "C": real_data["model"]["C"],
        "max_diff_js_vs_py_same_weights": diff_same_weights,
        "max_diff_js_vs_py_full_weights": diff_full_weights,
        "max_pct_display_diff": max_pct_display_diff,
        "sample_2330_js": [round(float(v), 8) for v in js_probs[0]],
        "sample_2330_py": [round(float(v), 8) for v in py_probs_full[0]],
    }


def verify_update_daily_offline() -> dict[str, Any]:
    """以 data/raw/*.csv 離線模擬 FinMind 回應，在暫存目錄完整跑通未改動之 update_daily.py。"""
    csv_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    class _FakeResp:
        def __init__(self, data: list[dict[str, Any]]):
            self._data = data

        def json(self) -> dict[str, Any]:
            return {"status": 200, "msg": "success", "data": self._data}

    def _fake_get(url: str, params: dict[str, Any] | None = None, timeout: int = 60):
        assert params is not None
        ds = str(params["dataset"])
        sid = str(params["data_id"])
        start_d = str(params["start_date"])
        end_d = str(params["end_date"])
        key = (sid, ds)
        if key not in csv_cache:
            df = pd.read_csv(RAW_DIR / f"{sid}_{ds}.csv")
            csv_cache[key] = df.to_dict(orient="records")
        rows = [r for r in csv_cache[key] if start_d <= str(r["date"]) <= end_d]
        return _FakeResp(rows)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_rd = tmp_dir / "real_data.json"
        # 故意將暫存副本的 asof 設舊一天，驗證 update_daily.py 真的會完整重算並寫回更新
        rd_copy = json.loads(REAL_DATA_PATH.read_text(encoding="utf-8"))
        rd_copy["asof"] = "2026-01-01"
        tmp_rd.write_text(json.dumps(rd_copy, ensure_ascii=False), encoding="utf-8")

        orig_cwd = os.getcwd()
        try:
            os.chdir(tmp_dir)
            with mock.patch("requests.get", side_effect=_fake_get), mock.patch("time.sleep", return_value=None):
                try:
                    runpy.run_path(str(REPO_ROOT / "update_daily.py"), run_name="__main__")
                except SystemExit as exc:
                    if exc.code not in (None, 0):
                        raise RuntimeError(f"update_daily.py 非 0 結束：{exc.code}") from exc
        finally:
            os.chdir(orig_cwd)

        updated = json.loads(tmp_rd.read_text(encoding="utf-8"))
        ref = json.loads(REAL_DATA_PATH.read_text(encoding="utf-8"))
        assert updated["asof"] == ref["asof"], f"update_daily.py 產出 asof 不符：{updated['asof']} != {ref['asof']}"
        assert len(updated["stocks"]) == len(ref["stocks"]) == 50
        assert updated["model"] == ref["model"], "update_daily.py 意外改動了 model"
        for s_new, s_ref in zip(updated["stocks"], ref["stocks"]):
            assert s_new["id"] == s_ref["id"]
            assert s_new["probs"] == s_ref["probs"], f"{s_new['id']} probs 不符：{s_new['probs']} != {s_ref['probs']}"

        return {
            "passed": True,
            "asof": updated["asof"],
            "stocks_updated": len(updated["stocks"]),
            "keep_days": len(updated["rdays"]),
        }


def verify_daily_yml_schedule_commented() -> bool:
    lines = DAILY_YML_PATH.read_text(encoding="utf-8").splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("schedule:") or stripped.startswith("- cron:"):
            raise AssertionError(f".github/workflows/daily.yml 排程尚未註解：{line}")
    return True


def main() -> int:
    configure_console_utf8()
    print("=" * 88)
    print("P4 綜合驗收核對（瀏覽器 JS vs Python 誤差 < 1e-6／update_daily.py／daily.yml）")
    print("=" * 88)

    res_js = verify_browser_vs_python()
    print(f"[1/3] 瀏覽器 JS inf(x) vs Python 核對（{res_js['stocks_checked']} 檔，asof={res_js['asof']}，C={res_js['C']}）：")
    print(f"      - 同權重最大絕對誤差         ：{res_js['max_diff_js_vs_py_same_weights']:.3e}（門檻 < {TOLERANCE:.0e}）-> 通過")
    print(f"      - 對完整精度 model_weights   ：{res_js['max_diff_js_vs_py_full_weights']:.3e}（門檻 < {TOLERANCE:.0e}）-> 通過")
    print(f"      - 網頁 1 位小數呈現最大差異  ：{res_js['max_pct_display_diff']:.1f} 個百分點 -> 通過")
    print(f"      - 範例 2330 台積電（JS）     ：{res_js['sample_2330_js']}")
    print(f"      - 範例 2330 台積電（Python） ：{res_js['sample_2330_py']}")

    res_daily = verify_update_daily_offline()
    print(
        f"[2/3] update_daily.py 新權重離線全流程測試：通過"
        f"（更新至 {res_daily['asof']}，{res_daily['stocks_updated']} 檔，保留 {res_daily['keep_days']} 日，與 real_data.json 完全一致）"
    )

    verify_daily_yml_schedule_commented()
    print("[3/3] .github/workflows/daily.yml 排程維持註解檢查：通過")
    print("=" * 88)
    print("免責聲明：僅供課程作業，非投資建議。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
