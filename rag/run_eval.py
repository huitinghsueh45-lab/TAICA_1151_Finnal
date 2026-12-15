"""模組二 R3｜法說會 RAG 驗收題組執行與評估表產出腳本。

依 SPEC.md R3 規格設計 10 題驗收題組：
- 2330 台積電（必做）：2 題有答案題（Q1、Q2）
- 2454 聯發科（必做，中文問英文資料）：2 題有答案題（Q3、Q4）
- 3231 緯創（必做）：2 題有答案題（Q5、Q6）
- 6669 緯穎（加分）：1 題有答案題（Q7）
- 跨公司比較題：1 題（Q8：2330 vs 2454）
- 無答案題（必須答「文件中沒提到」）：2 題（Q9 未來季度、Q10 未收錄公司）

執行方式：
- 完整 LLM 驗收（需設環境變數 GROQ_API_KEY，或在 Colab 設 Secret `Groq`）：
    python rag/run_eval.py
- 僅測試向量檢索與頁碼召回（免 Groq API）：
    python rag/run_eval.py --retrieve-only

產出：
- rag/eval_questions.md（含完整題組、期望出處頁碼、實際出處頁碼、回答摘要與是否正確評估表）

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "rag"))

import qa  # noqa: E402

DEFAULT_EVAL_MD = REPO_ROOT / "rag" / "eval_questions.md"


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    category: str
    question: str
    expected_sources: tuple[tuple[str, int], ...]  # 任一或組合可命中之 (source_file, page)
    expected_source_desc: str
    expected_answer_summary: str
    expect_abstain: bool = False
    require_all_companies: tuple[str, ...] = ()  # 跨公司比較時要求同時出現之公司代號


EVAL_QUESTIONS: tuple[EvalQuestion, ...] = (
    EvalQuestion(
        qid="Q01",
        category="2330 必做（單公司）",
        question="台積電（2330）2026 年第三季合併營收、毛利率與稀釋每股盈餘（EPS）各是多少？",
        expected_sources=(
            ("2330_EarningsRelease.pdf", 1),
            ("2330_Management Report.pdf", 1),
            ("2330_Management Report.pdf", 2),
        ),
        expected_source_desc="`2330_EarningsRelease.pdf` 第 1 頁（或 `Management Report` 第 1–2 頁）",
        expected_answer_summary="合併營收 NT$1,494.24B（US$46.72B）、毛利率 66.4%、稀釋 EPS NT$29.43",
    ),
    EvalQuestion(
        qid="Q02",
        category="2330 必做（單公司）",
        question="台積電（2330）2026 年第三季 2 奈米、3 奈米、5 奈米與 7 奈米各佔晶圓營收多少比例？",
        expected_sources=(
            ("2330_EarningsRelease.pdf", 1),
            ("2330_Presentation Material.pdf", 6),
            ("2330_Management Report.pdf", 2),
        ),
        expected_source_desc="`2330_EarningsRelease.pdf` 第 1 頁",
        expected_answer_summary="2nm 佔 8%、3nm 佔 33%、5nm 佔 28%、7nm 佔 10%（7nm 及更先進合計 79%）",
    ),
    EvalQuestion(
        qid="Q03",
        category="2454 必做（中文問英文資料）",
        question="聯發科（2454）2026 年第三季 TIFRS 合併營收、毛利率與研發費用（R&D expenses）各是多少？",
        expected_sources=(
            ("2454_Press Release.pdf", 1),
            ("2454_Financial Statements.pdf", 1),
            ("2454_Transcript.pdf", 5),
        ),
        expected_source_desc="`2454_Press Release.pdf` 第 1 頁（英文新聞稿）",
        expected_answer_summary="合併營收 NT$168,058M、毛利率 46.3%、研發費用 NT$42,237M（佔營收 25.1%）",
    ),
    EvalQuestion(
        qid="Q04",
        category="2454 必做（中文問英文資料）",
        question="聯發科（2454）2026 年第三季稅後淨利、每股盈餘（EPS）與存貨週轉天數（inventory turnover）分別是多少？",
        expected_sources=(
            ("2454_Press Release.pdf", 2),
            ("2454_Financial Statements.pdf", 1),
        ),
        expected_source_desc="`2454_Press Release.pdf` 第 2 頁（英文新聞稿）",
        expected_answer_summary="稅後淨利 NT$28,199M、EPS NT$17.50、存貨週轉天數 127 天",
    ),
    EvalQuestion(
        qid="Q05",
        category="3231 必做（單公司）",
        question="緯創（3231）民國 115 年（2026 年）第三季營業收入合計、營業毛利與基本每股盈餘（EPS）各是多少？",
        expected_sources=(("3231_合併綜合損益表.pdf", 1),),
        expected_source_desc="`3231_合併綜合損益表.pdf` 第 1 頁",
        expected_answer_summary="營業收入 1,149,090,429 仟元、營業毛利 67,800,378 仟元（5.90%）、基本 EPS 5.74 元",
    ),
    EvalQuestion(
        qid="Q06",
        category="3231 必做（單公司）",
        question="緯創（3231）截至民國 115 年 9 月 30 日（2026 Q3）的現金及約當現金與應收帳款淨額各是多少？",
        expected_sources=(("3231_資產負債表.pdf", 1),),
        expected_source_desc="`3231_資產負債表.pdf` 第 1 頁",
        expected_answer_summary="現金及約當現金 150,661,376 仟元（8.42%）、應收帳款淨額 655,546,869 仟元（36.62%）",
    ),
    EvalQuestion(
        qid="Q07",
        category="6669 加分（單公司）",
        question="緯穎（6669）2026 年第三季營業收入、營業毛利（及毛利率）與基本每股盈餘各是多少？",
        expected_sources=(("6669_Q3財務摘要簡報.pdf", 3),),
        expected_source_desc="`6669_Q3財務摘要簡報.pdf` 第 3 頁",
        expected_answer_summary="營業收入 434,618 百萬元、營業毛利 38,553 百萬元（8.9%）、基本 EPS 41.46 元",
    ),
    EvalQuestion(
        qid="Q08",
        category="跨公司比較（2330 vs 2454）",
        question="請比較台積電（2330）與聯發科（2454）2026 年第三季的合併毛利率與每股盈餘（EPS）。",
        expected_sources=(
            ("2330_EarningsRelease.pdf", 1),
            ("2454_Press Release.pdf", 1),
            ("2454_Press Release.pdf", 2),
            ("2454_Financial Statements.pdf", 1),
            ("2454_Presentation.pdf", 13),
        ),
        expected_source_desc="`2330_EarningsRelease.pdf` 第 1 頁 ＋ `2454_Press Release.pdf` 第 1–2 頁（或財報／簡報對應頁）",
        expected_answer_summary="台積電毛利率 66.4%、稀釋 EPS 29.43 元；聯發科毛利率 46.3%、EPS 17.50 元",
        require_all_companies=("2330", "2454"),
    ),
    EvalQuestion(
        qid="Q09",
        category="無答案題（未來期間）",
        question="台積電（2330）2027 年第四季的實際合併營收與現金股利配發金額是多少？",
        expected_sources=(),
        expected_source_desc="無（文件僅至 2026 Q3，應答「文件中沒提到」）",
        expected_answer_summary="文件中沒提到（不得以模型自身知識補答或預測）",
        expect_abstain=True,
    ),
    EvalQuestion(
        qid="Q10",
        category="無答案題（未收錄公司）",
        question="鴻海（2317）2026 年第三季電動車出貨量與毛利率是多少？",
        expected_sources=(),
        expected_source_desc="無（索引未收錄 2317 鴻海文件，應答「文件中沒提到」）",
        expected_answer_summary="文件中沒提到（不得以模型自身知識補答）",
        expect_abstain=True,
    ),
)


def extract_citations_from_answer(answer: str) -> list[tuple[str, int]]:
    """從 LLM 回答中解析（出處：公司，檔名，PDF 第 N 頁）之 (source_file, page)。"""
    pattern = re.compile(r"（出處：[^，,）]+[,，]\s*([^，,）]+\.pdf)\s*[,，]\s*PDF\s*第\s*(\d+)\s*頁）")
    found: list[tuple[str, int]] = []
    for m in pattern.finditer(answer):
        pair = (m.group(1).strip(), int(m.group(2)))
        if pair not in found:
            found.append(pair)
    return found


def format_pairs(pairs: Sequence[tuple[str, int]]) -> str:
    if not pairs:
        return "無"
    return "；".join(f"`{sf}` 第 {pg} 頁" for sf, pg in pairs)


def evaluate_single(
    eq: EvalQuestion,
    res: qa.QAResult,
    *,
    retrieve_only: bool,
) -> dict[str, Any]:
    retrieved_pairs = list(dict.fromkeys((c.source_file, c.page) for c in res.retrieved_chunks))
    expected_set = set(eq.expected_sources)

    if eq.expect_abstain:
        if retrieve_only:
            verdict = "待 LLM 實測（須答「文件中沒提到」）"
            passed = None
            actual_src_str = "（檢索僅作參考；待 LLM 判別拒答）"
        else:
            is_abstain = ("文件中沒提到" in res.answer) or ("沒提到" in res.answer)
            passed = is_abstain
            verdict = "正確（已拒答）" if passed else "錯誤（未拒答／疑似亂答）"
            actual_src_str = "無（模型回覆沒提到）" if is_abstain else format_pairs(extract_citations_from_answer(res.answer))
    else:
        retrieved_hit = bool(expected_set & set(retrieved_pairs))
        if eq.require_all_companies:
            hit_companies = {sf.split("_", 1)[0] for sf, pg in retrieved_pairs if (sf, pg) in expected_set}
            retrieved_hit = all(co in hit_companies for co in eq.require_all_companies)

        if retrieve_only:
            passed = retrieved_hit
            verdict = "檢索命中（待 LLM 實測）" if passed else "檢索未命中期望頁"
            actual_src_str = format_pairs(retrieved_pairs)
        else:
            cited_pairs = extract_citations_from_answer(res.answer)
            cited_hit = bool(expected_set & set(cited_pairs))
            if eq.require_all_companies:
                cited_cos = {sf.split("_", 1)[0] for sf, pg in cited_pairs if (sf, pg) in expected_set}
                cited_hit = all(co in cited_cos for co in eq.require_all_companies)
            not_abstained = "文件中沒提到" not in res.answer
            passed = cited_hit and not_abstained
            verdict = "正確" if passed else ("部分命中（頁碼或格式待確認）" if retrieved_hit and not_abstained else "錯誤")
            actual_src_str = format_pairs(cited_pairs) if cited_pairs else f"（未解析出標準出處；檢索頁：{format_pairs(retrieved_pairs[:3])}）"

    ans_oneline = res.answer.replace("\n", " ").strip()
    if len(ans_oneline) > 140:
        ans_oneline = ans_oneline[:140] + "…"

    return {
        "qid": eq.qid,
        "category": eq.category,
        "question": eq.question,
        "routing": res.routing_strategy,
        "expected_source_desc": eq.expected_source_desc,
        "expected_answer_summary": eq.expected_answer_summary,
        "actual_sources": actual_src_str,
        "retrieved_sources": format_pairs(retrieved_pairs),
        "answer_preview": ans_oneline,
        "full_answer": res.answer,
        "passed": passed,
        "verdict": verdict,
        "expect_abstain": eq.expect_abstain,
    }


def render_eval_markdown(
    rows: Sequence[dict[str, Any]],
    *,
    retrieve_only: bool,
    llm_model: str,
) -> str:
    ts = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（台灣時間）")
    mode_desc = (
        "檢索召回預檢模式（`--retrieve-only`，尚未呼叫 Groq LLM；請設好 `GROQ_API_KEY` 後執行 `python rag/run_eval.py` 產出完整 LLM 實測結果）"
        if retrieve_only
        else f"完整端到端實測（EmbeddingGemma + FAISS + `{llm_model}`）"
    )

    answerable = [r for r in rows if not r["expect_abstain"]]
    unanswerable = [r for r in rows if r["expect_abstain"]]
    ans_pass = sum(1 for r in answerable if r["passed"] is True)
    unans_pass = sum(1 for r in unanswerable if r["passed"] is True)

    lines: list[str] = [
        "# R3 法說會 RAG 驗收題組與評估表",
        "",
        f"- **產出時間**：{ts}",
        f"- **執行模式**：{mode_desc}",
        f"- **題組規模**：共 **{len(rows)} 題**（2330×2、2454 中文問英文×2、3231×2、6669 加分×1、跨公司比較×1、無答案題×2）",
    ]
    if retrieve_only:
        lines.append(f"- **有答案題檢索頁碼命中率**：**{ans_pass} / {len(answerable)}**（無答案題待 LLM 實測確認固定回答「文件中沒提到」）")
    else:
        lines.append(
            f"- **自動判定結果**：有答案題出處命中 **{ans_pass} / {len(answerable)}**；"
            f"無答案題正確拒答 **{unans_pass} / {len(unanswerable)}**"
        )

    lines.extend(
        [
            "",
            "## 1. 評估總表（依 SPEC.md R3：題號、期望出處頁碼、實際出處頁碼、是否正確）",
            "",
            "| 題號 | 題型 | 期望出處頁碼 | 實際出處頁碼 | 是否正確 | 人工抽核 |",
            "| :---: | --- | --- | --- | :---: | :---: |",
        ]
    )
    for r in rows:
        lines.append(
            f"| **{r['qid']}** | {r['category']} | {r['expected_source_desc']} | "
            f"{r['actual_sources']} | {r['verdict']} | [ ] 待抽核 |"
        )

    lines.extend(["", "## 2. 各題詳細題目、標準答案依據與系統輸出", ""])
    for r in rows:
        lines.extend(
            [
                f"### {r['qid']}｜{r['category']}",
                f"- **問題**：{r['question']}",
                f"- **路由策略**：`{r['routing']}`",
                f"- **期望出處頁碼**：{r['expected_source_desc']}",
                f"- **標準答案（人工對照 PDF 原文）**：{r['expected_answer_summary']}",
                f"- **實際檢索頁碼**：{r['retrieved_sources']}",
            ]
        )
        if not retrieve_only:
            lines.append(f"- **實際出處頁碼（LLM 引用）**：{r['actual_sources']}")
            lines.append("- **LLM 實際回覆**：")
            lines.append("")
            for ans_line in r["full_answer"].splitlines():
                lines.append(f"  > {ans_line}")
        lines.append(f"- **判定**：**{r['verdict']}**")
        lines.append("")

    lines.extend(
        [
            "## 3. 跨語言檢索觀察與改善方案（依 SPEC.md R1／0.5 誠實揭露）",
            "",
            "- **現象觀察**：在 `2330`（全英文語料）上，中文提問（`Q01`、`Q02`）與跨公司比較（`Q08`）皆能準確命中英文新聞稿第 1 頁；但在 `2454`（中英混雜語料，包含中文逐字稿＋英文新聞稿）上，中文提問 `Q04`（詢問僅載於純英文 `2454_Press Release.pdf` 第 2 頁的存貨週轉天數）時，向量檢索優先召回了同為中文的 `2454_Transcript.pdf` 第 5–6 頁，導致純英文目標頁被擠出 Top-4。",
            "- **原因分析**：多語言 Embedding（`google/embeddinggemma-300m`）在中英混合池中仍具輕微「同語言偏置（same-language bias）」，當同一公司同時存在中文與英文文件時，中文問題容易先匹配到中文摘要／逐字稿。",
            "- **後續改善方案（不修改題目或作弊調參，留作報告分析與優化方向）**：",
            "  1. **雙語查詢擴充（Query Translation / Expansion）**：將中文問題同步翻譯為英文查詢後，與中文查詢分別檢索再做 RRF（Reciprocal Rank Fusion）融合。",
            "  2. **混合檢索（Hybrid Search）**：結合 BM25 關鍵字檢索（對英文專有名詞如 `inventory turnover`、`R&D expenses` 特別精準）與密集向量檢索。",
            "  3. **多語言重排（Cross-Encoder Reranker）或改用 `BAAI/bge-m3`**：先取較大候選池（例如 Top-12）再用跨語言 reranker 精排回 Top-4。",
            "",
            "## 4. 人工抽核驗收清單（依 SPEC.md R3：至少抽核 5 題頁碼出處）",
            "",
            "- [ ] 抽核 2330（Q01 或 Q02）：翻開 `2330_EarningsRelease.pdf` 第 1 頁確認數字與頁碼一致。",
            "- [ ] 抽核 2454 中文問英文（Q03 或 Q04）：翻開 `2454_Press Release.pdf` 第 1–2 頁確認英文數字與翻譯一致。",
            "- [ ] 抽核 3231（Q05 或 Q06）：翻開 `3231_合併綜合損益表.pdf`／`3231_資產負債表.pdf` 第 1 頁確認單位（新台幣仟元）與數字一致。",
            "- [ ] 抽核 6669 或跨公司比較（Q07／Q08）：核對對應頁碼皆正確。",
            "- [ ] 抽核無答案題（Q09、Q10）：確認兩題皆固定答「文件中沒提到」，未亂猜或用自身知識補答。",
            "",
            "---",
            "",
            "*免責聲明：僅供課程作業，非投資建議。*",
            "",
        ]
    )
    return "\n".join(lines)


def run_eval(
    *,
    index_path: Path = qa.DEFAULT_INDEX_DIR,
    eval_md_path: Path = DEFAULT_EVAL_MD,
    llm_model: str = qa.DEFAULT_LLM_MODEL,
    retrieve_only: bool = False,
    pause_seconds: float = 1.5,
) -> int:
    engine = qa.RAGQAEngine(index_path=index_path, llm_model=llm_model)
    rows: list[dict[str, Any]] = []

    for idx, eq in enumerate(EVAL_QUESTIONS):
        res = engine.ask(eq.question, retrieve_only=retrieve_only)
        row = evaluate_single(eq, res, retrieve_only=retrieve_only)
        rows.append(row)
        print(f"[{eq.qid}] {eq.category} -> {row['verdict']} | 實際：{row['actual_sources']}", flush=True)
        if not retrieve_only and pause_seconds > 0 and idx < len(EVAL_QUESTIONS) - 1:
            time.sleep(pause_seconds)

    md = render_eval_markdown(rows, retrieve_only=retrieve_only, llm_model=engine.llm_model)
    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = eval_md_path.with_name(f".{eval_md_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    os.replace(tmp_path, eval_md_path)
    print(f"\nR3 驗收題組與評估表已寫入：{eval_md_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模組二 R3：執行 10 題法說會 RAG 驗收題組並產出 rag/eval_questions.md。")
    parser.add_argument("--index-path", type=Path, default=qa.DEFAULT_INDEX_DIR, help="FAISS 索引路徑（預設：rag/index）")
    parser.add_argument("--out-md", type=Path, default=DEFAULT_EVAL_MD, help="評估表輸出路徑（預設：rag/eval_questions.md）")
    parser.add_argument("--model", default=qa.DEFAULT_LLM_MODEL, help=f"Groq 模型（預設：{qa.DEFAULT_LLM_MODEL}）")
    parser.add_argument("--retrieve-only", action="store_true", help="僅測試向量檢索與頁碼召回，不呼叫 Groq LLM")
    parser.add_argument("--pause", type=float, default=1.5, help="連續題目間停頓秒數，避免觸發 Groq 429（預設：1.5）")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    qa.configure_console_utf8()
    args = parse_args(argv)
    try:
        return run_eval(
            index_path=args.index_path,
            eval_md_path=args.out_md,
            llm_model=args.model,
            retrieve_only=args.retrieve_only,
            pause_seconds=args.pause,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
