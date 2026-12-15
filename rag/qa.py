"""模組二 R2｜法說會 RAG 檢索與問答模組（供 CLI 與 Gradio 介面共用）。

依 SPEC.md 第 0 節、2.1 與 R2 規格實作：
1. 載入後必做檢查（防 W7 標籤放反）：
   - 載入 rag/index/（或 rag_index.zip）時，自動逐筆驗證每個切塊的 `company` 與 `doc_type`
     是否與 `source_file` 檔名規則 `{4位數代號}_{文件類型}.pdf` 完全一致；任一筆不一致即中止報錯。
   - 同步檢核 FAISS 向量總數與 chunks.jsonl 筆數一致。
2. 檢索策略：
   - 問題提及單一公司名或 4 位數代號 → 只檢索該公司，取 4 段（k_single=4）。
   - 問題提及多家公司（跨公司比較） → 僅檢索提及之公司，每家各取 2 段（k_per_company=2）。
   - 問題未提及任何公司 → 每家已建索引公司各取 2 段（k_per_company=2）。
3. 回答與出處規範：
   - 強制附出處，格式：（出處：公司，檔名，PDF 第 N 頁）。
   - 資料不足時固定回答「文件中沒提到」，不得以模型自身知識補答。
   - 維持 W4 客觀中立白名單風格，不預測、不建議買賣，附「僅供課程作業，非投資建議。」。
4. LLM 與金鑰規範：
   - 使用 Groq via `aisuite[groq]`（不裝 `[all]`），預設模型 `groq:openai/gpt-oss-20b`
     （嚴禁使用已於 2026/8/16 下架之 `llama-3.1-8b-instant`）。
   - 金鑰僅從環境變數 `GROQ_API_KEY` 或 Colab Secrets `Groq` 讀取（自動對應至 `GROQ_API_KEY`），
     絕不寫入程式碼或 log。
   - 遇 HTTP 429／RateLimitError 最多重試 3 次，間隔遞增（2s → 4s → 8s）。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import faiss
import numpy as np

# 跨設備彈性：以相對於本檔案的位置解析 repo 根目錄
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = REPO_ROOT / "rag" / "index"
DEFAULT_LLM_MODEL = "groq:openai/gpt-oss-20b"
DEPRECATED_MODELS: frozenset[str] = frozenset(
    {
        "llama-3.1-8b-instant",
        "groq:llama-3.1-8b-instant",
    }
)

# 預設檢索與重試參數（依 SPEC.md R2）
K_SINGLE_COMPANY = 4
K_PER_COMPANY = 2
DEFAULT_MIN_SCORE = 0.15
DEFAULT_MAX_RETRIES_429 = 3
DEFAULT_RETRY_BASE_SECONDS = 2.0
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0

ABSTAIN_TEXT = "文件中沒提到"
DISCLAIMER = "僅供課程作業，非投資建議。"

# 公司代號與中英文別名對照（用於自動偵測使用者問題提及的公司）
COMPANY_NAMES: dict[str, str] = {
    "2330": "台積電",
    "2454": "聯發科",
    "3231": "緯創",
    "6669": "緯穎",
}

COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "2330": ("2330", "台積電", "臺積電", "台積", "tsmc", "taiwan semiconductor"),
    "2454": ("2454", "聯發科", "聯發科技", "聯發", "mediatek", "mtk"),
    "3231": ("3231", "緯創", "緯創資通", "wistron"),
    "6669": ("6669", "緯穎", "緯穎科技", "wiwynn"),
}

SYSTEM_PROMPT = """你是一位嚴謹的台灣上市公司法說會與財報查證助手。你必須嚴格遵守以下所有規則：
1. 只能根據下方【檢索到的文件片段】作答，絕對不可以使用你自己的預訓練知識、背景常識或推測來補答。
2. 如果【檢索到的文件片段】中沒有明確包含足以回答問題的資訊，請直接且固定回答：
文件中沒提到
（不得自行編造或補充任何數字、日期、原因或背景說明）。
3. 回答版面與完整度：在完全依據文件片段的前提下，請先以清楚、條理分明且易讀易懂的繁體中文完整說明重點結論與關鍵數字（若文件同步記載統計期間、季增／年增幅度或主要組成項目，可簡要整理補充，但絕不可加入文件以外的推測）。
4. 回答中每一個引用的數據或事實都必須附上對應的精確出處，格式固定為：
（出處：公司，檔名，PDF 第 N 頁）
例如：（出處：2330 台積電，2330_EarningsRelease.pdf，PDF 第 1 頁）。
若某項比率或數值是直接由文件內兩個數字相除／相加推得，請於括號內一併註明計算方式與出處，例如：（計算自 77,848 / 168,058，出處：2454 聯發科，2454_Presentation.pdf，PDF 第 13 頁）。
不可改寫檔名或猜測頁碼，必須與片段標頭完全一致。
5. 若問題以中文提問但文件片段為英文，請以精確的繁體中文整理回答並保留原始關鍵數字與單位，同時附上正確出處。
6. 若為跨公司比較問題，請分別列出各公司文件中有記載的數據與出處；若其中某家公司文件未提及該項數據，須明寫該公司「文件中沒提到」。
7. 嚴格遵守中立客觀風格：不預測未來股價、不建議買進或賣出、不給目標價或投資操作建議。若使用者詢問「該買哪檔／適不適合買進」等投資建議，須明確婉拒提供買賣建議，僅客觀摘要文件已載明之事實（若無則答「文件中沒提到」）。
8. 在回答最末行附上：「僅供課程作業，非投資建議。」"""


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def sanitize_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def ensure_groq_api_key() -> str:
    """依 SPEC.md 0.2 取得 Groq 金鑰並對應至 GROQ_API_KEY（Colab Secret 名稱為 `Groq`）。"""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key

    # 本機若使用者設成環境變數 Groq，亦自動對應至 GROQ_API_KEY
    alt = os.environ.get("Groq", "").strip()
    if alt:
        os.environ["GROQ_API_KEY"] = alt
        return alt

    # Colab 環境：自動從 userdata.get('Groq') 讀取並設定 GROQ_API_KEY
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
            f"請改用 `{DEFAULT_LLM_MODEL}` 或其他現行 Groq 模型。"
        )
    if not clean.startswith("groq:"):
        clean = f"groq:{clean}"
    return clean


def parse_expected_tags_from_filename(source_file: str) -> tuple[str, str]:
    """依 SPEC.md 2.1 規則從檔名推回預期的 (company, doc_type)。"""
    name = Path(source_file).name
    if not name.lower().endswith(".pdf") or "_" not in name[:-4]:
        raise ValueError(f"無效的 source_file 檔名格式：{source_file}")
    company, doc_type = name[:-4].split("_", 1)
    company = company.strip()
    doc_type = doc_type.strip()
    if not re.fullmatch(r"\d{4}", company) or not doc_type:
        raise ValueError(f"source_file 無法解析 4 位數公司代號：{source_file}")
    return company, doc_type


def validate_chunks_company_labels(chunks: Sequence[dict[str, Any]]) -> None:
    """載入後必做檢查（SPEC.md R2）：驗證每筆 chunk 的 company 標籤與檔名完全一致，不一致即中止。"""
    if not chunks:
        raise ValueError("索引切塊清單為空，中止載入。")

    for idx, ch in enumerate(chunks):
        source_file = str(ch.get("source_file", "")).strip()
        company = str(ch.get("company", "")).strip()
        doc_type = str(ch.get("doc_type", "")).strip()
        page = ch.get("page")

        if not source_file or not company:
            raise ValueError(f"第 {idx} 筆切塊缺少 source_file 或 company 欄位：{ch}")

        expected_company, expected_doc_type = parse_expected_tags_from_filename(source_file)
        if company != expected_company:
            raise ValueError(
                f"【標籤一致性檢查失敗 — 立即中止】第 {idx} 筆切塊 company=`{company}` "
                f"與檔名 `{source_file}` 的代號 `{expected_company}` 不一致！"
                "（防範 W7 標籤放反問題，請重新執行 rag/build_index.py 建置索引。）"
            )
        if doc_type and doc_type != expected_doc_type:
            raise ValueError(
                f"【標籤一致性檢查失敗 — 立即中止】第 {idx} 筆切塊 doc_type=`{doc_type}` "
                f"與檔名 `{source_file}` 解析值 `{expected_doc_type}` 不一致！"
            )
        if not isinstance(page, int) or page <= 0:
            raise ValueError(f"第 {idx} 筆切塊頁碼無效：{page}（{source_file}）")


def format_company_label(company_code: str) -> str:
    name = COMPANY_NAMES.get(company_code)
    return f"{company_code} {name}" if name else company_code


def format_citation(chunk: dict[str, Any]) -> str:
    """依 SPEC.md R2 固定格式產生出處：（出處：公司，檔名，PDF 第 N 頁）。"""
    co_label = format_company_label(str(chunk["company"]))
    return f"（出處：{co_label}，{chunk['source_file']}，PDF 第 {chunk['page']} 頁）"


def detect_mentioned_companies(
    question: str,
    available_companies: Sequence[str],
) -> list[str]:
    """偵測問題中明確提及的公司代號或名稱（支援 4 位數代號、中文與英文別名）。"""
    q_lower = question.lower()
    found: list[str] = []

    for code in available_companies:
        aliases = list(COMPANY_ALIASES.get(code, (code,)))
        if code not in aliases:
            aliases.insert(0, code)

        matched = False
        for alias in aliases:
            al = alias.lower()
            # 英文或純數字別名採詞界比對，避免誤觸長數字（如 23300）或英文子字串
            if re.fullmatch(r"[a-z0-9 ]+", al):
                if re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", q_lower):
                    matched = True
                    break
            else:
                if al in q_lower:
                    matched = True
                    break
        if matched:
            found.append(code)

    return found


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    chunk_id: int
    company: str
    doc_type: str
    page: int
    source_file: str
    citation: str
    text: str


@dataclass
class QAResult:
    question: str
    answer: str
    routing_strategy: str
    target_companies: list[str]
    retrieved_chunks: list[RetrievedChunk]
    citations: list[str]
    model: str
    abstained: bool
    retries_used: int = 0


def _is_rate_limit_429(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg or "too many requests" in msg


def call_llm_with_retry(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_LLM_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries_429: int = DEFAULT_MAX_RETRIES_429,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    client_factory: Callable[[], Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[str, int]:
    """透過 aisuite[groq] 呼叫 Groq LLM；遇 429 最多重試 3 次（間隔遞增）。"""
    resolved_model = validate_model_name(model)
    api_key = ""
    if client_factory is None:
        api_key = ensure_groq_api_key()
        try:
            import aisuite as ai
        except ImportError as exc:
            raise RuntimeError(
                "找不到 `aisuite`。依 SPEC.md R2 請安裝 `pip install 'aisuite[groq]'`（勿裝 `[all]`）。"
            ) from exc
        client = ai.Client()
    else:
        client = client_factory()

    retries = 0
    while True:
        try:
            resp = client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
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


class RAGIndex:
    """FAISS 索引與切塊資料封裝（支援從 rag/index/ 目錄或 rag_index.zip 載入並自動驗證標籤）。"""

    def __init__(
        self,
        index: Any,
        chunks: list[dict[str, Any]],
        meta: dict[str, Any],
        embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        # 載入後必做檢查：所有 company 標籤必須與檔名一致，且向量數等於切塊數
        validate_chunks_company_labels(chunks)
        if int(index.ntotal) != len(chunks):
            raise ValueError(
                f"FAISS 向量總數 ({index.ntotal}) 與 chunks.jsonl 筆數 ({len(chunks)}) 不一致，中止載入。"
            )

        self.index = index
        self.chunks = chunks
        self.meta = meta
        self.embedding_model_name = str(meta.get("embedding_model", "google/embeddinggemma-300m"))
        self.companies: list[str] = sorted({str(c["company"]) for c in chunks})
        self._embedder = embedder
        self._st_model: Any = None

    @classmethod
    def load(
        cls,
        index_path: Path = DEFAULT_INDEX_DIR,
        *,
        embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> "RAGIndex":
        """從目錄（rag/index/）或壓縮檔（rag_index.zip）載入索引並立即驗證標籤一致性。"""
        if index_path.is_file() and index_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(index_path, "r") as zf:
                faiss_bytes = zf.read("faiss.index")
                chunks_text = zf.read("chunks.jsonl").decode("utf-8")
                meta_text = zf.read("index_meta.json").decode("utf-8")
        elif index_path.is_dir():
            faiss_file = index_path / "faiss.index"
            chunks_file = index_path / "chunks.jsonl"
            meta_file = index_path / "index_meta.json"
            for required in (faiss_file, chunks_file, meta_file):
                if not required.is_file():
                    raise FileNotFoundError(
                        f"找不到索引檔案：{required}（請先執行 `python rag/build_index.py`）"
                    )
            faiss_bytes = faiss_file.read_bytes()
            chunks_text = chunks_file.read_text(encoding="utf-8")
            meta_text = meta_file.read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"找不到有效的索引目錄或 zip 檔：{index_path}")

        faiss_index = faiss.deserialize_index(np.frombuffer(faiss_bytes, dtype=np.uint8))
        chunks = [json.loads(line) for line in chunks_text.splitlines() if line.strip()]
        meta = json.loads(meta_text)
        return cls(faiss_index, chunks, meta, embedder=embedder)

    def _load_st_model(self) -> Any:
        if self._st_model is not None:
            return self._st_model
        from sentence_transformers import SentenceTransformer

        hf_token = (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        ).strip()
        try:
            # 優先讀取本機快取（已跑過 R1 即可免連網秒載入）
            self._st_model = SentenceTransformer(
                self.embedding_model_name,
                local_files_only=True,
            )
        except Exception:
            self._st_model = SentenceTransformer(
                self.embedding_model_name,
                token=hf_token or None,
            )
        return self._st_model

    def encode_query(self, query: str) -> np.ndarray:
        if self._embedder is not None:
            vec = np.asarray(self._embedder([query]), dtype=np.float32)
        else:
            model = self._load_st_model()
            if hasattr(model, "encode_query"):
                vec = model.encode_query(
                    [query], normalize_embeddings=True, convert_to_numpy=True
                )
            elif hasattr(model, "prompts") and isinstance(model.prompts, dict) and "query" in model.prompts:
                vec = model.encode(
                    [query],
                    prompt_name="query",
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
            else:
                vec = model.encode(
                    [query], normalize_embeddings=True, convert_to_numpy=True
                )
            vec = np.asarray(vec, dtype=np.float32)

        if vec.ndim == 1:
            vec = vec[None, :]
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (vec / norms).astype(np.float32)

    def retrieve(
        self,
        question: str,
        *,
        k_single: int = K_SINGLE_COMPANY,
        k_per_company: int = K_PER_COMPANY,
    ) -> tuple[list[RetrievedChunk], str, list[str]]:
        """依 SPEC.md R2 路由規則檢索相關片段。

        - 問題含單一公司名或代號 → 只檢索該公司，取 4 段。
        - 問題含多家公司名或代號 → 只檢索提及之公司，每家各取 2 段。
        - 問題未提及任何公司 → 每家已建索引公司各取 2 段。
        """
        mentioned = detect_mentioned_companies(question, self.companies)
        qv = self.encode_query(question)
        scores, ids = self.index.search(qv, self.index.ntotal)

        ordered_pairs: list[tuple[float, dict[str, Any]]] = [
            (float(sc), self.chunks[int(idx)])
            for sc, idx in zip(scores[0], ids[0])
            if int(idx) >= 0
        ]

        selected: list[tuple[float, dict[str, Any]]] = []
        if len(mentioned) == 1:
            target = mentioned[0]
            strategy = f"single_company ({target}, top {k_single})"
            target_companies = [target]
            selected = [p for p in ordered_pairs if p[1]["company"] == target][:k_single]
        elif len(mentioned) > 1:
            strategy = f"multi_company_mentioned ({','.join(mentioned)}, {k_per_company} each)"
            target_companies = list(mentioned)
            for co in target_companies:
                selected.extend([p for p in ordered_pairs if p[1]["company"] == co][:k_per_company])
        else:
            strategy = f"all_companies ({','.join(self.companies)}, {k_per_company} each)"
            target_companies = list(self.companies)
            for co in target_companies:
                selected.extend([p for p in ordered_pairs if p[1]["company"] == co][:k_per_company])

        results: list[RetrievedChunk] = []
        for rank, (sc, ch) in enumerate(selected, start=1):
            results.append(
                RetrievedChunk(
                    rank=rank,
                    score=sc,
                    chunk_id=int(ch["chunk_id"]),
                    company=str(ch["company"]),
                    doc_type=str(ch["doc_type"]),
                    page=int(ch["page"]),
                    source_file=str(ch["source_file"]),
                    citation=format_citation(ch),
                    text=str(ch["text"]),
                )
            )
        return results, strategy, target_companies


def build_qa_messages(
    question: str,
    retrieved: Sequence[RetrievedChunk],
) -> list[dict[str, str]]:
    """組合嚴格附帶出處標頭的檢索上下文與使用者問題。"""
    context_blocks: list[str] = []
    for item in retrieved:
        context_blocks.append(
            f"[片段 {item.rank}] {item.citation}（相似度：{item.score:.4f}）\n{item.text}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    user_content = (
        f"【檢索到的文件片段】\n{context_str}\n\n"
        f"【使用者問題】\n{question}\n\n"
        "請嚴格依據上述文件片段作答，每項數據附上規定格式的出處；"
        "若文件片段無法回答該問題，請固定回答「文件中沒提到」。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def ensure_disclaimer(answer: str) -> str:
    text = answer.strip()
    if not text:
        return f"{ABSTAIN_TEXT}\n\n（{DISCLAIMER}）"
    if "非投資建議" not in text:
        return f"{text}\n\n（{DISCLAIMER}）"
    return text


class RAGQAEngine:
    """可重用之法說會 RAG 問答引擎（啟動時即載入並驗證索引，供 Gradio / R3 共用）。"""

    def __init__(
        self,
        index_path: Path = DEFAULT_INDEX_DIR,
        *,
        llm_model: str = DEFAULT_LLM_MODEL,
        min_score: float = DEFAULT_MIN_SCORE,
        embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.llm_model = validate_model_name(llm_model)
        self.min_score = min_score
        self.rag_index = RAGIndex.load(index_path, embedder=embedder)
        self._client_factory = client_factory

    def ask(
        self,
        question: str,
        *,
        k_single: int = K_SINGLE_COMPANY,
        k_per_company: int = K_PER_COMPANY,
        retrieve_only: bool = False,
    ) -> QAResult:
        q = question.strip()
        if not q:
            return QAResult(
                question="",
                answer=f"請輸入想查證的法說會或財報問題。\n\n（{DISCLAIMER}）",
                routing_strategy="empty_question",
                target_companies=[],
                retrieved_chunks=[],
                citations=[],
                model=self.llm_model,
                abstained=True,
            )

        retrieved, strategy, target_companies = self.rag_index.retrieve(
            q,
            k_single=k_single,
            k_per_company=k_per_company,
        )
        citations = list(dict.fromkeys(item.citation for item in retrieved))

        if retrieve_only:
            preview_lines = [
                f"- [{it.rank}] score={it.score:.4f} {it.citation}\n  {it.text[:160].replace(chr(10), ' ')}..."
                for it in retrieved
            ]
            return QAResult(
                question=q,
                answer="[僅檢索模式 — 未呼叫 LLM]\n" + "\n".join(preview_lines) + f"\n\n（{DISCLAIMER}）",
                routing_strategy=strategy,
                target_companies=target_companies,
                retrieved_chunks=retrieved,
                citations=citations,
                model=self.llm_model,
                abstained=False,
            )

        # 低相似度防呆：檢索不到相關內容時直接回覆「文件中沒提到」，杜絕模型自行補答
        max_score = max((it.score for it in retrieved), default=-1.0)
        if not retrieved or max_score < self.min_score:
            return QAResult(
                question=q,
                answer=f"{ABSTAIN_TEXT}\n\n（{DISCLAIMER}）",
                routing_strategy=strategy,
                target_companies=target_companies,
                retrieved_chunks=retrieved,
                citations=[],
                model=self.llm_model,
                abstained=True,
            )

        messages = build_qa_messages(q, retrieved)
        raw_answer, retries_used = call_llm_with_retry(
            messages,
            model=self.llm_model,
            client_factory=self._client_factory,
        )
        final_answer = ensure_disclaimer(raw_answer)
        abstained = ABSTAIN_TEXT in raw_answer

        return QAResult(
            question=q,
            answer=final_answer,
            routing_strategy=strategy,
            target_companies=target_companies,
            retrieved_chunks=retrieved,
            citations=[] if abstained else citations,
            model=self.llm_model,
            abstained=abstained,
            retries_used=retries_used,
        )


def format_sources_markdown(result: QAResult) -> str:
    """將檢索到的片段整理為 Gradio 介面可顯示的查證來源區塊。"""
    lines = [
        f"**檢索策略**：`{result.routing_strategy}`｜**使用模型**：`{result.model}`",
        "",
    ]
    if not result.retrieved_chunks:
        lines.append("（未檢索到相關片段）")
        return "\n".join(lines)

    for it in result.retrieved_chunks:
        snippet = it.text.replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220] + "…"
        lines.append(f"{it.rank}. **{it.citation}**（相似度 `{it.score:.4f}`）\n   > {snippet}")
    return "\n\n".join(lines)


# 供 Gradio 單行呼叫之共用實例快取
_CACHED_ENGINE: RAGQAEngine | None = None


def gradio_answer(
    question: str,
    *,
    index_path: Path = DEFAULT_INDEX_DIR,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> tuple[str, str]:
    """供 Gradio（A3）呼叫之函式，回傳 (回答 Markdown, 檢索出處明細 Markdown)。"""
    global _CACHED_ENGINE
    if _CACHED_ENGINE is None:
        _CACHED_ENGINE = RAGQAEngine(index_path=index_path, llm_model=llm_model)
    res = _CACHED_ENGINE.ask(question)
    return res.answer, format_sources_markdown(res)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模組二 R2：法說會 RAG 問答 CLI（亦供 Gradio 匯入使用）。")
    parser.add_argument("question", nargs="?", default=None, help="要提問的法說會或財報問題")
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="FAISS 索引目錄或 rag_index.zip 路徑（預設：rag/index）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help=f"aisuite Groq 模型名稱（預設：{DEFAULT_LLM_MODEL}；禁止 llama-3.1-8b-instant）",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="僅執行標籤檢查與向量檢索路由，不呼叫 Groq LLM",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 格式輸出結果（便於 R3 批次評估）",
    )
    return parser.parse_args(argv)


def _print_result(result: QAResult, *, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {
                    **asdict(result),
                    "retrieved_chunks": [asdict(c) for c in result.retrieved_chunks],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("=" * 90)
        print(f"問題：{result.question}")
        print(f"路由：{result.routing_strategy} | 模型：{result.model}")
        print("-" * 90)
        print(result.answer)
        print("-" * 90)
        print("檢索出處：")
        for it in result.retrieved_chunks:
            print(f"  [{it.rank}] score={it.score:.4f} {it.citation}")
        print("=" * 90)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    args = parse_args(argv)

    try:
        engine = RAGQAEngine(index_path=args.index_path, llm_model=args.model)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1

    if args.question:
        try:
            result = engine.ask(args.question, retrieve_only=args.retrieve_only)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[錯誤] {exc}", file=sys.stderr)
            return 1
        _print_result(result, as_json=args.as_json)
        return 0

    # 未帶問題參數時進入互動提問模式（索引僅載入一次）
    print(f"已載入索引（{len(engine.rag_index.chunks)} 切塊，公司：{', '.join(engine.rag_index.companies)}）。")
    print("請直接輸入問題按 Enter（輸入 q 或 exit 結束）：")
    while True:
        try:
            q = input("\n問題> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已結束。")
            return 0
        if not q:
            continue
        if q.lower() in ("q", "quit", "exit"):
            print("已結束。")
            return 0
        try:
            result = engine.ask(q, retrieve_only=args.retrieve_only)
            _print_result(result, as_json=args.as_json)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[錯誤] {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
