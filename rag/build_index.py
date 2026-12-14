"""模組二 R1｜法說會 PDF 解析、切塊（1000/200）、EmbeddingGemma 向量化與 FAISS 建索引。

依 SPEC.md 第 0 節、2.1 與 R1 規格實作：
1. 掃描 rag/pdfs/*.pdf，依檔名規則 `{4位數代號}_{文件類型}.pdf` 自動產生 metadata：
   - company（第一個底線前之 4 位數代號）
   - doc_type（第一個底線後、去掉 .pdf 的部分，可含空白與中文）
   - page（1-based PDF 頁碼）
   - source_file（原始檔名）
   若任一 PDF 檔名無法判斷 4 位數代號，程式立即中止並報錯，不得手動標記。
2. 逐頁擷取文字並偵測掃描型（無文字層）PDF：若整份或過半頁面低於字數門檻，印出明確警告並記錄於報告。
3. 逐頁進行遞迴字元切塊（預設 chunk_size=1000、chunk_overlap=200），確保每塊均具精確頁碼出處。
4. 預設以支援中英多語言之 EmbeddingGemma（google/embeddinggemma-300m）編碼並 L2 正規化，
   建立 FAISS IndexFlatIP（餘弦相似度），儲存至 rag/index/ 並可打包為 rag/index/rag_index.zip。
5. Hugging Face Token（若下載受限模型需要）僅從環境變數 HF_TOKEN 或 HUGGING_FACE_HUB_TOKEN 讀取，
   絕不寫入程式碼、索引檔或 log。

僅供課程作業，非投資建議。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-300m"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_MIN_PAGE_CHARS = 20
DEFAULT_BATCH_SIZE = 32
ZIP_NAME = "rag_index.zip"

COMPANY_NAMES: dict[str, str] = {
    "2330": "台積電",
    "2454": "聯發科",
    "3231": "緯創",
    "6669": "緯穎",
}

# 跨設備彈性：以相對於本檔案的位置解析專案根目錄
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF_DIR = REPO_ROOT / "rag" / "pdfs"
DEFAULT_INDEX_DIR = REPO_ROOT / "rag" / "index"
DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "r1_index_report.md"


def configure_console_utf8() -> None:
    """避免 Windows 主控台預設編碼造成中文輸出失敗。"""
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


def parse_pdf_filename(filename: str) -> tuple[str, str]:
    """依 SPEC.md 2.1 由檔名自動解析 (company, doc_type)；非 4 位數字開頭立即報錯中止。"""
    name = Path(filename).name
    if not name.lower().endswith(".pdf"):
        raise ValueError(f"非 PDF 檔案：{name}")

    stem = name[:-4]
    if "_" not in stem:
        raise ValueError(
            f"檔名格式錯誤（缺少底線分隔代號與文件類型）：{name}；"
            "請改為 `{4位數代號}_{文件類型}.pdf`（例如 `2330_Financial Statements.pdf`）。"
        )

    company, doc_type = stem.split("_", 1)
    company = company.strip()
    doc_type = doc_type.strip()

    if not re.fullmatch(r"\d{4}", company):
        raise ValueError(
            f"檔名無法判斷 4 位數字公司代號：{name}（解析得 `{company}`）；"
            "依 SPEC.md 2.1 規定中止建置，請修正檔名後再執行。"
        )
    if not doc_type:
        raise ValueError(f"檔名缺少文件類型：{name}")

    return company, doc_type


def normalize_page_text(raw_text: str | None) -> str:
    """清理 PDF 擷取文字之控制字元與多餘空白行，保留段落與表格換行。"""
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_text_recursive(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Sequence[str] = ("\n\n", "\n", "。", "！", "？", ". ", " ", ""),
) -> list[str]:
    """無外部重依賴之遞迴字元切塊器（預設 chunk_size=1000, chunk_overlap=200）。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必須為正整數")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("chunk_overlap 必須 >= 0 且小於 chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    def _split_atomic(segment: str, sep_idx: int) -> list[str]:
        if len(segment) <= chunk_size:
            return [segment]
        if sep_idx >= len(separators):
            return [segment[i : i + chunk_size] for i in range(0, len(segment), chunk_size)]

        sep = separators[sep_idx]
        if sep == "":
            return [segment[i : i + chunk_size] for i in range(0, len(segment), chunk_size)]

        if sep not in segment:
            return _split_atomic(segment, sep_idx + 1)

        raw_parts = segment.split(sep)
        # 保留句尾標點符號於前段，避免斷句失真
        keep_sep_suffix = sep in ("。", "！", "？", ". ")
        pieces: list[str] = []
        for idx, part in enumerate(raw_parts):
            piece = part + (sep if keep_sep_suffix and idx < len(raw_parts) - 1 else "")
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) > chunk_size:
                pieces.extend(_split_atomic(piece, sep_idx + 1))
            else:
                pieces.append(piece)
        return pieces

    units = _split_atomic(text, 0)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        sep_cost = 1 if current_parts else 0
        if current_len + sep_cost + len(unit) <= chunk_size:
            current_parts.append(unit)
            current_len += sep_cost + len(unit)
            continue

        if current_parts:
            chunk_str = "\n".join(current_parts).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # 依 chunk_overlap 保留尾端重疊文字作為下一塊起頭
            if chunk_overlap > 0 and chunk_str:
                tail = chunk_str[-chunk_overlap:].strip()
                if tail and len(tail) + 1 + len(unit) <= chunk_size:
                    current_parts = [tail, unit]
                    current_len = len(tail) + 1 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)
        else:
            current_parts = [unit]
            current_len = len(unit)

    if current_parts:
        last_chunk = "\n".join(current_parts).strip()
        if last_chunk:
            chunks.append(last_chunk)

    return chunks


@dataclass
class FileIndexStats:
    """單份 PDF 之解析、掃描偵測與切塊統計。"""

    source_file: str
    company: str
    company_name: str
    doc_type: str
    pages: int
    total_chars: int
    low_text_pages: int
    low_text_page_numbers: list[int]
    scan_status: str  # "ok" | "partial_low_text" | "scanned_no_text"
    chunks: int


@dataclass
class ChunkRecord:
    """單一文字切塊與自動產生之 metadata（SPEC.md 2.1）。"""

    chunk_id: int
    company: str
    doc_type: str
    page: int
    source_file: str
    chunk_in_page: int
    char_len: int
    text: str


def extract_and_chunk_pdfs(
    pdf_dir: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_page_chars: int = DEFAULT_MIN_PAGE_CHARS,
) -> tuple[list[ChunkRecord], list[FileIndexStats], list[str]]:
    """驗證全部 PDF 檔名、擷取文字、偵測掃描型 PDF 並執行逐頁切塊。"""
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"找不到 PDF 目錄：{pdf_dir}")

    pdf_paths = sorted(
        (p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )
    if not pdf_paths:
        raise FileNotFoundError(f"{pdf_dir} 內沒有任何 PDF 檔案")

    # 1. 先驗證全部檔名，若有任一不符合 4 位數代號規則即中止（SPEC 2.1）
    parsed_files: list[tuple[Path, str, str]] = []
    for pdf_path in pdf_paths:
        company, doc_type = parse_pdf_filename(pdf_path.name)
        parsed_files.append((pdf_path, company, doc_type))

    chunks: list[ChunkRecord] = []
    file_stats: list[FileIndexStats] = []
    warnings_list: list[str] = []
    next_chunk_id = 0

    # 2. 逐檔逐頁擷取、偵測掃描型 PDF、切塊
    for pdf_path, company, doc_type in parsed_files:
        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)
        total_chars = 0
        low_text_page_nums: list[int] = []
        file_chunk_count = 0

        for page_idx, page_obj in enumerate(reader.pages, start=1):
            text = normalize_page_text(page_obj.extract_text())
            char_len = len(text)
            total_chars += char_len
            if char_len < min_page_chars:
                low_text_page_nums.append(page_idx)
            if not text:
                continue

            page_chunks = split_text_recursive(
                text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for c_idx, c_text in enumerate(page_chunks, start=1):
                chunks.append(
                    ChunkRecord(
                        chunk_id=next_chunk_id,
                        company=company,
                        doc_type=doc_type,
                        page=page_idx,
                        source_file=pdf_path.name,
                        chunk_in_page=c_idx,
                        char_len=len(c_text),
                        text=c_text,
                    )
                )
                next_chunk_id += 1
                file_chunk_count += 1

        # 判斷是否為掃描型（無文字層）或部分低文字層 PDF
        if num_pages == 0 or len(low_text_page_nums) == num_pages or total_chars < 50:
            scan_status = "scanned_no_text"
            msg = (
                f"[警告] 偵測到疑似掃描型（無文字層）PDF：{pdf_path.name} "
                f"（共 {num_pages} 頁，僅擷取 {total_chars} 字元，低文字頁 {len(low_text_page_nums)} 頁）。"
                "此檔需先經 OCR 才能被檢索。"
            )
            warnings_list.append(msg)
            print(msg, file=sys.stderr)
        elif len(low_text_page_nums) >= max(1, int(num_pages * 0.5)):
            scan_status = "partial_low_text"
            msg = (
                f"[警告] PDF 過半頁面為低文字／疑似圖片頁：{pdf_path.name} "
                f"（低文字頁 {len(low_text_page_nums)}/{num_pages} 頁：{low_text_page_nums[:10]}）。"
            )
            warnings_list.append(msg)
            print(msg, file=sys.stderr)
        else:
            scan_status = "ok"

        file_stats.append(
            FileIndexStats(
                source_file=pdf_path.name,
                company=company,
                company_name=COMPANY_NAMES.get(company, company),
                doc_type=doc_type,
                pages=num_pages,
                total_chars=total_chars,
                low_text_pages=len(low_text_page_nums),
                low_text_page_numbers=low_text_page_nums,
                scan_status=scan_status,
                chunks=file_chunk_count,
            )
        )

    return chunks, file_stats, warnings_list


def encode_chunks_with_embedding_model(
    chunks: Sequence[ChunkRecord],
    *,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """使用 EmbeddingGemma（或指定多語言模型）編碼所有切塊並回傳 L2 正規化 float32 向量。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "找不到套件 `sentence-transformers`。請先執行 `pip install -r requirements-rag.txt` "
            "或於 Colab 執行建置。"
        ) from exc

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip()

    try:
        model = SentenceTransformer(model_name, token=hf_token or None)
    except Exception as exc:
        safe_msg = sanitize_secret(str(exc), hf_token)
        hint = ""
        if "401" in safe_msg or "403" in safe_msg or "gated" in safe_msg.lower():
            hint = (
                "\n提示：`google/embeddinggemma-300m` 為 Hugging Face 受限模型（gated repo），"
                "請先於 Hugging Face 頁面同意授權條款，並設定環境變數 `HF_TOKEN`（不可寫進程式碼）。"
            )
        raise RuntimeError(f"載入 Embedding 模型 `{model_name}` 失敗：{safe_msg}{hint}") from None

    texts = [c.text for c in chunks]
    print(f"開始使用 `{model_name}` 編碼 {len(texts)} 個切塊（batch_size={batch_size}）...", flush=True)

    # 優先使用 EmbeddingGemma 官方 document 編碼介面（若版本支援），否則回退標準 encode
    if hasattr(model, "encode_document"):
        emb = model.encode_document(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    elif hasattr(model, "prompts") and isinstance(model.prompts, dict) and "document" in model.prompts:
        emb = model.encode(
            texts,
            prompt_name="document",
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    else:
        emb = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    vectors = np.asarray(emb, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise RuntimeError(f"向量形狀異常：{vectors.shape}，預期 ({len(chunks)}, dim)")

    # 再次確保 L2 正規化，使 IndexFlatIP 等價於餘弦相似度
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    vectors = (vectors / norms).astype(np.float32)
    return vectors


def save_faiss_index_and_artifacts(
    vectors: np.ndarray,
    chunks: Sequence[ChunkRecord],
    metadata: dict[str, Any],
    *,
    index_dir: Path = DEFAULT_INDEX_DIR,
    create_zip: bool = True,
) -> dict[str, Path]:
    """將 FAISS 索引、chunks.jsonl 與 index_meta.json 存入 rag/index/，並視需要打包 zip。"""
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "找不到套件 `faiss`（faiss-cpu）。請先執行 `pip install -r requirements-rag.txt` "
            "或於 Colab 執行建置。"
        ) from exc

    index_dir.mkdir(parents=True, exist_ok=True)
    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    if index.ntotal != len(chunks):
        raise RuntimeError(f"FAISS 向量數 ({index.ntotal}) 與切塊數 ({len(chunks)}) 不一致")

    faiss_path = index_dir / "faiss.index"
    chunks_path = index_dir / "chunks.jsonl"
    meta_path = index_dir / "index_meta.json"

    # faiss.write_index 在 Windows 含非 ASCII 路徑時容易出錯，改用 serialize_index 透過 Python 寫檔
    serialized = faiss.serialize_index(index)
    tmp_faiss = faiss_path.with_name(f".{faiss_path.name}.tmp")
    with tmp_faiss.open("wb") as f:
        f.write(serialized.tobytes())
    os.replace(tmp_faiss, faiss_path)

    tmp_chunks = chunks_path.with_name(f".{chunks_path.name}.tmp")
    with tmp_chunks.open("w", encoding="utf-8", newline="\n") as f:
        for rec in chunks:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    os.replace(tmp_chunks, chunks_path)

    tmp_meta = meta_path.with_name(f".{meta_path.name}.tmp")
    with tmp_meta.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp_meta, meta_path)

    outputs: dict[str, Path] = {
        "faiss_index": faiss_path,
        "chunks_jsonl": chunks_path,
        "index_meta": meta_path,
    }

    if create_zip:
        zip_path = index_dir / ZIP_NAME
        tmp_zip = zip_path.with_name(f".{zip_path.name}.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(faiss_path, arcname="faiss.index")
            zf.write(chunks_path, arcname="chunks.jsonl")
            zf.write(meta_path, arcname="index_meta.json")
        os.replace(tmp_zip, zip_path)
        outputs["zip"] = zip_path

    return outputs


def build_company_summary(file_stats: Sequence[FileIndexStats]) -> list[dict[str, Any]]:
    by_co: dict[str, dict[str, Any]] = {}
    for st in file_stats:
        entry = by_co.setdefault(
            st.company,
            {
                "company": st.company,
                "company_name": st.company_name,
                "files": 0,
                "pages": 0,
                "chars": 0,
                "chunks": 0,
            },
        )
        entry["files"] += 1
        entry["pages"] += st.pages
        entry["chars"] += st.total_chars
        entry["chunks"] += st.chunks
    return [by_co[k] for k in sorted(by_co.keys())]


def render_r1_report_markdown(
    file_stats: Sequence[FileIndexStats],
    warnings_list: Sequence[str],
    *,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    vector_dim: int | None,
    faiss_built: bool,
    zip_created: bool,
) -> str:
    """產出 R1 索引統計與驗收報告（Markdown）。"""
    ts = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（台灣時間）")
    co_summary = build_company_summary(file_stats)
    total_pages = sum(s.pages for s in file_stats)
    total_chars = sum(s.total_chars for s in file_stats)
    total_chunks = sum(s.chunks for s in file_stats)

    status_str = (
        f"已完成向量化與 FAISS 建置（模型：`{model_name}`，維度：`{vector_dim}`，zip：{'已打包' if zip_created else '未打包'}）"
        if faiss_built
        else f"已完成 PDF 解析、檔名驗證、掃描偵測與切塊統計（`--inspect-only` 模式；FAISS 索引待安裝 `requirements-rag.txt` 與設定 `HF_TOKEN` 後執行建置）"
    )

    lines: list[str] = [
        "# R1 法說會 RAG 索引統計與驗收報告",
        "",
        f"- **產出時間**：{ts}",
        f"- **執行狀態**：{status_str}",
        f"- **切塊參數**：`chunk_size = {chunk_size}`、`chunk_overlap = {chunk_overlap}`（逐頁切塊保留精確頁碼）",
        f"- **Embedding 模型**：`{model_name}`（支援 100+ 語言含中英文跨語言檢索；若 R3 評估中文問英文資料效果不足，可切換 `BAAI/bge-m3` 或改用中英雙語查詢改寫）",
        f"- **總計**：**{len(file_stats)}** 份 PDF、**{total_pages}** 頁、**{total_chars:,}** 字元、**{total_chunks}** 個切塊",
        "",
        "## 1. 各公司文件統計",
        "",
        "| 公司代號 | 公司名稱 | PDF 份數 | 總頁數 | 總字元數 | 總切塊數 |",
        "| :---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for c in co_summary:
        lines.append(
            f"| `{c['company']}` | {c['company_name']} | {c['files']} | {c['pages']} | {c['chars']:,} | {c['chunks']} |"
        )

    lines.extend(
        [
            "",
            "## 2. 各 PDF 檔案頁數、切塊數與文字層檢查",
            "",
            "| 公司 | 文件類型 (`doc_type`) | 原始檔名 | 頁數 | 字元數 | 切塊數 | 掃描／文字層狀態 |",
            "| :---: | --- | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    status_label = {
        "ok": "正常（含文字層）",
        "partial_low_text": "警告：過半頁面低文字",
        "scanned_no_text": "警告：疑似掃描型（無文字層）",
    }
    for st in file_stats:
        lines.append(
            f"| `{st.company}` | {st.doc_type} | `{st.source_file}` | {st.pages} | "
            f"{st.total_chars:,} | {st.chunks} | {status_label.get(st.scan_status, st.scan_status)} |"
        )

    lines.extend(["", "## 3. 掃描型 PDF 偵測與異常警告", ""])
    if warnings_list:
        for w in warnings_list:
            lines.append(f"- {w}")
    else:
        lines.append("全部 PDF 皆具備完整文字層，未偵測到掃描型（無文字層）檔案。")

    lines.extend(
        [
            "",
            "## 4. 跨語言檢索備註（中英混合語料）",
            "",
            "- 本語料包含英文為主文件（`2330` 全數 5 份、`2454` 財報／新聞稿／逐字稿、`6669` 68 頁財報）與繁體中文／中英混合文件（`2454` 簡報、`3231` 財報 3 份、`6669` 6 頁財務摘要）。",
            "- 採用 `google/embeddinggemma-300m` 原生支援跨語言向量空間；後續於 R3 驗收題組將特別測驗「以中文問聯發科（2454）英文資料」，若檢索召回率不足，報告中將記錄並提出改善方案（例如查詢雙語擴充或改用 `BAAI/bge-m3`）。",
            "",
            "---",
            "",
            "*免責聲明：僅供課程作業，非投資建議。*",
            "",
        ]
    )
    return "\n".join(lines)


def print_console_stats(
    file_stats: Sequence[FileIndexStats],
    warnings_list: Sequence[str],
    *,
    faiss_built: bool,
    model_name: str,
    vector_dim: int | None,
) -> None:
    print("=" * 100)
    print("R1 法說會 PDF 建索引統計表")
    print("=" * 100)
    print(
        f"PDF 份數：{len(file_stats)} | 總頁數：{sum(s.pages for s in file_stats)} | "
        f"總切塊數：{sum(s.chunks for s in file_stats)} | "
        f"FAISS 狀態：{'已建置 (' + model_name + f', dim={vector_dim})' if faiss_built else 'inspect-only（僅檢查與切塊）'}"
    )
    print("-" * 100)
    print("公司 | 頁數 | 切塊數 | 文字層狀態 | 檔名")
    print("-" * 100)
    for st in file_stats:
        print(
            f"{st.company} | {st.pages:4d} | {st.chunks:6d} | {st.scan_status:16s} | {st.source_file}"
        )
    print("-" * 100)
    if warnings_list:
        print(f"警告數：{len(warnings_list)}")
        for w in warnings_list:
            print(" ", w)
    else:
        print("掃描型 PDF 偵測：0 件警告（全部檔案皆具文字層）。")
    print("=" * 100)
    print("免責聲明：僅供課程作業，非投資建議。")


def run_build_index(
    *,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    report_md_path: Path | None = DEFAULT_REPORT_MD,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_page_chars: int = DEFAULT_MIN_PAGE_CHARS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    create_zip: bool = True,
    inspect_only: bool = False,
) -> dict[str, Any]:
    """執行 R1 完整建索引流程（或 inspect-only 檢查流程）。"""
    chunks, file_stats, warnings_list = extract_and_chunk_pdfs(
        pdf_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_page_chars=min_page_chars,
    )

    if not chunks:
        raise RuntimeError("所有 PDF 均未能擷取出任何有效文字切塊，中止建置。")

    # 驗證每份具備文字層的 PDF 皆至少產生 1 筆切塊
    zero_chunk_non_scanned = [
        s.source_file for s in file_stats if s.chunks == 0 and s.scan_status == "ok"
    ]
    if zero_chunk_non_scanned:
        raise RuntimeError(f"以下正常 PDF 切塊數為 0：{zero_chunk_non_scanned}")

    vector_dim: int | None = None
    saved_paths: dict[str, Path] = {}
    faiss_built = False

    if not inspect_only:
        vectors = encode_chunks_with_embedding_model(
            chunks,
            model_name=model_name,
            batch_size=batch_size,
        )
        vector_dim = int(vectors.shape[1])
        built_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime(
            "%Y-%m-%d %H:%M（台灣時間）"
        )
        metadata = {
            "built_at": built_at,
            "embedding_model": model_name,
            "vector_dim": vector_dim,
            "metric": "cosine (IndexFlatIP on L2-normalized vectors)",
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "total_pdfs": len(file_stats),
            "total_pages": sum(s.pages for s in file_stats),
            "total_chunks": len(chunks),
            "companies": build_company_summary(file_stats),
            "files": [asdict(s) for s in file_stats],
            "warnings": list(warnings_list),
            "disclaimer": "僅供課程作業，非投資建議。",
        }
        saved_paths = save_faiss_index_and_artifacts(
            vectors,
            chunks,
            metadata,
            index_dir=index_dir,
            create_zip=create_zip,
        )
        faiss_built = True

    print_console_stats(
        file_stats,
        warnings_list,
        faiss_built=faiss_built,
        model_name=model_name,
        vector_dim=vector_dim,
    )

    if report_md_path is not None:
        md = render_r1_report_markdown(
            file_stats,
            warnings_list,
            model_name=model_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_dim=vector_dim,
            faiss_built=faiss_built,
            zip_created=bool(saved_paths.get("zip")),
        )
        report_md_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = report_md_path.with_name(f".{report_md_path.name}.tmp")
        with tmp_md.open("w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        os.replace(tmp_md, report_md_path)
        print(f"R1 統計報告已儲存：{report_md_path}")

    if saved_paths:
        for label, path in saved_paths.items():
            print(f"已產出 {label}：{path}")

    return {
        "total_pdfs": len(file_stats),
        "total_pages": sum(s.pages for s in file_stats),
        "total_chunks": len(chunks),
        "warnings": warnings_list,
        "faiss_built": faiss_built,
        "vector_dim": vector_dim,
        "saved_paths": {k: str(v) for k, v in saved_paths.items()},
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="模組二 R1：法說會 PDF 切塊、EmbeddingGemma 向量化與 FAISS 建索引。"
    )
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR, help="PDF 來源目錄（預設：rag/pdfs）")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="索引輸出目錄（預設：rag/index）")
    parser.add_argument(
        "--report-md",
        type=Path,
        default=DEFAULT_REPORT_MD,
        help="統計報告 Markdown 輸出路徑（預設：docs/r1_index_report.md）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"多語言 Embedding 模型名稱（預設：{DEFAULT_EMBEDDING_MODEL}）",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="切塊字元數上限（預設：1000）")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="切塊重疊字元數（預設：200）")
    parser.add_argument(
        "--min-page-chars",
        type=int,
        default=DEFAULT_MIN_PAGE_CHARS,
        help="單頁低文字層警告門檻字元數（預設：20）",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="向量編碼批次大小（預設：32）")
    parser.add_argument("--no-zip", action="store_true", help="不打包 rag_index.zip")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="僅執行檔名驗證、PDF 解析、掃描偵測與切塊統計，不呼叫 Embedding 模型與 FAISS",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_utf8()
    args = parse_args(argv)
    try:
        run_build_index(
            pdf_dir=args.pdf_dir,
            index_dir=args.index_dir,
            report_md_path=args.report_md,
            model_name=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            min_page_chars=args.min_page_chars,
            batch_size=args.batch_size,
            create_zip=not args.no_zip,
            inspect_only=args.inspect_only,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
