import json
import unicodedata
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from math import log
from pathlib import Path
from threading import RLock
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.core.config import (
    ALLOWED_EXTENSIONS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_SIZE,
    RETRIEVAL_TOP_K,
    UPLOAD_DIR,
)
try:
    from app.core.config import HYBRID_CANDIDATE_POOL
except ImportError:
    HYBRID_CANDIDATE_POOL = 20

try:
    from app.services.retrieval_service import (
        cross_encoder_reranker,
        dense_embedder,
        reciprocal_rank_fusion,
    )
except Exception:
    dense_embedder = None
    cross_encoder_reranker = None
    reciprocal_rank_fusion = None


# Common Vietnamese function words omitted from retrieval scoring,
# while remaining untouched in the stored source text.
RETRIEVAL_STOPWORDS = set("""
    a á à ạ ả ã â ấ ầ ẩ ẫ ậ ă ắ ằ ẳ ẵ ặ e é è ẹ ẻ ẽ ê ế ề ể ễ ệ
    i í ì ị ỉ ĩ o ó ò ọ ỏ õ ô ố ồ ổ ỗ ộ ơ ớ ờ ở ỡ ợ u ú ù ụ ủ ũ ư ứ ừ ử ữ ự
    y ý ỳ ỵ ỷ ỹ
    là có được một cho từ và hoặc các những này đó trong tại bao nhiêu bao về
    của khi nếu thì sau trước đến để với theo trên dưới từng như nào mấy gì ai
    đã đang sẽ cần phải nên rất cũng còn mà vào do hơn hết mỗi một số
""".split())

# Patterns for cleaning boilerplate and detecting semantic structure in documents.
_DOC_TITLE_RE = re.compile(r"^\s*TÀI LIỆU TRI THỨC\s*:\s*(.+?)\s*$", flags=re.IGNORECASE)
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:Quy tắc sử dụng\s*:|[*=\-_]{5,}\s*$)",
    flags=re.IGNORECASE,
)
_PAGE_MARKER_RE = re.compile(
    r"^\s*={3,}\s*NGUỒN\s*:\s*(.+?)\s*={3,}\s*$",
    flags=re.IGNORECASE,
)
_PDF_PAGE_NUM_RE = re.compile(r"TRANG\s+PDF\s+(\d+)", flags=re.IGNORECASE)
_RAW_SOURCE_MARKER_RE = re.compile(
    r"^\s*VĂN BẢN NGUỒN ĐẦY ĐỦ THEO TRANG\s*:?\s*$",
    flags=re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"[IVXLCDM]+\.\s+\S.{2,120}"                    # I. GIỚI THIỆU...
    r"|\d+(?:\.\d+)+\.?\s+\S.{2,120}"                # 1.1. ..., 3.2.1. ...
    r"|Điều\s+\d+\.?\s*\S.{0,120}"                   # Điều 10. ...
    r"|\d+\.\s+[A-ZÀ-Ỹ][A-ZÀ-Ỹ0-9\s,\-–/()&]{3,100}" # 1. CÁC KHOA VÀ TRUNG TÂM...
    r")$"
)
_COLON_HEADING_RE = re.compile(
    r"^[A-ZÀ-Ỹ][A-ZÀ-Ỹ0-9\s,\-–/()&]{3,90}(?:\s*\([^)]+\))*\s*:?\s*$"
)
_SUB_TOPIC_HEADING_RE = re.compile(
    r"^(?:Sứ mạng|Tầm nhìn|Triết lý giáo dục|Mục tiêu giáo dục|Khoa\s+[^:]{2,60})\s*:?\s*$"
)
_NUMBERED_ITEM_RE = re.compile(r"^\d+\.\s+\S.{2,80}:\s+")


class DocumentService:
    """Persistent local document store with a small BM25 + phrase retrieval index."""

    def __init__(self) -> None:
        self.upload_dir = UPLOAD_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.upload_dir / "documents.json"
        self._lock = RLock()
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self._embedder = dense_embedder
        self._reranker = cross_encoder_reranker
        self._load_existing_documents()

    @staticmethod
    def _safe_extension(filename: str) -> str:
        return Path(filename or "").suffix.lower()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalized = unicodedata.normalize("NFC", text).casefold()
        raw_tokens = re.findall(r"[\w]+", normalized, flags=re.UNICODE)
        return [token for token in raw_tokens if token not in RETRIEVAL_STOPWORDS]

    @classmethod
    def _index_tokens(cls, text: str) -> list[str]:
        """Index both meaningful unigrams and adjacent meaningful-token bigrams."""
        words = cls._tokenize(text)
        bigrams = [f"__bi__{left}_{right}" for left, right in zip(words, words[1:])]
        return words + bigrams

    @classmethod
    def _normalize_query(cls, question: str) -> tuple[list[str], set[str]]:
        """Add narrowly scoped Vietnamese domain aliases while preserving originals."""
        words = cls._tokenize(question)
        aliases = {
            "đổi ngành": ("chuyển", "ngành"),
            "chuyển ngành": ("đổi", "ngành"),
            "kéo dài": ("tối", "đa", "thời", "gian", "đào", "tạo"),
            "tối đa": ("kéo", "dài", "chương", "trình"),
            "xem lại": ("phúc", "khảo"),
            "phúc khảo": ("xem", "lại", "bài", "thi"),
            "kết quả rèn luyện": ("điểm", "rèn", "luyện"),
            "điểm rèn luyện": ("kết", "quả", "rèn", "luyện"),
            "giấy tờ nhập học": ("giấy", "báo", "trúng", "tuyển"),
            "giấy báo trúng tuyển": ("hồ", "sơ", "nhập", "học"),
            "sv": ("sinh", "viên"),
            "sinh viên": ("sv",),
            "bhyt": ("bảo", "hiểm", "y", "tế"),
            "bảo hiểm y tế": ("bhyt",),
            "bhtt": ("bảo", "hiểm", "thân", "thể"),
            "bảo hiểm thân thể": ("bhtt",),
            "đhđa": ("đại", "học", "đông", "á"),
            "tiền học": ("học", "phí"),
            "đóng tiền học": ("nộp", "học", "phí", "chuyển", "khoản"),
            "đóng học phí": ("nộp", "học", "phí", "chuyển", "khoản", "tài", "khoản"),
            "nộp học phí": ("chuyển", "khoản", "tài", "khoản"),
            "phòng đào tạo": ("qlđt", "ctsv", "phòng", "đào", "tạo"),
            "cvht": ("cố", "vấn", "học", "tập"),
            "gvk": ("giáo", "vụ", "khoa"),
        }
        normalized = unicodedata.normalize("NFC", question).casefold()
        expanded = set(words)
        for phrase, replacements in aliases.items():
            if phrase in normalized:
                expanded.update(token for token in replacements if token not in RETRIEVAL_STOPWORDS)
        # Adjacent bigrams from the original wording remain useful exact evidence.
        phrases = {f"__bi__{a}_{b}" for a, b in zip(words, words[1:])}
        return words, expanded | phrases

    @staticmethod
    def _content_similarity(left: dict[str, Any], right: dict[str, Any]) -> float:
        """Token Jaccard over content words; repeated boilerplate alone is weak evidence."""
        left_tokens = {t for t in left["tokens"] if not t.startswith("__bi__")}
        right_tokens = {t for t in right["tokens"] if not t.startswith("__bi__")}
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)

    @staticmethod
    def _bm25_scores(corpus: list[list[str]], query_tokens: list[str]) -> list[float]:
        total_docs = len(corpus)
        if total_docs == 0:
            return []

        token_counts = [Counter(tokens) for tokens in corpus]
        doc_lengths = [len(tokens) for tokens in corpus]
        average_length = sum(doc_lengths) / total_docs or 1.0
        document_frequency: Counter[str] = Counter()
        for tokens in corpus:
            document_frequency.update(set(tokens))

        k1, b = 1.5, 0.75
        scores: list[float] = []
        for counts, doc_length in zip(token_counts, doc_lengths):
            score = 0.0
            for term in query_tokens:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                df = document_frequency.get(term, 0)
                idf = log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (
                    1.0 - b + b * doc_length / average_length
                )
                score += idf * frequency * (k1 + 1.0) / denominator
            scores.append(score)
        return scores

    @staticmethod
    def _is_section_heading(line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 140:
            return False
        if _SECTION_HEADING_RE.match(stripped):
            return True
        if _SUB_TOPIC_HEADING_RE.match(stripped):
            return True
        if _COLON_HEADING_RE.match(stripped):
            # Evaluate uppercase ratio on the main title before any parenthetical note
            # such as "(PDF trang 32-33, trang in 31-32)".
            main_title = stripped.split("(", 1)[0].strip()
            alpha = [ch for ch in main_title if ch.isalpha()]
            if len(alpha) >= 4 and sum(ch.isupper() for ch in alpha) / len(alpha) >= 0.75:
                return True
        return False

    @staticmethod
    def _extract_doc_title(text: str, filename: str) -> str:
        for line in text.splitlines()[:10]:
            match = _DOC_TITLE_RE.match(line)
            if match:
                return match.group(1).strip()
        stem = Path(filename or "").stem
        cleaned = re.sub(r"^\d+_", "", stem).replace("_", " ").strip()
        return cleaned or filename

    @classmethod
    def _split_structured_text(
        cls,
        text: str,
        doc_title: str,
        default_page_number: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Clean boilerplate, split along semantic section/page boundaries, inject
        parent document/section headers into every chunk, and tag raw-PDF
        duplicate sections when a normalized summary precedes them.
        """
        text = unicodedata.normalize("NFC", text).strip()
        if not text:
            return []

        raw_lines = text.splitlines()
        cleaned_lines: list[str] = []
        for line in raw_lines:
            if _BOILERPLATE_LINE_RE.match(line):
                continue
            if _DOC_TITLE_RE.match(line):
                continue
            cleaned_lines.append(line)

        # Detect whether this file has a normalized summary before raw PDF pages.
        first_page_marker_idx = next(
            (idx for idx, line in enumerate(cleaned_lines)
             if _PAGE_MARKER_RE.match(line) or _RAW_SOURCE_MARKER_RE.match(line)),
            None,
        )
        has_normalized_prefix = False
        if first_page_marker_idx is not None:
            prefix_body = [
                ln.strip() for ln in cleaned_lines[:first_page_marker_idx]
                if ln.strip()
                and not ln.strip().startswith(("Nguồn:", "Phạm vi áp dụng", "Phạm vi nội dung"))
            ]
            if len("\n".join(prefix_body)) >= 250:
                has_normalized_prefix = True

        # Group lines into semantic units: (section, page_number, page_label, is_raw_duplicate, lines).
        units: list[dict[str, Any]] = []
        current_section: str | None = None
        current_page_number: int | None = default_page_number
        current_page_label: str | None = None
        in_raw_source = False
        current_lines: list[str] = []

        def flush_unit() -> None:
            nonlocal current_lines
            body = "\n".join(current_lines).strip()
            current_lines = []
            if not body:
                return
            units.append({
                "section": current_section,
                "page_number": current_page_number,
                "page_label": current_page_label,
                "is_raw_duplicate": has_normalized_prefix and in_raw_source,
                "body": body,
            })

        for line in cleaned_lines:
            stripped = line.strip()
            if not stripped:
                if current_lines and current_lines[-1] != "":
                    current_lines.append("")
                continue

            if _RAW_SOURCE_MARKER_RE.match(stripped):
                flush_unit()
                in_raw_source = True
                current_section = None
                continue

            page_match = _PAGE_MARKER_RE.match(stripped)
            if page_match:
                flush_unit()
                if has_normalized_prefix:
                    in_raw_source = True
                current_page_label = page_match.group(1).strip()
                pdf_num_match = _PDF_PAGE_NUM_RE.search(current_page_label)
                if pdf_num_match and default_page_number is None:
                    current_page_number = int(pdf_num_match.group(1))
                continue

            if cls._is_section_heading(stripped):
                flush_unit()
                current_section = stripped.rstrip(":").strip()
                current_lines.append(stripped)
                continue

            # Keep numbered procedure/item definitions intact as atomic blocks when
            # the current buffer is already substantial.
            if _NUMBERED_ITEM_RE.match(stripped) and sum(len(x) + 1 for x in current_lines) >= CHUNK_SIZE // 2:
                flush_unit()

            current_lines.append(stripped)

        flush_unit()

        # Pack small adjacent units that share the same section/source flag, and
        # split oversized units while injecting parent context headers.
        packed: list[dict[str, Any]] = []
        for unit in units:
            if (
                packed
                and packed[-1]["section"] == unit["section"]
                and packed[-1]["is_raw_duplicate"] == unit["is_raw_duplicate"]
                and len(packed[-1]["body"]) + len(unit["body"]) + 2 <= CHUNK_SIZE - 160
            ):
                packed[-1]["body"] = f"{packed[-1]['body']}\n\n{unit['body']}"
            else:
                packed.append(dict(unit))

        chunks: list[dict[str, Any]] = []
        for unit in packed:
            header_parts = [f"Tài liệu: {doc_title}"] if doc_title else []
            if unit["section"]:
                header_parts.append(f"Mục: {unit['section']}")
            if unit["page_label"]:
                header_parts.append(unit["page_label"])
            header_prefix = f"[{' | '.join(header_parts)}]\n" if header_parts else ""
            max_body_len = max(400, CHUNK_SIZE - len(header_prefix))

            body = unit["body"]
            if len(body) <= max_body_len:
                sub_pieces = [(body, 0, len(body))]
            else:
                sub_pieces = cls._split_text_with_limit(body, max_body_len)

            for piece, start_char, end_char in sub_pieces:
                full_chunk_text = f"{header_prefix}{piece}" if header_prefix else piece
                chunks.append({
                    "text": full_chunk_text,
                    "section": unit["section"],
                    "page_number": unit["page_number"],
                    "is_raw_duplicate": unit["is_raw_duplicate"],
                    "start_char": start_char,
                    "end_char": end_char,
                })

        return chunks

    @staticmethod
    def _split_text_with_limit(text: str, max_size: int) -> list[tuple[str, int, int]]:
        """Split a long block at paragraph/sentence/line boundaries up to max_size."""
        text = unicodedata.normalize("NFC", text).strip()
        if not text:
            return []

        chunks: list[tuple[str, int, int]] = []
        start = 0
        text_len = len(text)
        overlap = min(CHUNK_OVERLAP, max_size // 3)
        while start < text_len:
            end = min(start + max_size, text_len)
            if end < text_len:
                floor = start + max_size // 2
                boundary_candidates = [
                    text.rfind("\n\n", floor, end),
                    text.rfind("\n", floor, end),
                    text.rfind(". ", floor, end),
                    text.rfind("; ", floor, end),
                    text.rfind(" ", floor, end),
                ]
                boundary = max(boundary_candidates)
                if boundary > start:
                    end = boundary + (2 if text[boundary:boundary + 2] in {"\n\n", ". ", "; "} else 1)

            raw_piece = text[start:end]
            piece = raw_piece.strip()
            if piece:
                leading = len(raw_piece) - len(raw_piece.lstrip())
                actual_start = start + leading
                actual_end = actual_start + len(piece)
                chunks.append((piece, actual_start, actual_end))

            if end >= text_len:
                break
            next_start = max(start + 1, end - overlap)
            # Snap overlap start forward to a word/line boundary so chunks never begin mid-word.
            if next_start < text_len and not text[next_start - 1].isspace():
                ws = text.find(" ", next_start, end)
                nl = text.find("\n", next_start, end)
                candidates = [p for p in (ws, nl) if p != -1]
                if candidates:
                    next_start = min(candidates) + 1
            start = next_start

        return chunks

    @classmethod
    def _split_text(cls, text: str) -> list[tuple[str, int, int]]:
        """Split at paragraph/sentence/line boundaries when possible; retain offsets."""
        return cls._split_text_with_limit(text, CHUNK_SIZE)

    @staticmethod
    def _extract_pages(file_path: Path, extension: str) -> list[tuple[int | None, str]]:
        """Return (page_number, text); TXT/DOCX do not provide reliable page layout."""
        if extension == ".pdf":
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise ValueError("PDF được mã hóa bằng mật khẩu, chưa thể đọc.") from exc
            pages: list[tuple[int | None, str]] = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = unicodedata.normalize("NFC", page.extract_text() or "")
                if page_text.strip():
                    pages.append((page_number, page_text))
            return pages

        if extension == ".docx":
            doc = DocxDocument(str(file_path))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            return [(None, unicodedata.normalize("NFC", "\n".join(parts)))]

        if extension == ".txt":
            raw = file_path.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError("Không đọc được TXT. Hãy lưu file ở định dạng UTF-8.") from exc
            return [(None, unicodedata.normalize("NFC", text))]

        raise ValueError("Định dạng file không được hỗ trợ.")

    def _make_chunks(
        self,
        document: dict[str, Any],
        pages: list[tuple[int | None, str]],
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        chunk_index = 0
        first_text = pages[0][1] if pages else ""
        doc_title = self._extract_doc_title(first_text, document.get("filename", ""))
        for page_number, page_text in pages:
            for item in self._split_structured_text(
                page_text,
                doc_title=doc_title,
                default_page_number=page_number,
            ):
                output.append({
                    "document_id": document["document_id"],
                    "filename": document["filename"],
                    "page_number": item["page_number"],
                    "chunk_index": chunk_index,
                    "chunk_id": f"{document['document_id']}:{chunk_index}",
                    "section": item["section"],
                    "is_raw_duplicate": item["is_raw_duplicate"],
                    "text": item["text"],
                    "start_char": item["start_char"],
                    "end_char": item["end_char"],
                    "tokens": self._index_tokens(item["text"]),
                })
                chunk_index += 1
        return output

    def _persist_metadata(self) -> None:
        temp_path = self.metadata_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(list(self.documents.values()), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_path.replace(self.metadata_path)

    def _rebuild_index(self) -> None:
        self.chunks = []
        valid_documents: dict[str, dict[str, Any]] = {}
        if not self.metadata_path.exists():
            self.documents = {}
            return

        try:
            saved = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = []

        for document in saved:
            stored_path = self.upload_dir / document.get("stored_name", "")
            if not stored_path.is_file():
                continue
            try:
                pages = self._extract_pages(stored_path, document["extension"])
                chunks = self._make_chunks(document, pages)
                if not chunks:
                    continue
                document["chunk_count"] = len(chunks)
                self.chunks.extend(chunks)
                valid_documents[document["document_id"]] = document
            except Exception as exc:
                print(f"[Documents] Skipping {stored_path.name}: {exc}")

        self.documents = valid_documents

    def _load_existing_documents(self) -> None:
        with self._lock:
            self._rebuild_index()
            self._persist_metadata()
        print(
            f"[Documents] Indexed {len(self.documents)} documents, "
            f"{len(self.chunks)} chunks"
        )

    def add_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        extension = self._safe_extension(filename)
        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError("Chỉ hỗ trợ file PDF, DOCX và TXT.")
        if not content:
            raise ValueError("File tải lên đang trống.")
        if len(content) > MAX_UPLOAD_SIZE:
            raise ValueError("File vượt quá giới hạn 20 MB.")

        document_id = str(uuid.uuid4())
        stored_name = f"{document_id}{extension}"
        stored_path = self.upload_dir / stored_name
        stored_path.write_bytes(content)

        try:
            pages = self._extract_pages(stored_path, extension)
            full_text = "\n".join(text for _, text in pages).strip()
            if len(full_text) < 10:
                raise ValueError(
                    "Không trích xuất được văn bản. Nếu đây là PDF scan/ảnh, cần OCR trước khi hỏi đáp."
                )

            document = {
                "document_id": document_id,
                "filename": Path(filename).name,
                "stored_name": stored_name,
                "extension": extension,
                "size_bytes": len(content),
                "char_count": len(full_text),
                "page_count": len(pages) if extension == ".pdf" else None,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            chunks = self._make_chunks(document, pages)
            if not chunks:
                raise ValueError("Tài liệu không có nội dung văn bản để lập chỉ mục.")
            document["chunk_count"] = len(chunks)

            with self._lock:
                self.documents[document_id] = document
                self.chunks.extend(chunks)
                self._persist_metadata()

            return document
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(
                self.documents.values(),
                key=lambda item: item.get("uploaded_at", ""),
                reverse=True,
            )

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            document = self.documents.pop(document_id, None)
            if not document:
                return False
            (self.upload_dir / document["stored_name"]).unlink(missing_ok=True)
            self.chunks = [
                chunk for chunk in self.chunks
                if chunk["document_id"] != document_id
            ]
            self._persist_metadata()
            return True

    def search(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> list[dict[str, Any]]:
        query_words, expanded_query_tokens = self._normalize_query(question)
        if not query_words:
            return []

        query_bigrams = [token for token in expanded_query_tokens if token.startswith("__bi__")]
        query_tokens = list(query_words) + [
            token for token in expanded_query_tokens
            if token not in query_words and not token.startswith("__bi__")
        ] + query_bigrams

        with self._lock:
            candidates = [
                chunk for chunk in self.chunks
                if document_ids is None or chunk["document_id"] in document_ids
            ]
            if not candidates:
                return []

            corpus = [chunk["tokens"] for chunk in candidates]
            bm25_scores = self._bm25_scores(corpus, query_tokens)
            query_word_set = set(query_words)
            query_bigram_set = set(query_bigrams)

            # Optional Phase 2: Dense semantic similarity + Reciprocal Rank Fusion (RRF).
            embedder = getattr(self, "_embedder", None)
            dense_scores: list[float] | None = None
            if embedder is not None and reciprocal_rank_fusion is not None and embedder.available:
                passage_vecs = embedder.encode_passages([chunk["text"] for chunk in candidates])
                query_vec = embedder.encode_query(question)
                if passage_vecs is not None and query_vec is not None:
                    dense_scores = (passage_vecs @ query_vec).tolist()

            if dense_scores is not None and reciprocal_rank_fusion is not None:
                rrf_scores = reciprocal_rank_fusion(bm25_scores, dense_scores)
                base_scores = rrf_scores
            else:
                rrf_scores = None
                base_scores = bm25_scores

            results: list[dict[str, Any]] = []
            for idx, (chunk, score) in enumerate(zip(candidates, base_scores)):
                bm25_val = float(bm25_scores[idx])
                dense_val = float(dense_scores[idx]) if dense_scores is not None else None
                if dense_val is None:
                    if bm25_val <= 0:
                        continue
                else:
                    # Keep lexical hits or strong semantic matches.
                    if bm25_val <= 0 and dense_val < 0.45:
                        continue

                chunk_tokens = set(chunk["tokens"])
                chunk_words = {
                    token for token in chunk_tokens
                    if not token.startswith("__bi__")
                }
                matched_words = query_word_set & chunk_words
                matched_bigrams = query_bigram_set & chunk_tokens
                coverage = len(matched_words) / max(1, len(query_word_set))

                item = dict(chunk)
                # Slightly deprioritize raw-PDF duplicate sections when a document
                # already provides a cleaned/normalized summary section at the top.
                priority_weight = 0.85 if chunk.get("is_raw_duplicate") else 1.0
                item["bm25_score"] = round(bm25_val, 4)
                item["dense_score"] = round(dense_val, 4) if dense_val is not None else None
                item["rrf_score"] = round(float(rrf_scores[idx]), 6) if rrf_scores is not None else None
                item["reranker_score"] = None
                item["retrieval_score"] = float(score) * priority_weight
                item["query_coverage"] = round(coverage, 4)
                item["matched_terms"] = sorted(matched_words)
                item["matched_expanded_terms"] = sorted(
                    (set(query_tokens) - query_word_set) & chunk_words
                )
                item["matched_phrases"] = sorted(
                    token.removeprefix("__bi__").replace("_", " ")
                    for token in matched_bigrams
                )
                item["phrase_hits"] = len(matched_bigrams)
                results.append(item)

            results.sort(
                key=lambda item: (
                    item["retrieval_score"],
                    item["phrase_hits"],
                    item["query_coverage"],
                ),
                reverse=True,
            )

            # Deduplicate by actual text similarity, keeping the higher ranked chunk.
            reranker = getattr(self, "_reranker", None)
            use_reranker = reranker is not None and reranker.available
            pool_limit = max(top_k, HYBRID_CANDIDATE_POOL) if use_reranker else top_k

            deduplicated: list[dict[str, Any]] = []
            for item in results:
                duplicate = any(
                    item["document_id"] == old["document_id"]
                    and self._content_similarity(item, old) >= 0.90
                    for old in deduplicated
                )
                if duplicate:
                    continue
                deduplicated.append(item)
                if len(deduplicated) >= pool_limit:
                    break

            # Optional Phase 2: Cross-Encoder Reranking over the hybrid candidate pool.
            if use_reranker and deduplicated:
                # Expand domain acronyms in the reranker query so multilingual
                # cross-encoders understand abbreviations like BHYT / BHTT / SV.
                rerank_query = question
                q_cf = question.casefold()
                acronym_hints = [
                    ("bhyt", "bảo hiểm y tế"),
                    ("bhtt", "bảo hiểm thân thể"),
                    ("qlđt", "phòng đào tạo"),
                    ("cvht", "cố vấn học tập"),
                    ("gvk", "giáo vụ khoa"),
                ]
                hints = [full for abbr, full in acronym_hints if re.search(rf"\b{abbr}\b", q_cf) and full not in q_cf]
                if hints:
                    rerank_query = f"{question} ({', '.join(hints)})"

                rerank_scores = reranker.score_pairs(
                    rerank_query,
                    [item["text"] for item in deduplicated],
                )
                if rerank_scores and len(rerank_scores) == len(deduplicated):
                    max_hybrid = max(item["retrieval_score"] for item in deduplicated) or 1.0
                    for item, rr_score in zip(deduplicated, rerank_scores):
                        priority_weight = 0.85 if item.get("is_raw_duplicate") else 1.0
                        norm_hybrid = item["retrieval_score"] / max_hybrid
                        cov_bonus = 0.10 * float(item.get("query_coverage", 0.0))
                        item["reranker_score"] = round(float(rr_score), 4)
                        item["retrieval_score"] = float(
                            (0.55 * float(rr_score) + 0.45 * norm_hybrid + cov_bonus) * priority_weight
                        )
                    deduplicated.sort(
                        key=lambda item: (
                            item["retrieval_score"],
                            item["reranker_score"] or 0.0,
                            item["phrase_hits"],
                            item["query_coverage"],
                        ),
                        reverse=True,
                    )

            return deduplicated[:top_k]


document_service = DocumentService()
