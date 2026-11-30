import json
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


# Common Vietnamese function words and generic organization tokens. These are
# omitted from retrieval scoring, but remain untouched in the stored source text.
RETRIEVAL_STOPWORDS = set("""
    a á à ạ ả ã â ấ ầ ẩ ẫ ậ ă ắ ằ ẳ ẵ ặ e é è ẹ ẻ ẽ ê ế ề ể ễ ệ
    i í ì ị ỉ ĩ o ó ò ọ ỏ õ ô ố ồ ổ ỗ ộ ơ ớ ờ ở ỡ ợ u ú ù ụ ủ ũ ư ứ ừ ử ữ ự
    y ý ỳ ỵ ỷ ỹ
    là có được một cho từ và hoặc các những này đó trong tại bao nhiêu bao về
    của khi nếu thì sau trước đến để với theo trên dưới từng như nào mấy gì ai
    đã đang sẽ cần phải nên rất cũng còn mà vào do hơn hết mỗi một số
    mh uni
""".split())


class DocumentService:
    """Persistent local document store with a small BM25 + phrase retrieval index."""

    def __init__(self) -> None:
        self.upload_dir = UPLOAD_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.upload_dir / "documents.json"
        self._lock = RLock()
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self._load_existing_documents()

    @staticmethod
    def _safe_extension(filename: str) -> str:
        return Path(filename or "").suffix.lower()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        raw_tokens = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
        return [token for token in raw_tokens if token not in RETRIEVAL_STOPWORDS]

    @classmethod
    def _index_tokens(cls, text: str) -> list[str]:
        """Index both meaningful unigrams and adjacent meaningful-token bigrams."""
        words = cls._tokenize(text)
        bigrams = [f"__bi__{left}_{right}" for left, right in zip(words, words[1:])]
        return words + bigrams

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
    def _split_text(text: str) -> list[tuple[str, int, int]]:
        """Split text into overlapping character chunks and retain offsets."""
        text = text.strip()
        if not text:
            return []

        chunks: list[tuple[str, int, int]] = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + CHUNK_SIZE, text_len)
            if end < text_len:
                boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
                if boundary > start:
                    end = boundary

            raw_piece = text[start:end]
            piece = raw_piece.strip()
            if piece:
                leading = len(raw_piece) - len(raw_piece.lstrip())
                actual_start = start + leading
                actual_end = actual_start + len(piece)
                chunks.append((piece, actual_start, actual_end))

            if end >= text_len:
                break
            start = max(start + 1, end - CHUNK_OVERLAP)

        return chunks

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
                page_text = page.extract_text() or ""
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
            return [(None, "\n".join(parts))]

        if extension == ".txt":
            raw = file_path.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError("Không đọc được TXT. Hãy lưu file ở định dạng UTF-8.") from exc
            return [(None, text)]

        raise ValueError("Định dạng file không được hỗ trợ.")

    def _make_chunks(
        self,
        document: dict[str, Any],
        pages: list[tuple[int | None, str]],
    ) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        chunk_index = 0
        for page_number, page_text in pages:
            for chunk_text, start_char, end_char in self._split_text(page_text):
                output.append({
                    "document_id": document["document_id"],
                    "filename": document["filename"],
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "start_char": start_char,
                    "end_char": end_char,
                    "tokens": self._index_tokens(chunk_text),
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
        query_words = self._tokenize(question)
        if not query_words:
            return []

        query_bigrams = [
            f"__bi__{left}_{right}"
            for left, right in zip(query_words, query_words[1:])
        ]
        query_tokens = query_words + query_bigrams

        with self._lock:
            candidates = [
                chunk for chunk in self.chunks
                if document_ids is None or chunk["document_id"] in document_ids
            ]
            if not candidates:
                return []

            corpus = [chunk["tokens"] for chunk in candidates]
            scores = self._bm25_scores(corpus, query_tokens)
            query_word_set = set(query_words)
            query_bigram_set = set(query_bigrams)

            results: list[dict[str, Any]] = []
            for chunk, score in zip(candidates, scores):
                if score <= 0:
                    continue

                chunk_tokens = set(chunk["tokens"])
                chunk_words = {
                    token for token in chunk_tokens
                    if not token.startswith("__bi__")
                }
                matched_words = query_word_set & chunk_words
                matched_bigrams = query_bigram_set & chunk_tokens
                coverage = len(matched_words) / max(1, len(query_word_set))

                # Reject lexical coincidences for multiword questions. A query
                # such as "suất ăn trưa tại căn tin" should not retrieve a
                # dormitory fee merely because it contains "tần suất" and prices.
                if len(query_words) >= 4 and len(query_bigrams) >= 2 and not matched_bigrams:
                    continue

                item = dict(chunk)
                item["retrieval_score"] = float(score)
                item["query_coverage"] = round(coverage, 4)
                item["matched_terms"] = sorted(matched_words)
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
            return results[:top_k]


document_service = DocumentService()
