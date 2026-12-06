"""Focused retrieval regression tests; standard-library unittest only."""
import sys
import types
import unittest
from pathlib import Path
from threading import RLock


# The local test environment may omit optional API/parser packages. These tests
# exercise pure retrieval code and provide import stubs for unrelated modules.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
config = types.ModuleType("app.core.config")
config.ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}
config.CHUNK_OVERLAP = 200
config.CHUNK_SIZE = 1200
config.MAX_UPLOAD_SIZE = 20 * 1024 * 1024
config.RETRIEVAL_TOP_K = 5
config.UPLOAD_DIR = Path("/tmp/qa-test-uploads")
config.DEVICE = "cpu"
config.ENABLE_DENSE_RETRIEVAL = False
config.ENABLE_RERANKER = False
config.EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
config.RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
config.EMBEDDING_MAX_LENGTH = 512
config.EMBEDDING_BATCH_SIZE = 16
config.RERANKER_MAX_LENGTH = 512
config.RERANKER_BATCH_SIZE = 8
config.HYBRID_CANDIDATE_POOL = 20
config.RRF_K = 60
config.BM25_RRF_WEIGHT = 1.0
config.DENSE_RRF_WEIGHT = 1.0
config.EMBEDDING_CACHE_DIR = Path("/tmp/qa-test-uploads/.embedding_cache")
sys.modules["app.core.config"] = config

docx = types.ModuleType("docx")
docx.Document = lambda *_args, **_kwargs: None
sys.modules.setdefault("docx", docx)
pypdf = types.ModuleType("pypdf")
pypdf.PdfReader = lambda *_args, **_kwargs: None
sys.modules.setdefault("pypdf", pypdf)

from app.services.document_service import DocumentService  # noqa: E402


class RetrievalRegressionTests(unittest.TestCase):
    def make_service(self, texts):
        service = DocumentService.__new__(DocumentService)
        service._lock = RLock()
        service.chunks = []
        for idx, (text, doc_id) in enumerate(texts):
            service.chunks.append({
                "document_id": doc_id, "filename": f"{doc_id}.txt",
                "page_number": None, "chunk_index": idx,
                "chunk_id": f"{doc_id}:{idx}", "text": text,
                "tokens": service._index_tokens(text),
            })
        return service

    def test_adjacent_distinct_chunks_are_both_kept(self):
        service = self.make_service([
            ("Phúc khảo trong 15 ngày kể từ ngày công bố điểm thi.", "d1"),
            ("Sinh viên phải học lại học phần nếu nhận điểm F.", "d1"),
        ])
        results = service.search("sinh viên học lại điểm", top_k=5)
        self.assertEqual(len(results), 2)

    def test_duplicate_content_keeps_higher_retrieval_result(self):
        service = self.make_service([
            ("Sinh viên được phúc khảo trong 15 ngày kể từ công bố điểm.", "d1"),
            ("Sinh viên được phúc khảo trong 15 ngày kể từ công bố điểm.", "d1"),
        ])
        results = service.search("phúc khảo 15 ngày", top_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_index"], 0)

    def test_synonym_expansion_finds_policy_wording(self):
        service = self.make_service([
            ("Đơn phúc khảo nộp trong thời hạn quy định sau khi công bố điểm thi.", "d1"),
        ])
        results = service.search("xin xem lại bài thi", top_k=5)
        self.assertTrue(results)
        self.assertIn("phúc", results[0]["matched_expanded_terms"])

    def test_structured_chunking_strips_boilerplate_and_injects_headers(self):
        raw = (
            "TÀI LIỆU TRI THỨC: Học phí và bảo hiểm\n\n"
            "Quy tắc sử dụng: Nếu dữ liệu không thấy trong tài liệu, hãy trả lời rằng sổ tay không cung cấp thông tin.\n\n"
            "TÀI KHOẢN NỘP HỌC PHÍ:\n"
            "- Vietinbank số tài khoản 113.002.889.366.\n"
        )
        chunks = DocumentService._split_structured_text(raw, doc_title="Học phí và bảo hiểm")
        self.assertTrue(chunks)
        joined = "\n".join(c["text"] for c in chunks)
        self.assertNotIn("Quy tắc sử dụng", joined)
        self.assertIn("[Tài liệu: Học phí và bảo hiểm | Mục: TÀI KHOẢN NỘP HỌC PHÍ]", chunks[0]["text"])
        self.assertEqual(chunks[0]["section"], "TÀI KHOẢN NỘP HỌC PHÍ")

    def test_normalized_section_prioritized_over_raw_duplicate(self):
        normalized_body = (
            "THÔNG TIN HỌC PHÍ ĐƯỢC CHUẨN HÓA\n"
            + "- Tài khoản Vietinbank nộp học phí: 113.002.889.366. Người hưởng thụ Trường Đại học Đông Á.\n" * 4
            + "\nVĂN BẢN NGUỒN ĐẦY ĐỦ THEO TRANG:\n"
            + "===== NGUỒN: TRANG PDF 32 | TRANG IN 31 =====\n"
            + "Tài khoản Vietinbank nộp học phí: 113.002.889.366. Người hưởng thụ Trường Đại học Đông Á.\n"
        )
        service = DocumentService.__new__(DocumentService)
        service._lock = RLock()
        doc = {"document_id": "d1", "filename": "hoc_phi.txt"}
        service.chunks = service._make_chunks(doc, [(None, normalized_body)])
        results = service.search("số tài khoản Vietinbank nộp học phí", top_k=5)
        self.assertTrue(results)
        self.assertFalse(results[0]["is_raw_duplicate"])

    def test_hybrid_rrf_and_reranker_promote_semantic_match(self):
        import numpy as np

        class FakeEmbedder:
            available = True

            def encode_passages(self, texts):
                # Second passage is semantically closest to query even with 0 keyword overlap.
                return np.array([[0.1, 0.9], [0.99, 0.01]], dtype=np.float32)

            def encode_query(self, _query):
                return np.array([1.0, 0.0], dtype=np.float32)

        class FakeReranker:
            available = True

            def score_pairs(self, _query, passages):
                return [0.95 if "853.875" in p else 0.10 for p in passages]

        service = self.make_service([
            ("Bảo hiểm thân thể 15 tháng đóng 120.000 đồng.", "d1"),
            ("Mức đóng 15 tháng là 853.875 đồng cho thẻ y tế.", "d1"),
        ])
        service._embedder = FakeEmbedder()
        service._reranker = FakeReranker()
        results = service.search("BHYT 15 tháng đóng bao nhiêu?", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIn("853.875", results[0]["text"])
        self.assertIsNotNone(results[0]["dense_score"])
        self.assertIsNotNone(results[0]["reranker_score"])


if __name__ == "__main__":
    unittest.main()
