import logging
import math
import os
import re
import time

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import DEVICE, MAX_UPLOAD_SIZE
from app.schemas.qa_schema import (
    DocumentQuestionRequest,
    DocumentQuestionResponse,
    DocumentSource,
    QARequest,
    QAResponse,
)
from app.services.document_service import document_service
from app.services.qa_service import qa_service

router = APIRouter(prefix="/api", tags=["Question Answering"])


# Questions that request a money/quantity value should not accept a prose span
# such as "được xét theo từng học kỳ" as the answer.
# Note: avoid bare "giá" so phrases like "đánh giá học phần" are not misclassified.
NUMERIC_ANSWER_QUESTION = re.compile(
    r"\b(bao nhiêu|giá trị|đơn giá|mức giá|giá tiền|mức phí|chi phí|lệ phí|tiền phạt|mức đóng|mức vay|lãi suất)\b",
    flags=re.IGNORECASE,
)
NUMERIC_ANSWER = re.compile(
    r"\d|\b(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mười một|mười hai)\b",
    flags=re.IGNORECASE,
)

# Split sentences without breaking on decimals (2.0), account numbers (113.002.889.366),
# URLs (my.uda.edu.vn), or numbered headings (1.1.2.).
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<!\b[A-ZĐ])\.(?=\s+(?:[A-ZÀ-Ỹ0-9\-–•]))|[!?](?=\s+)")

# When a question asks for a specific role/name, the retrieved passage must
# mention that role. Matching only the institution name is not sufficient.
ROLE_ANCHORS = (
    "hiệu trưởng",
    "phó hiệu trưởng",
    "trưởng khoa",
    "trưởng bộ môn",
    "giám đốc",
    "phó giám đốc",
    "người phụ trách",
)

NEGATIVE_EVIDENCE = (
    "không đề cập",
    "không quy định",
    "không nêu",
    "không có thông tin",
    "không được nêu",
    "chưa có thông tin",
)


def _split_sentences_with_spans(passage: str) -> list[tuple[int, int, str]]:
    """Split passage into (start, end, text) sentences while keeping decimals/URLs intact."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in passage.splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        stripped = line.strip()
        if not stripped:
            continue
        cursor = 0
        for match in _SENTENCE_SPLIT_RE.finditer(line):
            seg_end = match.end()
            seg = line[cursor:seg_end].strip()
            if seg:
                spans.append((line_start + cursor, line_start + seg_end, seg))
            cursor = seg_end
        tail = line[cursor:].strip()
        if tail:
            spans.append((line_start + cursor, line_start + len(line), tail))
    return spans


def _locate_answer_sentence_index(
    passage: str,
    answer: str,
    start_char: int | None = None,
) -> tuple[list[tuple[int, int, str]], int]:
    sentences = _split_sentences_with_spans(passage)
    if not sentences:
        return [], -1

    ans_pos = start_char if isinstance(start_char, int) and start_char >= 0 else passage.casefold().find(answer.casefold())
    if ans_pos < 0:
        return sentences, -1

    for idx, (s_start, s_end, _) in enumerate(sentences):
        if s_start <= ans_pos < s_end:
            return sentences, idx
    # Fallback: match by substring if exact offset fell on whitespace boundary.
    ans_cf = answer.casefold()
    for idx, (_, _, text) in enumerate(sentences):
        if ans_cf in text.casefold():
            return sentences, idx
    return sentences, -1


def _answer_matches_question_type(question: str, answer: str) -> bool:
    """Require a numeric answer to be grounded near the requested topic."""
    if NUMERIC_ANSWER_QUESTION.search(question):
        return bool(NUMERIC_ANSWER.search(answer))
    return True


def _answer_has_local_topic_evidence(
    question: str,
    passage: str,
    answer: str,
    start_char: int | None = None,
) -> bool:
    """
    Require the local evidence window (injected header + preceding sentence +
    answer sentence) to share at least one content/expanded term with the question.
    """
    sentences, ans_idx = _locate_answer_sentence_index(passage, answer, start_char)
    if ans_idx < 0:
        return False

    window_parts = [sentences[ans_idx][2]]
    if ans_idx > 0:
        window_parts.append(sentences[ans_idx - 1][2])
    # Include the injected section/document header line when present at the top.
    if sentences[0][2].startswith("[") and ans_idx > 0:
        window_parts.append(sentences[0][2])

    local_window = "\n".join(window_parts)
    question_terms, expanded_terms = document_service._normalize_query(question)
    question_set = set(question_terms) | {
        term for term in expanded_terms if not term.startswith("__bi__")
    }
    evidence_terms = set(document_service._tokenize(local_window))
    return bool(question_set & evidence_terms)


def _has_required_role_anchor(question: str, passage: str) -> bool:
    q_lower = question.casefold()
    p_lower = passage.casefold()
    asked_roles = [role for role in ROLE_ANCHORS if role in q_lower]
    return all(role in p_lower for role in asked_roles)


def _is_explicitly_missing(
    question: str,
    passage: str,
    answer: str | None = None,
    start_char: int | None = None,
) -> bool:
    """
    Check at sentence level (for the sentence containing the predicted answer)
    whether the document explicitly states that the requested information is missing.
    """
    target_text = passage
    if answer:
        sentences, ans_idx = _locate_answer_sentence_index(passage, answer, start_char)
        if ans_idx >= 0:
            target_text = sentences[ans_idx][2]

    t_lower = target_text.casefold()
    if not any(marker in t_lower for marker in NEGATIVE_EVIDENCE):
        return False

    q_words = set(re.findall(r"[\w]+", question.casefold(), flags=re.UNICODE))
    t_words = set(re.findall(r"[\w]+", t_lower, flags=re.UNICODE))
    topic_words = q_words - {
        "là", "có", "được", "một", "cho", "từ", "và", "hoặc", "các",
        "những", "này", "đó", "trong", "tại", "bao", "nhiêu", "về",
        "của", "khi", "nếu", "thì", "sau", "trước", "đến", "để", "với",
        "theo", "trên", "dưới",
    }
    return len(topic_words & t_words) >= 2


def _rank_eligible_candidates(eligible: list[dict]) -> None:
    """
    Rank eligible candidates by combining normalized retrieval relevance with
    the QA model's answer_margin so a strongly grounded answer beats a weak
    guess on a slightly higher-BM25 chunk.
    """
    if not eligible:
        return

    max_ret = max(float(row["_candidate"]["retrieval_score"]) for row in eligible) or 1.0
    max_margin = max(max(0.0, float(row.get("answer_margin") or 0.0)) for row in eligible)

    for row in eligible:
        ret_score = float(row["_candidate"]["retrieval_score"]) / max_ret
        margin = max(0.0, float(row.get("answer_margin") or 0.0))
        rel_margin = (margin / max_margin) if max_margin > 0 else 0.0
        # Smooth absolute confidence from logit margin (0 -> 0.50, 5 -> 0.88, 10 -> 0.98).
        abs_margin = 1.0 / (1.0 + math.exp(-margin / 2.5))
        qa_score = 0.5 * rel_margin + 0.5 * abs_margin
        coverage_bonus = 0.05 * float(row["_candidate"].get("query_coverage", 0.0))
        # When a cross-encoder reranker scored the candidates, retrieval_score is
        # a high-precision semantic signal; give it balanced weight alongside QA margin.
        if row["_candidate"].get("reranker_score") is not None:
            combined = 0.55 * qa_score + 0.45 * ret_score + coverage_bonus
        else:
            combined = 0.65 * qa_score + 0.35 * ret_score + coverage_bonus
        row["combined_score"] = round(combined, 4)

    eligible.sort(
        key=lambda row: (
            row["combined_score"],
            float(row.get("answer_margin") or 0.0),
            row["_candidate"]["retrieval_score"],
            row["_candidate"]["phrase_hits"],
        ),
        reverse=True,
    )


def _no_answer_response(question: str, started: float, source=None) -> DocumentQuestionResponse:
    return DocumentQuestionResponse(
        question=question,
        answer="",
        is_answerable=False,
        source=None if isinstance(source, dict) else source,
        processing_time_ms=round((time.perf_counter() - started) * 1000, 2),
        model_name="XLM-RoBERTa",
        device=str(DEVICE),
        debug=source if isinstance(source, dict) else None,
    )


@router.post("/qa/predict", response_model=QAResponse)
def predict_with_context(request: QARequest) -> QAResponse:
    """Legacy endpoint: ask a question when the caller already has context."""
    try:
        return QAResponse(**qa_service.predict(request.context, request.question))
    except Exception as exc:
        logging.exception("Direct QA inference failed")
        raise HTTPException(status_code=500, detail="Không thể xử lý câu hỏi.") from exc


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read(MAX_UPLOAD_SIZE + 1)
        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(status_code=413, detail="File vượt quá giới hạn 20 MB.")
        document = document_service.add_upload(file.filename or "uploaded_file", content)
        return {"message": "Upload và lập chỉ mục tài liệu thành công.", "document": document}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Document upload failed")
        raise HTTPException(status_code=500, detail="Không thể đọc tài liệu. Hãy kiểm tra định dạng file.") from exc
    finally:
        await file.close()


@router.get("/documents")
def get_documents():
    return {"documents": document_service.list_documents()}


@router.delete("/documents/{document_id}")
def delete_document(document_id: str):
    deleted = document_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return {"message": "Đã xóa tài liệu và các đoạn lập chỉ mục."}


@router.post("/qa/ask", response_model=DocumentQuestionResponse)
def ask_from_documents(request: DocumentQuestionRequest) -> DocumentQuestionResponse:
    started = time.perf_counter()
    documents = document_service.list_documents()

    if not documents:
        raise HTTPException(status_code=400, detail="Bạn chưa upload tài liệu nào.")

    if request.document_ids:
        known_ids = {doc["document_id"] for doc in documents}
        unknown_ids = set(request.document_ids) - known_ids
        if unknown_ids:
            raise HTTPException(status_code=404, detail="Danh sách có tài liệu không tồn tại.")

    candidates = document_service.search(request.question, request.document_ids)
    if not candidates:
        # No retrieval evidence -> do not ask the QA model to invent a span.
        debug = _debug_payload(
            request.question, [], None, None,
            reason="no_retrieval_candidates",
        )
        return _no_answer_response(request.question, started, debug)

    evaluated: list[dict] = []

    # Evaluate every retrieved passage instead of stopping at the first
    # passage the QA model labels as answerable.
    for candidate in candidates:
        passage = candidate["text"]
        row = {
            "document_id": candidate["document_id"], "filename": candidate["filename"],
            "chunk_id": candidate["chunk_id"], "retrieval_score": candidate["retrieval_score"],
            "bm25_score": candidate.get("bm25_score"),
            "dense_score": candidate.get("dense_score"),
            "rrf_score": candidate.get("rrf_score"),
            "reranker_score": candidate.get("reranker_score"),
            "matched_terms": candidate["matched_terms"],
            "matched_phrases": candidate["matched_phrases"],
            "predicted_answer": "", "answer_margin": None, "null_score": None,
            "decision": "rejected", "rejection_reason": None,
        }

        if not _has_required_role_anchor(request.question, passage):
            row["rejection_reason"] = "required_role_not_in_passage"
            evaluated.append(row)
            continue

        prediction = qa_service.predict(passage, request.question)

        row.update({"predicted_answer": prediction.get("answer", ""),
                    "answer_margin": prediction.get("answer_margin"),
                    "null_score": prediction.get("null_score")})
        if not prediction["is_answerable"]:
            row["rejection_reason"] = "model_no_answer"
            evaluated.append(row)
            continue

        answer = prediction.get("answer", "").strip()
        start_char = prediction.get("start_char")
        # Never accept an answer extracted solely from the injected [Tài liệu: ...] header line.
        if passage.startswith("[") and isinstance(start_char, int):
            header_end = passage.find("\n")
            if header_end > 0 and start_char < header_end:
                row["rejection_reason"] = "answer_extracted_from_metadata_header"
                evaluated.append(row)
                continue
        if _is_explicitly_missing(request.question, passage, answer, start_char):
            row["rejection_reason"] = "answer_sentence_explicitly_says_information_missing"
            evaluated.append(row)
            continue
        if not answer or not _answer_matches_question_type(request.question, answer):
            row["rejection_reason"] = "answer_type_or_value_not_supported"
            evaluated.append(row)
            continue
        if not _answer_has_local_topic_evidence(request.question, passage, answer, start_char):
            row["rejection_reason"] = "answer_sentence_lacks_question_topic_evidence"
            evaluated.append(row)
            continue
        row["decision"] = "eligible"
        row["rejection_reason"] = None
        row["_candidate"] = candidate
        row["_prediction"] = prediction
        evaluated.append(row)

    # Combine normalized retrieval relevance with the QA model's answer_margin.
    eligible = [row for row in evaluated if row["decision"] == "eligible"]
    _rank_eligible_candidates(eligible)
    selected_row = eligible[0] if eligible else None
    if selected_row is None:
        debug = _debug_payload(request.question, evaluated, None, None)
        return _no_answer_response(request.question, started, debug)

    selected = selected_row["_candidate"]
    selected_prediction = selected_row["_prediction"]
    selected_row["decision"] = "selected"
    selected_row["rejection_reason"] = "highest_combined_retrieval_and_qa_score"
    for row in eligible[1:]:
        row["decision"] = "rejected"
        row["rejection_reason"] = "lower_combined_score_than_selected_candidate"

    source = DocumentSource(
        document_id=selected["document_id"],
        filename=selected["filename"],
        page_number=selected["page_number"],
        chunk_index=selected["chunk_index"],
        passage=selected["text"],
        start_char=selected_prediction["start_char"],
        end_char=selected_prediction["end_char"],
        retrieval_score=round(selected["retrieval_score"], 4),
    )

    return DocumentQuestionResponse(
        question=request.question,
        answer=selected_prediction["answer"],
        is_answerable=True,
        source=source,
        processing_time_ms=round((time.perf_counter() - started) * 1000, 2),
        model_name=selected_prediction["model_name"],
        device=selected_prediction["device"],
        debug=_debug_payload(request.question, evaluated, selected_prediction, selected),
    )


def _debug_payload(question, candidates, prediction, selected, reason=None):
    """Return detailed trace only when explicitly enabled for local development."""
    if os.getenv("QA_DEBUG", "").casefold() not in {"1", "true", "yes"}:
        return None
    return {
        "question": question,
        "retrieved": [{k: v for k, v in c.items() if not k.startswith("_")}
                      for c in candidates],
        "selected_chunk_id": selected.get("chunk_id") if selected else None,
        "prediction": prediction,
        "reason": reason,
    }


@router.post("/qa/debug", include_in_schema=False)
def debug_ask(request: DocumentQuestionRequest) -> DocumentQuestionResponse:
    """Development-only detailed response; disabled unless QA_DEBUG is enabled."""
    if os.getenv("QA_DEBUG", "").casefold() not in {"1", "true", "yes"}:
        raise HTTPException(status_code=404, detail="Not found")
    return ask_from_documents(request)
