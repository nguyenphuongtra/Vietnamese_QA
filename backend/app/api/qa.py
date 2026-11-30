import logging
import re
import time
from math import log1p
from pathlib import Path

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
NUMERIC_ANSWER_QUESTION = re.compile(
    r"\b(bao nhiêu|giá trị|đơn giá|mức phí|chi phí|lệ phí|tiền phạt|giá)\b",
    flags=re.IGNORECASE,
)
NUMERIC_ANSWER = re.compile(
    r"\d|\b(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mười một|mười hai)\b",
    flags=re.IGNORECASE,
)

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


def _answer_matches_question_type(question: str, answer: str) -> bool:
    """Lightweight type check; it is a guardrail, not a semantic verifier."""
    if NUMERIC_ANSWER_QUESTION.search(question):
        return bool(NUMERIC_ANSWER.search(answer))
    return True


def _has_required_role_anchor(question: str, passage: str) -> bool:
    q_lower = question.casefold()
    p_lower = passage.casefold()
    asked_roles = [role for role in ROLE_ANCHORS if role in q_lower]
    return all(role in p_lower for role in asked_roles)


def _is_explicitly_missing(question: str, passage: str) -> bool:
    q_words = set(re.findall(r"[\w]+", question.casefold(), flags=re.UNICODE))
    p_lower = passage.casefold()
    if not any(marker in p_lower for marker in NEGATIVE_EVIDENCE):
        return False

    # Require some topic overlap with the passage so unrelated statements
    # like "không chia sẻ tài khoản" do not suppress an unrelated answer.
    p_words = set(re.findall(r"[\w]+", p_lower, flags=re.UNICODE))
    topic_words = q_words - {
        "là", "có", "được", "một", "cho", "từ", "và", "hoặc", "các",
        "những", "này", "đó", "trong", "tại", "bao", "nhiêu", "về",
        "của", "khi", "nếu", "thì", "sau", "trước", "đến", "để", "với",
        "theo", "trên", "dưới", "mh", "uni",
    }
    return len(topic_words & p_words) >= 2


def _no_answer_response(question: str, started: float, source=None) -> DocumentQuestionResponse:
    return DocumentQuestionResponse(
        question=question,
        answer="",
        is_answerable=False,
        source=source,
        processing_time_ms=round((time.perf_counter() - started) * 1000, 2),
        model_name="XLM-RoBERTa",
        device=str(DEVICE),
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
        return _no_answer_response(request.question, started)

    accepted: list[tuple[float, dict, dict]] = []
    diagnostic_source = None

    # Evaluate every retrieved passage instead of stopping at the first
    # passage the QA model labels as answerable.
    for candidate in candidates:
        passage = candidate["text"]

        # For ordinary multiword questions, require at least two exact
        # content-phrase matches. This reduces false retrieval caused by
        # generic words such as "giá", "tin", "một" or "sinh viên".
        query_word_count = len(document_service._tokenize(request.question))
        if query_word_count >= 4 and candidate.get("phrase_hits", 0) < 2:
            continue

        if not _has_required_role_anchor(request.question, passage):
            continue

        if _is_explicitly_missing(request.question, passage):
            if diagnostic_source is None:
                diagnostic_source = candidate
            continue

        prediction = qa_service.predict(passage, request.question)

        if not prediction["is_answerable"]:
            if diagnostic_source is None:
                diagnostic_source = candidate
            continue

        answer = prediction.get("answer", "").strip()
        if not answer or not _answer_matches_question_type(request.question, answer):
            if diagnostic_source is None:
                diagnostic_source = candidate
            continue

        # The QA logit margin is not a calibrated probability. Use it only to
        # rank candidate passages, with modest support from retrieval evidence.
        margin = float(prediction.get("answer_margin") or 0.0)
        rank_score = (
            margin
            + 0.20 * log1p(max(0.0, candidate["retrieval_score"]))
            + 0.35 * candidate.get("phrase_hits", 0)
            + 0.10 * candidate.get("query_coverage", 0.0)
        )
        accepted.append((rank_score, candidate, prediction))

    if not accepted:
        source = None
        if diagnostic_source is not None:
            source = DocumentSource(
                document_id=diagnostic_source["document_id"],
                filename=diagnostic_source["filename"],
                page_number=diagnostic_source["page_number"],
                chunk_index=diagnostic_source["chunk_index"],
                passage=diagnostic_source["text"],
                start_char=None,
                end_char=None,
                retrieval_score=round(diagnostic_source["retrieval_score"], 4),
            )
        return _no_answer_response(request.question, started, source)

    accepted.sort(key=lambda item: item[0], reverse=True)
    _, selected, selected_prediction = accepted[0]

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
    )
