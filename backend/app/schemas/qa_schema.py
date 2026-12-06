from pydantic import BaseModel, Field, ConfigDict


class QARequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    context: str = Field(..., min_length=1, max_length=200_000)
    question: str = Field(..., min_length=1, max_length=2_000)


class QAResponse(BaseModel):
    question: str
    answer: str
    is_answerable: bool
    start_char: int | None = None
    end_char: int | None = None
    processing_time_ms: float
    model_name: str
    device: str


class DocumentQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2_000)
    # Empty / null means search in every uploaded document.
    document_ids: list[str] | None = None


class DocumentSource(BaseModel):
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    passage: str
    start_char: int | None = None
    end_char: int | None = None
    retrieval_score: float


class DocumentQuestionResponse(BaseModel):
    question: str
    answer: str
    is_answerable: bool
    source: DocumentSource | None = None
    processing_time_ms: float
    model_name: str
    device: str
    debug: dict | None = None
