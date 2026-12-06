from pathlib import Path
import json
import os
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "xlmr_viquad_best_model"
UPLOAD_DIR = PROJECT_ROOT / "uploads"

MAX_LENGTH = 512
DOC_STRIDE = 128
N_BEST_SIZE = 20
MAX_ANSWER_LENGTH = 256
NO_ANSWER_THRESHOLD = 0.0
INFERENCE_BATCH_SIZE = 4

# Document ingestion / retrieval settings
MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB per file
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
CHUNK_SIZE = 1200       # characters; conservative for a 512-token QA input
CHUNK_OVERLAP = 200
RETRIEVAL_TOP_K = 10

# Phase 2: Hybrid Search (BM25 + Dense Embedding + RRF) & Cross-Encoder Reranker
ENABLE_DENSE_RETRIEVAL = os.getenv("ENABLE_DENSE_RETRIEVAL", "true").casefold() not in {"0", "false", "no"}
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "true").casefold() not in {"0", "false", "no"}
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
EMBEDDING_MAX_LENGTH = 512
EMBEDDING_BATCH_SIZE = 16
RERANKER_MAX_LENGTH = 512
RERANKER_BATCH_SIZE = 8
HYBRID_CANDIDATE_POOL = 20
RRF_K = 60
BM25_RRF_WEIGHT = 1.0
DENSE_RRF_WEIGHT = 1.0
EMBEDDING_CACHE_DIR = UPLOAD_DIR / ".embedding_cache"

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def load_saved_threshold() -> float:
    """Load the training-time threshold when best_info.json was exported."""
    info_path = MODEL_DIR / "best_info.json"
    if not info_path.exists():
        return NO_ANSWER_THRESHOLD
    try:
        with info_path.open("r", encoding="utf-8") as file:
            info = json.load(file)
        return float(info.get("threshold", NO_ANSWER_THRESHOLD))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return NO_ANSWER_THRESHOLD
