from pathlib import Path
import json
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
RETRIEVAL_TOP_K = 5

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
