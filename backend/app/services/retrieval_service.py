import hashlib
import json
import logging
import math
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np

from app.core.config import (
    BM25_RRF_WEIGHT,
    DENSE_RRF_WEIGHT,
    DEVICE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_MODEL_NAME,
    ENABLE_DENSE_RETRIEVAL,
    ENABLE_RERANKER,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
    RRF_K,
)

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    bm25_scores: list[float],
    dense_scores: list[float] | None = None,
    *,
    k: int = RRF_K,
    bm25_weight: float = BM25_RRF_WEIGHT,
    dense_weight: float = DENSE_RRF_WEIGHT,
) -> list[float]:
    """
    Fuse BM25 and dense similarity lists using Reciprocal Rank Fusion (RRF).
    Only items with positive BM25 score receive a BM25 RRF contribution; all
    items with positive dense similarity receive a dense RRF contribution.
    """
    n = len(bm25_scores)
    if n == 0:
        return []

    fused = [0.0] * n

    bm25_ranked = [
        idx for idx, score in sorted(enumerate(bm25_scores), key=lambda pair: pair[1], reverse=True)
        if score > 0
    ]
    for rank, idx in enumerate(bm25_ranked, start=1):
        fused[idx] += bm25_weight / (k + rank)

    if dense_scores is not None and len(dense_scores) == n:
        dense_ranked = [
            idx for idx, score in sorted(enumerate(dense_scores), key=lambda pair: pair[1], reverse=True)
            if score > 0
        ]
        for rank, idx in enumerate(dense_ranked, start=1):
            fused[idx] += dense_weight / (k + rank)

    return fused


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


class DenseEmbedder:
    """
    Multilingual/Vietnamese dense text embedder using transformers AutoModel
    with mean pooling, L2 normalization, and on-disk vector caching.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        enabled: bool = ENABLE_DENSE_RETRIEVAL,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self.cache_dir = cache_dir
        self._lock = RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_attempted = False
        self._available = False
        self._memory_cache: dict[str, np.ndarray] = {}
        self._cache_loaded = False

    def _model_slug(self) -> str:
        return hashlib.sha1(self.model_name.encode("utf-8")).hexdigest()[:12]

    def _cache_paths(self) -> tuple[Path, Path]:
        slug = self._model_slug()
        return (
            self.cache_dir / f"keys_{slug}.json",
            self.cache_dir / f"vecs_{slug}.npy",
        )

    def _text_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\n{text}".encode("utf-8")).hexdigest()

    def _load_disk_cache(self) -> None:
        if self._cache_loaded:
            return
        self._cache_loaded = True
        keys_path, vecs_path = self._cache_paths()
        if not (keys_path.is_file() and vecs_path.is_file()):
            return
        try:
            keys = json.loads(keys_path.read_text(encoding="utf-8"))
            vecs = np.load(str(vecs_path))
            if isinstance(keys, list) and len(keys) == len(vecs):
                self._memory_cache = {
                    key: vecs[idx].astype(np.float32)
                    for idx, key in enumerate(keys)
                }
        except Exception as exc:
            logger.warning("Failed to load embedding cache: %s", exc)

    def _save_disk_cache(self) -> None:
        if not self._memory_cache:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            keys_path, vecs_path = self._cache_paths()
            keys = list(self._memory_cache.keys())
            matrix = np.vstack([self._memory_cache[k] for k in keys]).astype(np.float32)
            keys_path.write_text(json.dumps(keys), encoding="utf-8")
            np.save(str(vecs_path), matrix)
        except Exception as exc:
            logger.warning("Failed to persist embedding cache: %s", exc)

    def _ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._load_attempted:
                return self._available
            self._load_attempted = True
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)
                self._model.to(DEVICE)
                self._model.eval()
                self._available = True
                self._load_disk_cache()
                print(f"[Retrieval] Loaded dense embedder: {self.model_name} on {DEVICE}")
            except Exception as exc:
                self._available = False
                logger.warning(
                    "Dense embedder (%s) unavailable; falling back to BM25-only. Reason: %s",
                    self.model_name,
                    exc,
                )
            return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def _format_text(self, text: str, *, is_query: bool) -> str:
        # E5 models expect "query: " / "passage: " prefixes for optimal retrieval.
        if "e5" in self.model_name.casefold():
            prefix = "query: " if is_query else "passage: "
            return f"{prefix}{text}"
        return text

    def _encode_uncached(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        import torch

        formatted = [self._format_text(t, is_query=is_query) for t in texts]
        vectors: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(formatted), EMBEDDING_BATCH_SIZE):
                batch = formatted[start:start + EMBEDDING_BATCH_SIZE]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=EMBEDDING_MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                token_embeddings = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = torch.sum(token_embeddings * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(normalized.float().cpu().numpy())
        return np.vstack(vectors).astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray | None:
        if not texts or not self._ensure_loaded():
            return None
        with self._lock:
            self._load_disk_cache()
            keys = [self._text_key(t) for t in texts]
            missing_indices = [i for i, k in enumerate(keys) if k not in self._memory_cache]
            if missing_indices:
                missing_texts = [texts[i] for i in missing_indices]
                new_vecs = self._encode_uncached(missing_texts, is_query=False)
                for idx, vec in zip(missing_indices, new_vecs):
                    self._memory_cache[keys[idx]] = vec
                self._save_disk_cache()
            return np.vstack([self._memory_cache[k] for k in keys]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray | None:
        if not query.strip() or not self._ensure_loaded():
            return None
        with self._lock:
            vecs = self._encode_uncached([query], is_query=True)
            return vecs[0]


class CrossEncoderReranker:
    """
    Cross-Encoder reranker using transformers AutoModelForSequenceClassification.
    Scores (query, passage) pairs jointly for high-precision ranking.
    """

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        enabled: bool = ENABLE_RERANKER,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._lock = RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_attempted = False
        self._available = False

    def _ensure_loaded(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._load_attempted:
                return self._available
            self._load_attempted = True
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                self._model.to(DEVICE)
                self._model.eval()
                self._available = True
                print(f"[Retrieval] Loaded cross-encoder reranker: {self.model_name} on {DEVICE}")
            except Exception as exc:
                self._available = False
                logger.warning(
                    "Cross-encoder reranker (%s) unavailable; skipping rerank step. Reason: %s",
                    self.model_name,
                    exc,
                )
            return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def score_pairs(self, query: str, passages: list[str]) -> list[float] | None:
        """Return sigmoid-normalized relevance scores in (0, 1) for each passage."""
        if not passages or not self._ensure_loaded():
            return None
        import torch

        raw_scores: list[float] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(passages), RERANKER_BATCH_SIZE):
                batch_passages = passages[start:start + RERANKER_BATCH_SIZE]
                encoded = self._tokenizer(
                    [query] * len(batch_passages),
                    batch_passages,
                    padding=True,
                    truncation=True,
                    max_length=RERANKER_MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
                logits = self._model(**encoded).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_logits = logits.squeeze(-1).float().cpu().tolist()
                elif logits.ndim == 2 and logits.shape[1] >= 2:
                    # Standard 2-class relevance head: class 1 is relevant.
                    batch_logits = logits[:, 1].float().cpu().tolist()
                else:
                    batch_logits = logits.reshape(-1).float().cpu().tolist()
                if isinstance(batch_logits, float):
                    batch_logits = [batch_logits]
                raw_scores.extend(_sigmoid(float(s)) for s in batch_logits)
        return raw_scores


dense_embedder = DenseEmbedder()
cross_encoder_reranker = CrossEncoderReranker()
