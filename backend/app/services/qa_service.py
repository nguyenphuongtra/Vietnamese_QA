import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from app.core.config import (
    DEVICE,
    DOC_STRIDE,
    INFERENCE_BATCH_SIZE,
    MAX_ANSWER_LENGTH,
    MAX_LENGTH,
    MODEL_DIR,
    N_BEST_SIZE,
    load_saved_threshold,
)


class QAService:
    """
    Extractive QA inference.

    Important: decoding follows the supplied training notebook:
    - tokenize with overflow windows and stride;
    - only context tokens are eligible answer positions;
    - aggregate all windows for one input;
    - null_score is the minimum CLS(start) + CLS(end) over windows;
    - choose the best valid span across all windows;
    - predict no-answer when null_score - best_span_score > threshold.
    """

    def __init__(self) -> None:
        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(
                f"Không tìm thấy thư mục model: {MODEL_DIR}\n"
                "Hãy đặt xlmr_viquad_best_model ngang hàng với thư mục backend."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            use_fast=True,
        )
        if not self.tokenizer.is_fast:
            raise RuntimeError(
                "Checkpoint cần fast tokenizer để lấy offset_mapping."
            )

        self.model = AutoModelForQuestionAnswering.from_pretrained(
            str(MODEL_DIR)
        )
        self.model.to(DEVICE)
        self.model.eval()

        self.threshold = load_saved_threshold()
        self.model_name = "XLM-RoBERTa"
        print(f"[QA] Loaded model from: {MODEL_DIR}")
        print(f"[QA] Device: {DEVICE}")
        print(f"[QA] No-answer threshold: {self.threshold}")

    @torch.inference_mode()
    def predict(self, context: str, question: str) -> dict[str, Any]:
        started = time.perf_counter()

        encoded = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=MAX_LENGTH,
            stride=DOC_STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )

        feature_count = len(encoded["input_ids"])
        if feature_count == 0:
            raise RuntimeError("Tokenizer không tạo được input feature.")

        features: list[dict[str, list[int]]] = []
        feature_offsets: list[list[tuple[int, int]]] = []

        for feature_idx in range(feature_count):
            sequence_ids = encoded.sequence_ids(feature_idx)
            offsets = encoded["offset_mapping"][feature_idx]

            # Preserve offsets only for context tokens (sequence_id == 1).
            # Question, special tokens and padding are marked invalid.
            context_offsets: list[tuple[int, int]] = []
            for sequence_id, (char_start, char_end) in zip(sequence_ids, offsets):
                if sequence_id == 1 and char_end > char_start:
                    context_offsets.append((int(char_start), int(char_end)))
                else:
                    context_offsets.append((-1, -1))

            feature = {"input_ids": encoded["input_ids"][feature_idx],
                       "attention_mask": encoded["attention_mask"][feature_idx]}
            if "token_type_ids" in encoded:
                feature["token_type_ids"] = encoded["token_type_ids"][feature_idx]
            features.append(feature)
            feature_offsets.append(context_offsets)

        # Pad all overflow features, then run them in manageable batches.
        padded = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )
        padded = {key: value.to(DEVICE) for key, value in padded.items()}

        all_start_logits: list[np.ndarray] = []
        all_end_logits: list[np.ndarray] = []

        for batch_start in range(0, feature_count, INFERENCE_BATCH_SIZE):
            batch_end = batch_start + INFERENCE_BATCH_SIZE
            batch = {
                key: value[batch_start:batch_end]
                for key, value in padded.items()
            }
            outputs = self.model(**batch)

            all_start_logits.extend(
                outputs.start_logits.float().cpu().numpy()
            )
            all_end_logits.extend(
                outputs.end_logits.float().cpu().numpy()
            )

        # Decode all overflow windows into one source-level prediction.
        null_score = float("inf")
        best_span_score = -float("inf")
        best_char_start = -1
        best_char_end = -1
        best_start_logit = None
        best_end_logit = None

        for feature_idx in range(feature_count):
            start_logits = all_start_logits[feature_idx]
            end_logits = all_end_logits[feature_idx]
            offsets = feature_offsets[feature_idx]

            # XLM-R uses CLS at position 0. Notebook aggregates min over windows.
            null_score = min(
                null_score,
                float(start_logits[0] + end_logits[0]),
            )

            valid_positions = [
                idx for idx, (char_start, char_end) in enumerate(offsets)
                if char_start >= 0 and char_end > char_start
            ]
            if not valid_positions:
                continue

            valid_start_logits = np.full_like(start_logits, -np.inf)
            valid_end_logits = np.full_like(end_logits, -np.inf)
            valid_start_logits[valid_positions] = start_logits[valid_positions]
            valid_end_logits[valid_positions] = end_logits[valid_positions]

            k = min(N_BEST_SIZE, len(valid_positions))
            top_start_indices = np.argpartition(
                -valid_start_logits, k - 1
            )[:k]
            top_end_indices = np.argpartition(
                -valid_end_logits, k - 1
            )[:k]

            start_grid = top_start_indices[:, None]
            end_grid = top_end_indices[None, :]
            span_scores = (
                valid_start_logits[top_start_indices][:, None]
                + valid_end_logits[top_end_indices][None, :]
            )

            valid_spans = (
                (end_grid >= start_grid)
                & ((end_grid - start_grid + 1) <= MAX_ANSWER_LENGTH)
            )
            span_scores = np.where(valid_spans, span_scores, -np.inf)

            best_flat_index = int(np.argmax(span_scores))
            start_choice, end_choice = np.unravel_index(
                best_flat_index, span_scores.shape
            )
            candidate_score = float(span_scores[start_choice, end_choice])

            if candidate_score > best_span_score:
                token_start = int(top_start_indices[start_choice])
                token_end = int(top_end_indices[end_choice])
                best_span_score = candidate_score
                best_char_start = int(offsets[token_start][0])
                best_char_end = int(offsets[token_end][1])
                best_start_logit = float(start_logits[token_start])
                best_end_logit = float(end_logits[token_end])

        null_diff = (
            null_score - best_span_score
            if best_char_start >= 0 and best_char_end > best_char_start
            else None
        )

        if null_diff is None:
            is_answerable = False
            answer = ""
            start_char = None
            end_char = None
            answer_margin = None
        else:
            # Exact decision rule from the training notebook.
            is_answerable = bool(null_diff <= self.threshold)
            answer_margin = float(-null_diff)

            if is_answerable:
                answer = context[best_char_start:best_char_end]
                start_char = best_char_start
                end_char = best_char_end
            else:
                answer = ""
                start_char = None
                end_char = None

        elapsed_ms = (time.perf_counter() - started) * 1000

        return {
            "question": question,
            "answer": answer,
            "is_answerable": is_answerable,
            "start_char": start_char,
            "end_char": end_char,
            "processing_time_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
            "device": str(DEVICE),
            # Positive values indicate the best span beat the null score.
            # This is a logit margin, not a calibrated probability.
            "answer_margin": answer_margin,
            "null_score": null_score if null_diff is not None else None,
            "span_score": best_span_score if null_diff is not None else None,
            "start_logit": best_start_logit,
            "end_logit": best_end_logit,
        }


# Load the model once when the API process starts, not on every request.
qa_service = QAService()
