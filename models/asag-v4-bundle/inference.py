"""Inference for the selected ASAG V4 model."""
from __future__ import annotations
import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
import html
import json
import math
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

def clean_text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Text must be a string, not a missing value.")
    value = html.unescape(html.unescape(value))
    value = re.sub(r"<[^>]+>", " ", value)
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()

def pair_texts(frame):
    left, right = [], []
    for row in frame.itertuples(index=False):
        question = clean_text(row.question)
        reference = clean_text(row.instructor_answer)
        student = clean_text(row.student_answer)
        left.append(f"Question: {question}\nReference answer: {reference}")
        right.append(f"Student answer: {student}")
    return left, right

class CrossEncoderScorer:
    def __init__(self, model_path, device="cpu", max_length=384):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path)
        ).to(device).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Checkpoint harus memiliki satu output regresi ASAG.")

    def predict(self, frame, batch_size=16):
        import torch

        left, right = pair_texts(frame)
        scores = []
        for start in range(0, len(frame), batch_size):
            inputs = self.tokenizer(
                left[start:start + batch_size],
                right[start:start + batch_size],
                padding=True,
                truncation="longest_first",
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits.reshape(-1)
                scores.extend(logits.float().cpu().numpy().tolist())
        scores = np.asarray(scores, dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Model menghasilkan skor non-finite.")
        return np.clip(scores, 0, 1)

class ASAGScorer:
    def __init__(self, bundle_dir, device="cpu"):
        root = Path(bundle_dir)
        self.config = json.loads(
            (root / "scoring_config.json").read_text(encoding="utf-8")
        )
        if (self.config.get("schema_version") != 4
                or self.config.get("architecture") != "cross_encoder_regression"):
            raise ValueError("Bundle harus memakai format V4 single Cross-Encoder.")
        self.scorer = CrossEncoderScorer(
            root / self.config["model_directory"],
            device=device,
            max_length=self.config["max_length"],
        )

    def predict_normalized(self, frame, batch_size=16):
        return self.scorer.predict(frame, batch_size=batch_size)

    def grade(self, question, reference_answer, student_answer, max_score=5.0, round_step=0.0):
        texts = [clean_text(value) for value in (question, reference_answer, student_answer)]
        if not all(texts):
            raise ValueError("Soal dan kedua jawaban tidak boleh kosong setelah cleaning.")
        if not math.isfinite(max_score) or max_score <= 0:
            raise ValueError("max_score harus positif dan finite.")
        if not math.isfinite(round_step) or round_step < 0:
            raise ValueError("round_step harus non-negatif dan finite.")
        frame = pd.DataFrame([
            dict(zip(("question", "instructor_answer", "student_answer"), texts))
        ])
        score = float(self.predict_normalized(frame)[0]) * max_score
        if round_step:
            score = round(score / round_step) * round_step
        return {"final_score": float(np.clip(score, 0, max_score))}
