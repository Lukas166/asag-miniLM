"""
FastAPI application for Automatic Short Answer Grading.

Scoring pipeline:
  1. Clean both texts the same way training data was cleaned.
  2. Tokenize and run through BertModel; mean-pool + L2-normalize → 384-d vectors.
  3. Cosine similarity (vectors are already unit-norm, so it's just a dot product).
  4. Clip to [0, 1]; apply calibration curve if calibration.json is present.
  5. Multiply by max_score, apply rounding and threshold rules.
  6. Return both raw similarity and final_score.
"""

from __future__ import annotations

import html
import json
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from transformers import BertModel, BertTokenizerFast

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_DIR           = os.getenv(
    "MODEL_DIR",
    str(Path(__file__).resolve().parent.parent / "models" / "minilm-asag-finetuned"),
)
ROUND_STEP          = float(os.getenv("ROUND_STEP", "0.5"))
MIN_SCORE_THRESHOLD = float(os.getenv("MIN_SCORE_THRESHOLD", "0.0"))

# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

_calibration: dict | None = None

def _load_calibration(model_dir: str) -> None:
    global _calibration
    cal_path = Path(model_dir) / "calibration.json"
    if cal_path.exists():
        with cal_path.open() as f:
            _calibration = json.load(f)

def _apply_calibration(sim: float) -> float:
    if _calibration is None:
        return sim
    return float(np.interp(sim, _calibration["x"], _calibration["y"]))

# ---------------------------------------------------------------------------
# Model — loaded once at startup
# ---------------------------------------------------------------------------

_tokenizer: BertTokenizerFast | None = None
_model: BertModel | None = None

def _encode(texts: list[str]) -> np.ndarray:
    """Tokenize, mean-pool, L2-normalize. Returns (N, 384) float32 array."""
    assert _tokenizer and _model
    inputs = _tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    with torch.no_grad():
        out = _model(**inputs)
    # Mean pool over token dimension, masked to ignore padding.
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    # L2 normalize.
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return emb.numpy()

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score(reference: str, student: str, max_score: float) -> tuple[float, float]:
    embs   = _encode([clean_text(student), clean_text(reference)])
    # Vectors are unit-norm, so dot product == cosine similarity.
    similarity = float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))

    score = _apply_calibration(similarity) * max_score

    if MIN_SCORE_THRESHOLD > 0 and score < MIN_SCORE_THRESHOLD:
        score = 0.0
    if ROUND_STEP > 0:
        score = round(score / ROUND_STEP) * ROUND_STEP

    score = float(np.clip(score, 0.0, max_score))
    return similarity, score

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tokenizer, _model
    model_path = Path(MODEL_DIR).expanduser()
    if not model_path.is_absolute():
        model_path = (Path.cwd() / model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {model_path}. Set MODEL_DIR to the model folder."
        )
    _tokenizer = BertTokenizerFast.from_pretrained(str(model_path), local_files_only=True)
    _model     = BertModel.from_pretrained(str(model_path), local_files_only=True)
    _model.eval()
    _load_calibration(str(model_path))
    yield
    _tokenizer = _model = None

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ASAG API",
    description="Grades short answers using a fine-tuned MiniLM model.",
    lifespan=lifespan,
)

# The browser frontend calls this service directly during local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("WEB_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class GradeRequest(BaseModel):
    reference_answer: str   = Field(..., min_length=1, max_length=2000)
    student_answer:   str   = Field(..., min_length=1, max_length=2000)
    max_score:        float = Field(..., gt=0)

    @field_validator("reference_answer", "student_answer")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v

class GradeResponse(BaseModel):
    similarity:  float
    final_score: float

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/grade", response_model=GradeResponse)
def grade(req: GradeRequest) -> GradeResponse:
    similarity, final_score = _score(req.reference_answer, req.student_answer, req.max_score)
    return GradeResponse(similarity=similarity, final_score=final_score)
