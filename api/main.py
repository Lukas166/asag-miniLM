"""
FastAPI application for Automatic Short Answer Grading.

MiniLM V2 uses embeddings, cosine similarity, and its saved calibration curve.
DeBERTa V4 uses the exported question-aware regression scorer. The comparison
endpoint returns independent predictions on the same grading scale, and the
explain endpoint returns what the web app needs to show why MiniLM gave its score.
"""

from __future__ import annotations

import html
import importlib.util
import json
import os
import re
import sys
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Both checkpoints use PyTorch; avoid optional TensorFlow/Keras imports.
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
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
DEBERTA_BUNDLE_DIR  = os.getenv(
    "DEBERTA_BUNDLE_DIR",
    str(Path(__file__).resolve().parent.parent / "models" / "asag-v4-bundle"),
)
DEBERTA_DEVICE      = os.getenv("DEBERTA_DEVICE", "cpu")
ROUND_STEP          = float(os.getenv("ROUND_STEP", "0.5"))
MIN_SCORE_THRESHOLD = float(os.getenv("MIN_SCORE_THRESHOLD", "0.0"))
MAX_EXPLAIN_WORDS   = 120  # word effects need one MiniLM pass per word

# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    text = html.unescape(html.unescape(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

_calibration: dict | None = None

def _load_calibration(model_dir: str) -> None:
    global _calibration
    _calibration = None
    cal_path = Path(model_dir) / "calibration.json"
    if cal_path.exists():
        with cal_path.open() as f:
            _calibration = json.load(f)

def _apply_calibration(sim: float) -> float:
    if _calibration is None:
        return sim
    return float(np.interp(sim, _calibration["x"], _calibration["y"]))

# Instructor scores of test answers by similarity, from evaluation/export_reference_scores.py.
_reference_scores: dict | None = None

def _load_reference_scores(model_dir: str) -> None:
    global _reference_scores
    _reference_scores = None
    path = Path(model_dir) / "reference_scores.json"
    if path.exists():
        with path.open() as f:
            _reference_scores = json.load(f)

# ---------------------------------------------------------------------------
# Model — loaded once at startup
# ---------------------------------------------------------------------------

_tokenizer: BertTokenizerFast | None = None
_model: BertModel | None = None
_deberta_scorer: Any = None


def _load_deberta_scorer(bundle_dir: Path):
    """Use the inference implementation packaged with the trained V4 model."""
    inference_path = bundle_dir / "inference.py"
    if not inference_path.is_file():
        raise FileNotFoundError(f"V4 inference module not found: {inference_path}")
    spec = importlib.util.spec_from_file_location("asag_v4_api_inference", inference_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import V4 inference module: {inference_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    scorer = module.ASAGScorer(bundle_dir, device=DEBERTA_DEVICE)
    if scorer.config.get("model_family") != "deberta":
        raise ValueError("DEBERTA_BUNDLE_DIR must contain the trained DeBERTa V4 bundle.")
    return scorer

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

def _finalize_score(score: float, max_score: float) -> float:
    """Apply the same threshold, rounding, and bounds to both model outputs."""
    if MIN_SCORE_THRESHOLD > 0 and score < MIN_SCORE_THRESHOLD:
        score = 0.0
    if ROUND_STEP > 0:
        score = round(score / ROUND_STEP) * ROUND_STEP

    return float(np.clip(score, 0.0, max_score))


def _score(reference: str, student: str, max_score: float) -> tuple[float, float]:
    embs = _encode([clean_text(student), clean_text(reference)])
    # Vectors are unit-norm, so dot product == cosine similarity.
    similarity = float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))
    score = _finalize_score(_apply_calibration(similarity) * max_score, max_score)
    return similarity, score

# ---------------------------------------------------------------------------
# Explanation (MiniLM)
# ---------------------------------------------------------------------------

def _calibration_curve(max_score: float) -> tuple[list[float], list[float]]:
    """Calibrated score at each calibration point in [0, 1], on the request's scale."""
    knots = [] if _calibration is None else [x for x in _calibration["x"] if 0 < x < 1]
    similarity = sorted({0.0, 1.0, *knots})
    return similarity, [_apply_calibration(s) * max_score for s in similarity]


def _typical_scores(max_score: float) -> ScoreBand | None:
    """Middle 50% of instructor scores for test answers of similar similarity."""
    if _reference_scores is None:
        return None
    return ScoreBand(
        similarity=_reference_scores["similarity"],
        low=[value * max_score for value in _reference_scores["low"]],
        high=[value * max_score for value in _reference_scores["high"]],
        neighbors=_reference_scores["neighbors"],
    )


def _word_effects(reference: str, student: str) -> list[WordEffect]:
    """Similarity lost when each word of the student answer is left out.

    A positive effect means the word raises the similarity to the reference answer.
    """
    words = clean_text(student).split()
    if not 2 <= len(words) <= MAX_EXPLAIN_WORDS:
        return []
    without_word = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    embs = _encode([clean_text(reference), " ".join(words), *without_word])
    reference_emb, answer_emb, without_embs = embs[0], embs[1], embs[2:]
    effects = float(answer_emb @ reference_emb) - without_embs @ reference_emb
    return [WordEffect(word=word, effect=round(float(effect), 4)) for word, effect in zip(words, effects)]

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tokenizer, _model, _deberta_scorer, _calibration, _reference_scores
    model_path = Path(MODEL_DIR).expanduser()
    if not model_path.is_absolute():
        model_path = (Path.cwd() / model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {model_path}. Set MODEL_DIR to the model folder."
        )
    bundle_path = Path(DEBERTA_BUNDLE_DIR).expanduser().resolve()
    if not bundle_path.is_dir():
        raise FileNotFoundError(
            f"DeBERTa bundle not found: {bundle_path}. Set DEBERTA_BUNDLE_DIR."
        )
    try:
        _tokenizer = BertTokenizerFast.from_pretrained(str(model_path), local_files_only=True)
        _model = BertModel.from_pretrained(str(model_path), local_files_only=True)
        _model.eval()
        _load_calibration(str(model_path))
        _load_reference_scores(str(model_path))
        _deberta_scorer = _load_deberta_scorer(bundle_path)
        yield
    finally:
        _tokenizer = _model = _deberta_scorer = _calibration = _reference_scores = None

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ASAG API",
    description="Compares short-answer grades from MiniLM V2 and DeBERTa V4.",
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
    max_score:        float = Field(..., gt=0, allow_inf_nan=False)

    @field_validator("reference_answer", "student_answer")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not clean_text(v):
            raise ValueError("must not be blank after text cleaning")
        return v


class CompareRequest(GradeRequest):
    question: str = Field(..., min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        if not clean_text(v):
            raise ValueError("must not be blank after text cleaning")
        return v


class GradeResponse(BaseModel):
    similarity:  float
    final_score: float


class DebertaResponse(BaseModel):
    final_score: float


class CompareResponse(BaseModel):
    max_score: float
    minilm: GradeResponse
    deberta: DebertaResponse


class Curve(BaseModel):
    similarity: list[float]
    score:      list[float]


class ScoreBand(BaseModel):
    similarity: list[float]
    low:        list[float]
    high:       list[float]
    neighbors:  int


class WordEffect(BaseModel):
    word:   str
    effect: float


class ExplainResponse(BaseModel):
    calibration:    Curve
    typical_scores: ScoreBand | None
    word_effects:   list[WordEffect]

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


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest) -> CompareResponse:
    if _deberta_scorer is None:
        raise HTTPException(status_code=503, detail="DeBERTa model is not loaded.")

    similarity, minilm_score = _score(
        req.reference_answer, req.student_answer, req.max_score
    )
    # Preserve the exported V4 regression; apply shared rounding once afterwards.
    deberta_result = _deberta_scorer.grade(
        question=req.question,
        reference_answer=req.reference_answer,
        student_answer=req.student_answer,
        max_score=req.max_score,
        round_step=0.0,
    )
    deberta_score = _finalize_score(deberta_result["final_score"], req.max_score)
    return CompareResponse(
        max_score=req.max_score,
        minilm=GradeResponse(similarity=similarity, final_score=minilm_score),
        deberta=DebertaResponse(final_score=deberta_score),
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(req: GradeRequest) -> ExplainResponse:
    similarity, score = _calibration_curve(req.max_score)
    return ExplainResponse(
        calibration=Curve(similarity=similarity, score=score),
        typical_scores=_typical_scores(req.max_score),
        word_effects=_word_effects(req.reference_answer, req.student_answer),
    )
