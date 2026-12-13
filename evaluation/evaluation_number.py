# Evaluation numbers for the paper: test accuracy with bootstrap intervals, and
# agreement between the two human graders. Uses only local models and the cached
# dataset. Needs api/requirements.txt plus pyarrow. Run from anywhere:
#     python evaluation/paper_numbers.py

from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Settings (must match notebooks v2 and v4)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
MINILM_DIR = ROOT / "models" / "minilm-asag-finetuned"
DEBERTA_DIR = ROOT / "models" / "asag-v4-bundle"

DATASET_REPO = "nkazi/MohlerASAG"
DATASET_REVISION = "dac06732b42d01a5169f543f6d272f1476cced3e"
DATASET_FILES = {
    "open_ended": "data/raw-oe-00001.parquet",
    "close_ended": "data/raw-ce-00001.parquet",
}
TEXT_COLUMNS = ["question", "instructor_answer", "student_answer"]
GRADERS = ["score_grader_1", "score_grader_2"]

SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
EXPECTED_SIZES = {"train": 1624, "validation": 347, "test": 378}
SCORE_MAX = 5.0
BOOTSTRAP_SAMPLES = 10_000

MODEL_LABELS = {
    "train_mean": "Rata-rata nilai train",
    "minilm_v2_uncalibrated": "MiniLM v2 tanpa kalibrasi",
    "minilm_v2": "MiniLM v2 + isotonik (web)",
    "deberta_v4": "DeBERTa v4",
}
# Test RMSE printed by the notebooks, shown next to the reproduced value as a check.
NOTEBOOK_RMSE = {
    "train_mean": 1.1616,
    "minilm_v2_uncalibrated": 1.5911,
    "minilm_v2": 0.8188,
    "deberta_v4": 0.9527,
}
# Reported as RMSE(first) - RMSE(second): negative means the first model is better.
COMPARISONS = [
    ("minilm_v2", "deberta_v4"),
    ("minilm_v2", "minilm_v2_uncalibrated"),
    ("minilm_v2", "train_mean"),
]

# ---------------------------------------------------------------------------
# Data: same preparation and question-wise split as notebook v4
# ---------------------------------------------------------------------------


def clean_text(value: str) -> str:
    value = html.unescape(html.unescape(value))
    value = re.sub(r"<[^>]+>", " ", value)
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def load_answers() -> pd.DataFrame:
    """Both MohlerASAG subsets with exact repeats removed and text cleaned."""
    frames = []
    for subset, filename in DATASET_FILES.items():
        path = hf_hub_download(
            DATASET_REPO, filename, repo_type="dataset", revision=DATASET_REVISION
        )
        frame = pd.read_parquet(path)
        frame["subset"] = subset
        frame["question_id"] = subset + "_" + frame["question"]
        frame["row_id"] = [f"{subset}:{i}" for i in range(len(frame))]
        frames.append(frame)

    answers = pd.concat(frames, ignore_index=True)
    answers = answers.drop_duplicates(["question_id", "student_answer", "score_avg"])
    for column in TEXT_COLUMNS:
        answers[column] = answers[column].map(clean_text)
    answers = answers[(answers[TEXT_COLUMNS] != "").all(axis=1)].reset_index(drop=True)
    answers[["score_avg", *GRADERS]] = answers[["score_avg", *GRADERS]].astype(float)
    return answers


def split_by_question(answers: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Assign whole questions to train/validation/test, then verify the result."""
    members: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for subset in sorted(answers["subset"].unique()):
        ids = sorted(answers.loc[answers["subset"] == subset, "question_id"].unique())
        random.Random(SEED).shuffle(ids)
        n_train = min(max(1, int(len(ids) * TRAIN_RATIO)), len(ids) - 2)
        n_val = min(max(1, int(len(ids) * VAL_RATIO)), len(ids) - n_train - 1)
        parts = (ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:])
        for name, keys in zip(members, parts):
            members[name].update(keys)

    splits = {
        name: answers[answers["question_id"].isin(keys)].reset_index(drop=True)
        for name, keys in members.items()
    }
    verify_split(splits)
    return splits


def verify_split(splits: dict[str, pd.DataFrame]) -> None:
    """Stop unless the split equals the one saved with the trained v4 model."""
    sizes = {name: len(frame) for name, frame in splits.items()}
    row_ids = {name: frame["row_id"].tolist() for name, frame in splits.items()}
    fingerprint = hashlib.sha256(json.dumps(row_ids, sort_keys=True).encode()).hexdigest()
    saved = DEBERTA_DIR / "reports" / "split_fingerprint.json"
    if sizes != EXPECTED_SIZES or fingerprint != json.loads(saved.read_text())["sha256"]:
        raise RuntimeError("The rebuilt split differs from the one used for training.")

# ---------------------------------------------------------------------------
# Models: the same scoring code paths as the API
# ---------------------------------------------------------------------------


def minilm_similarity(test: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    """Cosine similarity from the fine-tuned MiniLM (mean pooling, as in api/main.py)."""
    tokenizer = AutoTokenizer.from_pretrained(MINILM_DIR)
    model = AutoModel.from_pretrained(MINILM_DIR).eval()

    def encode(texts: list[str]) -> torch.Tensor:
        inputs = tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, dim=-1)

    students = test["student_answer"].tolist()
    references = test["instructor_answer"].tolist()
    scores = [
        (encode(students[i:i + batch_size]) * encode(references[i:i + batch_size])).sum(-1)
        for i in range(0, len(test), batch_size)
    ]
    return torch.cat(scores).numpy()


def minilm_grades(similarity: np.ndarray, calibrated: bool = True) -> np.ndarray:
    """Map similarity to 0-5 through the saved isotonic curve, or directly (x 5)."""
    if calibrated:
        curve = json.loads((MINILM_DIR / "calibration.json").read_text())
        similarity = np.interp(similarity, curve["x"], curve["y"])
    return np.clip(similarity, 0.0, 1.0) * SCORE_MAX


def deberta_grades(test: pd.DataFrame) -> np.ndarray:
    """Scores from the bundle's own inference.py, the code the API runs."""
    spec = importlib.util.spec_from_file_location("asag_v4_inference", DEBERTA_DIR / "inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    scorer = module.ASAGScorer(DEBERTA_DIR, device="cpu")
    return scorer.predict_normalized(test) * SCORE_MAX


def predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    similarity = minilm_similarity(test)
    return pd.DataFrame({
        "question_id": test["question_id"],
        "score_avg": test["score_avg"],
        "train_mean": train["score_avg"].mean(),
        "minilm_v2_uncalibrated": minilm_grades(similarity, calibrated=False),
        "minilm_v2": minilm_grades(similarity),
        "deberta_v4": deberta_grades(test),
    })

# ---------------------------------------------------------------------------
# Metrics and the question-level bootstrap
# ---------------------------------------------------------------------------


def error_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    errors = pred - truth
    varies = np.ptp(truth) > 0 and np.ptp(pred) > 0
    return {
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAE": float(np.mean(np.abs(errors))),
        "Pearson": float(np.corrcoef(truth, pred)[0, 1]) if varies else np.nan,
    }


def regression_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Metrics as in the notebooks; Spearman = Pearson of ranks, Bias > 0 = too high."""
    truth, pred = np.asarray(truth, dtype=float), np.asarray(pred, dtype=float)
    ranks = pd.Series(truth).rank(), pd.Series(pred).rank()
    varies = np.ptp(truth) > 0 and np.ptp(pred) > 0
    return {
        **error_metrics(truth, pred),
        "Spearman": float(ranks[0].corr(ranks[1])) if varies else np.nan,
        "Bias": float(np.mean(pred - truth)),
    }


def bootstrap(predictions: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Recompute RMSE, MAE and Pearson on resampled sets of whole test questions.

    Answers to one question are correlated, so questions (not answers) are resampled.
    All models are scored on the same resample, which keeps comparisons paired.
    """
    rng = np.random.default_rng(SEED)
    questions = list(predictions.groupby("question_id").indices.values())
    truth = predictions["score_avg"].to_numpy()
    preds = {model: predictions[model].to_numpy() for model in MODEL_LABELS}
    draws = {
        model: {metric: np.empty(BOOTSTRAP_SAMPLES) for metric in ("RMSE", "MAE", "Pearson")}
        for model in preds
    }
    for b in range(BOOTSTRAP_SAMPLES):
        picked = rng.integers(0, len(questions), len(questions))
        idx = np.concatenate([questions[k] for k in picked])
        for model, pred in preds.items():
            for metric, value in error_metrics(truth[idx], pred[idx]).items():
                draws[model][metric][b] = value
    return draws


def interval(values: np.ndarray) -> tuple[float, float] | None:
    """95% percentile interval, or None when the metric is undefined (constant model)."""
    if np.isnan(values).all():
        return None
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def format_interval(bounds: tuple[float, float] | None, signed: bool = False) -> str:
    if bounds is None:
        return "-"
    sign = "+" if signed else ""
    return f"{bounds[0]:{sign}.3f} s/d {bounds[1]:{sign}.3f}"

# ---------------------------------------------------------------------------
# Human graders: exams E11 and E12 were graded 0-10, assignments 0-5
# ---------------------------------------------------------------------------


def rescale_graders(answers: pd.DataFrame) -> pd.DataFrame:
    """Halve grader scores in assessments graded out of 10, to match score_avg (0-5)."""
    assessment = answers["id"].str.split(".").str[0]
    out_of_ten = answers.groupby(assessment)[GRADERS].transform("max").max(axis=1) > SCORE_MAX
    rescaled = answers.copy()
    rescaled.loc[out_of_ten, GRADERS] /= 2
    return rescaled


def agreement_row(label: str, frame: pd.DataFrame) -> dict:
    first, second = frame[GRADERS[0]].to_numpy(), frame[GRADERS[1]].to_numpy()
    gap = np.abs(first - second)
    metrics = regression_metrics(first, second)
    return {
        "Data": label,
        "Jawaban": len(frame),
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
        "Pearson": metrics["Pearson"],
        "Spearman": metrics["Spearman"],
        "Sama persis": f"{np.mean(gap == 0):.0%}",
        "Selisih <= 1": f"{np.mean(gap <= 1):.0%}",
    }

# ---------------------------------------------------------------------------
# Report tables
# ---------------------------------------------------------------------------


def accuracy_table(predictions: pd.DataFrame, draws: dict) -> pd.DataFrame:
    truth = predictions["score_avg"].to_numpy()
    rows = []
    for model, label in MODEL_LABELS.items():
        metrics = regression_metrics(truth, predictions[model].to_numpy())
        rows.append({
            "Model": label,
            "RMSE": metrics["RMSE"],
            "95% CI RMSE": format_interval(interval(draws[model]["RMSE"])),
            "MAE": metrics["MAE"],
            "Pearson": metrics["Pearson"],
            "95% CI Pearson": format_interval(interval(draws[model]["Pearson"])),
            "Spearman": metrics["Spearman"],
            "Bias": metrics["Bias"],
            "RMSE notebook": NOTEBOOK_RMSE[model],
        })
    return pd.DataFrame(rows)


def comparison_table(predictions: pd.DataFrame, draws: dict) -> pd.DataFrame:
    truth = predictions["score_avg"].to_numpy()
    rmse = {m: error_metrics(truth, predictions[m].to_numpy())["RMSE"] for m in MODEL_LABELS}
    rows = []
    for first, second in COMPARISONS:
        diff = draws[first]["RMSE"] - draws[second]["RMSE"]
        bounds = interval(diff)
        rows.append({
            "Perbandingan": f"{MODEL_LABELS[first]} vs {MODEL_LABELS[second]}",
            "Selisih RMSE": rmse[first] - rmse[second],
            "95% CI": format_interval(bounds, signed=True),
            "Signifikan": "ya" if bounds[1] < 0 or bounds[0] > 0 else "tidak",
            "Model pertama unggul": f"{np.mean(diff < 0):.0%} resample",
        })
    return pd.DataFrame(rows)


def agreement_table(answers: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rescaled = rescale_graders(answers)
    test_rows = rescaled["row_id"].isin(splits["test"]["row_id"])
    return pd.DataFrame([
        agreement_row("Semua jawaban", rescaled),
        agreement_row("Test", rescaled[test_rows]),
        agreement_row("Train, kolom mentah (seperti notebook v2)", splits["train"]),
    ])


def show(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def main() -> None:
    pd.set_option("display.width", 220)
    answers = load_answers()
    splits = split_by_question(answers)
    test = splits["test"]
    print(
        f"Data: {len(answers)} jawaban, split 1624/347/378 sama dengan notebook. "
        f"Test: {len(test)} jawaban dari {test['question_id'].nunique()} soal."
    )
    print("Menilai jawaban test dengan MiniLM v2 dan DeBERTa v4 (CPU, beberapa menit) ...")
    predictions = predict(splits["train"], test)

    print(f"Bootstrap per soal, {BOOTSTRAP_SAMPLES} resample ...")
    draws = bootstrap(predictions)

    show("1. Akurasi test (skala 0-5, sebelum pembulatan)", accuracy_table(predictions, draws))
    show(
        "2. Selisih RMSE berpasangan (negatif = model pertama lebih baik)",
        comparison_table(predictions, draws),
    )
    show(
        "3. Kesepakatan penilai 1 vs penilai 2 (skala 0-5; ujian E11/E12 dibagi 2)",
        agreement_table(answers, splits),
    )


if __name__ == "__main__":
    main()
