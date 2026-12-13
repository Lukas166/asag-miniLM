"""Shared data, selection and inference code embedded in the standalone V3 notebook.

Torch/Transformers are imported only when a model is loaded. Data and selection
checks can therefore run without a GPU or downloaded model weights.
"""
from __future__ import annotations

import html
import json
import math
import random
import re
import time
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


def prepare_data(frames: dict[str, pd.DataFrame]):
    required = {"question", "instructor_answer", "student_answer", "score_avg"}
    parts, reports = [], []
    for subset, original in frames.items():
        missing = required - set(original.columns)
        if missing:
            raise ValueError(f"{subset}: missing columns {sorted(missing)}")
        frame = original.copy()
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{subset}: missing texts or scores; inspect before training.")
        frame["score_avg"] = pd.to_numeric(frame["score_avg"], errors="raise")
        scores = frame["score_avg"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 5)).all():
            raise ValueError("score_avg must be finite and on the existing 0-5 scale.")
        # Same raw question grouping / ordering as V2, including subset prefix.
        frame["subset"] = subset
        frame["question_id"] = subset + "_" + frame["question"]
        frame["source_row"] = np.arange(len(frame))
        before = len(frame)
        frame = frame.drop_duplicates(["question_id", "student_answer", "score_avg"])
        removed = before - len(frame)
        for col in ("question", "instructor_answer", "student_answer"):
            frame[col] = frame[col].map(clean_text)
        empty = (frame[["question", "instructor_answer", "student_answer"]] == "").any(axis=1)
        frame = frame.loc[~empty].copy()
        frame["label"] = frame["score_avg"] / 5.0
        frame["row_id"] = subset + ":" + frame["source_row"].astype(str)
        parts.append(frame)
        reports.append({"subset": subset, "source_rows": before,
                        "exact_duplicates_removed": removed, "empty_rows_removed": int(empty.sum()),
                        "remaining_rows": len(frame)})
    result = pd.concat(parts, ignore_index=True)
    # Canonically equal questions must never obtain two different split groups.
    aliases = result.groupby("question")["question_id"].nunique()
    if (aliases > 1).any():
        raise ValueError("Question aliases cross grouping keys. Canonicalize groups before splitting.")
    conflicts = (result.groupby(["question_id", "instructor_answer", "student_answer"])
                 ["score_avg"].nunique().gt(1).sum())
    report = {"subsets": reports, "conflicting_answer_groups_retained": int(conflicts)}
    return result, report


def split_by_question(frame: pd.DataFrame, seed=42, train_ratio=0.70, val_ratio=0.15):
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Train, validation and test ratios must all be positive.")
    memberships = {name: set() for name in ("train", "validation", "test")}
    for subset in sorted(frame["subset"].unique()):
        ids = sorted(frame.loc[frame["subset"] == subset, "question_id"].unique())
        if len(ids) < 3:
            raise ValueError(f"{subset}: at least three distinct questions are required.")
        random.Random(seed).shuffle(ids)
        n_train = min(max(1, int(len(ids) * train_ratio)), len(ids) - 2)
        n_val = min(max(1, int(len(ids) * val_ratio)), len(ids) - n_train - 1)
        for name, keys in zip(memberships, (ids[:n_train], ids[n_train:n_train + n_val],
                                           ids[n_train + n_val:])):
            memberships[name].update(keys)
    splits = {name: frame.loc[frame.question_id.isin(keys)].copy().reset_index(drop=True)
              for name, keys in memberships.items()}
    assert_split_integrity(splits)
    return splits


def assert_split_integrity(splits):
    names = list(splits)
    for i, left in enumerate(names):
        if splits[left].empty:
            raise ValueError(f"Empty split: {left}")
        for right in names[i + 1:]:
            for col in ("question_id", "question", "row_id"):
                overlap = set(splits[left][col]) & set(splits[right][col])
                if overlap:
                    raise ValueError(f"{col} leakage between {left} and {right}")


def regression_metrics(y_true, y_pred):
    from scipy.stats import pearsonr, spearmanr

    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 1 or not len(actual):
        raise ValueError("Metrics require nonempty, equally sized one-dimensional arrays.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite scores cannot be evaluated.")
    error = predicted - actual
    varying = len(actual) >= 2 and np.ptp(actual) > 0 and np.ptp(predicted) > 0
    return {"RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(abs(error))),
            "Pearson": float(pearsonr(actual, predicted).statistic) if varying else None,
            "Spearman": float(spearmanr(actual, predicted).statistic) if varying else None,
            "Bias": float(error.mean())}


def fit_calibration(similarities, labels, groups, n_splits=5):
    """OOF predictions for selection; all-validation fit is only for later export/test."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold

    sims, labels, groups = np.asarray(similarities), np.asarray(labels), np.asarray(groups)
    if sims.ndim != 1 or sims.shape != labels.shape or sims.shape != groups.shape:
        raise ValueError("Calibration arrays must be aligned one-dimensional arrays.")
    if not np.isfinite(sims).all() or not np.isfinite(labels).all():
        raise ValueError("Calibration inputs must be finite.")
    count = min(n_splits, len(np.unique(groups)))
    if count < 2:
        raise ValueError("Grouped calibration requires at least two validation questions.")
    oof = np.empty(len(labels), dtype=float)
    for fit_idx, hold_idx in GroupKFold(count).split(sims, groups=groups):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso.fit(sims[fit_idx], labels[fit_idx])
        oof[hold_idx] = iso.predict(sims[hold_idx])
    raw = np.clip(sims, 0, 1)
    method = "isotonic" if np.mean((oof - labels) ** 2) < np.mean((raw - labels) ** 2) else "clipping"
    calibration = None
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(sims, labels)
        calibration = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    rows = [{"method": name, **regression_metrics(labels * 5, pred * 5)}
            for name, pred in (("clipping", raw), ("isotonic_oof", oof))]
    return (oof if method == "isotonic" else raw), calibration, rows


def apply_calibration(similarities, calibration):
    sims = np.asarray(similarities, dtype=float)
    if calibration is None:
        return np.clip(sims, 0, 1)
    return np.clip(np.interp(sims, calibration["x"], calibration["y"]), 0, 1)


def hard_negative_weights(train, similarities, low_score=2.0, top_fraction=0.25,
                          multiplier=2.0, max_fraction=0.25):
    """Emphasize real, human-graded answers; never fabricate or overwrite labels."""
    sims = np.asarray(similarities, dtype=float)
    if sims.shape != (len(train),) or not np.isfinite(sims).all():
        raise ValueError("One finite training similarity per row is required.")
    if not 0 < top_fraction <= 1 or not 0 < max_fraction <= 1 or multiplier < 1:
        raise ValueError("Invalid hard-negative weighting configuration.")
    pool = train.copy()
    pool["minilm_similarity"] = sims
    # Use ranks within each question: scores from unrelated questions need not be comparable.
    ranks = pool.groupby("question_id")["minilm_similarity"].rank(method="min", pct=True)
    candidates = pool.loc[(pool.score_avg <= low_score) & (ranks >= 1 - top_fraction)].copy()
    # Conflicting human labels for identical cleaned input are not emphasized.
    conflict = pool.groupby(["question_id", "instructor_answer", "student_answer"])["score_avg"].transform("nunique")
    candidates = candidates.loc[conflict.loc[candidates.index] == 1]
    candidates = candidates.sort_values(["minilm_similarity", "row_id"], ascending=[False, True])
    candidates = candidates.head(max(1, int(len(pool) * max_fraction)))
    selected = set(candidates.row_id)
    weights = np.where(pool.row_id.isin(selected), multiplier, 1.0).astype(np.float32)
    return weights, candidates


def pair_texts(frame, question_aware=True):
    left, right = [], []
    for row in frame.itertuples(index=False):
        reference, student = clean_text(row.instructor_answer), clean_text(row.student_answer)
        if question_aware:
            left.append(f"Question: {clean_text(row.question)}\nReference answer: {reference}")
        else:
            left.append(f"Reference answer: {reference}")
        right.append(f"Student answer: {student}")
    return left, right


def latency_sample(frame, count=12):
    if frame.empty or count < 1:
        raise ValueError("Latency sampling requires rows and a positive sample count.")
    lengths = frame[["question", "instructor_answer", "student_answer"]].apply(
        lambda col: col.str.len()).sum(axis=1)
    order = np.argsort(lengths.to_numpy(), kind="stable")
    positions = np.linspace(0, len(order) - 1, min(count, len(order)), dtype=int)
    return frame.iloc[order[positions]].reset_index(drop=True)


def benchmark(predict_fn, frame, warmups=2):
    """Batch-one, warm model; includes formatting, tokenization and score mapping."""
    if frame.empty:
        raise ValueError("Cannot benchmark an empty frame.")
    for _ in range(warmups):
        predict_fn(frame.iloc[:1])
    samples = []
    for i in range(len(frame)):
        one = frame.iloc[[i]]
        start = time.perf_counter()
        predict_fn(one)
        samples.append(time.perf_counter() - start)
    return {"p50_seconds": float(np.percentile(samples, 50)),
            "p95_seconds": float(np.percentile(samples, 95)),
            "mean_seconds": float(np.mean(samples)), "samples": len(samples),
            "sample_seconds": samples}


def select_candidate(rows, max_p95_seconds=2.0, ensemble_min_gain=0.02, tie_tolerance=0.005):
    table = pd.DataFrame(rows).copy()
    finite = np.isfinite(table.RMSE) & np.isfinite(table.p95_seconds)
    eligible = table.loc[finite & (table.p95_seconds <= max_p95_seconds)]
    singles = eligible.loc[eligible.kind != "ensemble"]
    if singles.empty:
        raise ValueError("No single model meets the latency budget. Inspect timings and adjust the budget explicitly.")
    near_best = singles.loc[singles.RMSE <= singles.RMSE.min() + tie_tolerance]
    best = near_best.sort_values(["p95_seconds", "RMSE", "name"]).iloc[0]
    blends = eligible.loc[(eligible.kind == "ensemble") &
                          (eligible.RMSE <= best.RMSE - ensemble_min_gain)]
    if not blends.empty:
        best = blends.sort_values(["RMSE", "p95_seconds", "name"]).iloc[0]
    return best.to_dict()


class MiniLMScorer:
    """The MiniLM sentence-transformer's masked mean pooling + L2 normalization."""

    def __init__(self, model_path, device="cpu", revision=None, max_length=256):
        from transformers import AutoModel, AutoTokenizer

        self.device, self.max_length = device, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), revision=revision)
        self.model = AutoModel.from_pretrained(str(model_path), revision=revision).to(device).eval()

    def encode(self, texts, batch_size=32):
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer([clean_text(t) for t in texts[start:start + batch_size]],
                                    padding=True, truncation=True, max_length=self.max_length,
                                    return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                batches.append(F.normalize(pooled, dim=-1).float().cpu().numpy())
        return np.concatenate(batches)

    def similarities(self, frame, batch_size=32):
        references = frame.instructor_answer.map(clean_text).tolist()
        students = frame.student_answer.map(clean_text).tolist()
        unique = list(dict.fromkeys(references + students))
        vectors = self.encode(unique, batch_size=batch_size)
        lookup = {text: vector for text, vector in zip(unique, vectors)}
        return np.asarray([np.dot(lookup[r], lookup[s]) for r, s in zip(references, students)])

    def save(self, directory):
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


class CrossEncoderScorer:
    def __init__(self, model_path, device="cpu", question_aware=True, max_length=384):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.question_aware, self.max_length = device, question_aware, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path)).to(device).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected an ASAG regression checkpoint, not the original 3-label NLI head.")

    def predict(self, frame, batch_size=16):
        import torch

        left, right = pair_texts(frame, self.question_aware)
        scores = []
        for start in range(0, len(frame), batch_size):
            inputs = self.tokenizer(left[start:start + batch_size], right[start:start + batch_size],
                                    padding=True, truncation="longest_first", max_length=self.max_length,
                                    return_tensors="pt").to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits.reshape(-1)
                scores.extend(logits.float().cpu().numpy().tolist())
        scores = np.asarray(scores, dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Cross-Encoder produced non-finite scores.")
        return np.clip(scores, 0, 1)


class ASAGScorer:
    """Loads only the component(s) selected on validation; returns score only."""

    def __init__(self, bundle_dir, device="cpu"):
        root = Path(bundle_dir)
        self.config = json.loads((root / "scoring_config.json").read_text(encoding="utf-8"))
        if self.config.get("schema_version") != 3:
            raise ValueError("Expected a V3 ASAG bundle.")
        self.ce_weight = float(self.config["ce_weight"])
        if not math.isfinite(self.ce_weight) or not 0 <= self.ce_weight <= 1:
            raise ValueError("Invalid ensemble weight.")
        self.ce = CrossEncoderScorer(root / "cross_encoder", device,
                                     self.config["question_aware"], self.config["max_length"]) if self.ce_weight > 0 else None
        self.minilm = MiniLMScorer(root / "minilm", device) if self.ce_weight < 1 else None

    def predict_normalized(self, frame):
        score = np.zeros(len(frame), dtype=float)
        if self.ce is not None:
            score += self.ce_weight * self.ce.predict(frame)
        if self.minilm is not None:
            score += (1 - self.ce_weight) * apply_calibration(
                self.minilm.similarities(frame), self.config.get("minilm_calibration"))
        if not np.isfinite(score).all():
            raise ValueError("Non-finite final score.")
        return np.clip(score, 0, 1)

    def grade(self, question, reference_answer, student_answer, max_score=5.0, round_step=0.0):
        texts = [clean_text(value) for value in (question, reference_answer, student_answer)]
        if not all(texts):
            raise ValueError("Question and both answers must not be blank after cleaning.")
        if not math.isfinite(max_score) or max_score <= 0:
            raise ValueError("max_score must be positive and finite.")
        if not math.isfinite(round_step) or round_step < 0:
            raise ValueError("round_step must be nonnegative and finite.")
        frame = pd.DataFrame([dict(zip(("question", "instructor_answer", "student_answer"), texts))])
        score = float(self.predict_normalized(frame)[0]) * max_score
        if round_step:
            score = round(score / round_step) * round_step
        return {"final_score": float(np.clip(score, 0, max_score))}
