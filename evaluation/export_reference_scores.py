# Typical instructor scores by MiniLM similarity, shown in the web app's
# "Why this score?" chart. For each similarity on a grid, it takes the test answers
# with the closest similarity and stores the middle 50% of their human scores
# (normalized to 0-1, like calibration.json). Run from anywhere:
#     python evaluation/export_reference_scores.py

from __future__ import annotations

import json

import numpy as np

from evaluation_number import MINILM_DIR, SCORE_MAX, load_answers, minilm_similarity, split_by_question

NEIGHBORS = 40
GRID = np.round(np.linspace(0.0, 1.0, 51), 2)
OUTPUT = MINILM_DIR / "reference_scores.json"


def score_band(similarity: np.ndarray, scores: np.ndarray) -> tuple[list[float], list[float]]:
    """25th and 75th percentile of the scores of the nearest answers at each grid point."""
    low, high = [], []
    for point in GRID:
        nearest = np.argsort(np.abs(similarity - point), kind="stable")[:NEIGHBORS]
        q1, q3 = np.percentile(scores[nearest], [25, 75])
        low.append(round(float(q1), 4))
        high.append(round(float(q3), 4))
    return low, high


def main() -> None:
    test = split_by_question(load_answers())["test"]
    similarity = np.clip(minilm_similarity(test), 0.0, 1.0)  # clipped as in api/main.py
    low, high = score_band(similarity, test["score_avg"].to_numpy() / SCORE_MAX)
    OUTPUT.write_text(json.dumps({
        "source": f"MohlerASAG test split, {len(test)} answers from unseen questions",
        "neighbors": NEIGHBORS,
        "similarity": GRID.tolist(),
        "low": low,
        "high": high,
    }, indent=2) + "\n")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
