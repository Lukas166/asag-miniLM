# FastAPI service

## Run

From the repository root, use a project environment with the pinned model dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r api/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Interactive docs: `http://localhost:8000/docs`

The service loads MiniLM V2 from `models/minilm-asag-finetuned` and the DeBERTa V4
bundle from `models/asag-v4-bundle` once at startup. Both directories must exist.

## Endpoints

### `GET /health`

```json
{"status": "ok"}
```

### `POST /grade`

The original MiniLM-only endpoint remains available without a question field.

| Field | Type | Notes |
|---|---|---|
| `reference_answer` | string | The correct answer. Max 2000 chars. |
| `student_answer` | string | The answer to grade. Max 2000 chars. |
| `max_score` | float | Must be > 0. |

```bash
curl -X POST http://localhost:8000/grade \
  -H "Content-Type: application/json" \
  -d '{"reference_answer": "Photosynthesis converts light energy into chemical energy.", "student_answer": "Plants use sunlight to make food.", "max_score": 5}'
```

```json
{"similarity": 0.72, "final_score": 3.5}
```

### `POST /compare`

Returns two independent predictions for the same response. It accepts the fields
from `/grade` plus a required `question` string (maximum 2000 characters).
Text that is empty after cleaning and non-finite grading scales are rejected.

```bash
curl -X POST http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"question":"What is recursion?","reference_answer":"A function that calls itself.","student_answer":"A function invokes itself.","max_score":5}'
```

Response shape (scores below are illustrative):

```json
{
  "max_score": 5,
  "minilm": {"similarity": 0.26, "final_score": 3.0},
  "deberta": {"final_score": 4.0}
}
```

MiniLM uses its saved isotonic calibration. DeBERTa uses the bundle's
question-aware regression. Both final scores use the same `ROUND_STEP`,
`MIN_SCORE_THRESHOLD`, and requested maximum score. No ensemble is computed.
Similarity is a raw MiniLM signal, not a correctness probability or a percentage
of the marks awarded. DeBERTa does not return a similarity percentage.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | Project `models/minilm-asag-finetuned` folder | The default is resolved from the project, so the service can be started from `api/`. |
| `DEBERTA_BUNDLE_DIR` | Project `models/asag-v4-bundle` folder | Must include `inference.py`, `scoring_config.json`, and the trained model directory. |
| `DEBERTA_DEVICE` | `cpu` | Set to `cuda` only when the environment supports CUDA. |
| `ROUND_STEP` | `0.5` | Round both final scores to nearest this value. `0` to disable. |
| `MIN_SCORE_THRESHOLD` | `0.0` | Both model scores below this value are set to 0 before rounding. |
| `WEB_ORIGIN` | `http://localhost:3000` | Allowed browser origin for the Next.js frontend. |

## Checks

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s api/tests -v
```

These tests cover independent model outputs, the MiniLM calibration path, shared
rounding, question requirements, and input validation without loading checkpoints.
