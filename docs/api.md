# API

## Run

```powershell
# from the repository root
cd api
pip install -r requirements.txt
uvicorn main:app --reload
```

Interactive docs: `http://localhost:8000/docs`

## Endpoints

### GET /health

```json
{"status": "ok"}
```

### POST /grade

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

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | `../models/minilm-asag-finetuned` | Path to the model folder, relative to `api/` when using the default. |
| `ROUND_STEP` | `0.5` | Round final score to nearest this value. `0` to disable. |
| `MIN_SCORE_THRESHOLD` | `0.0` | Scores below this are set to 0. |
