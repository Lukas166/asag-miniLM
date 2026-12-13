# ASAG

Compares short-answer grading predictions from MiniLM V2 and DeBERTa V4.

Enter a question, reference answer, and student response. The app displays two
independent scores on the same grading scale. MiniLM also returns its raw cosine
similarity; DeBERTa assesses the question and both answers together.

## Run the app

The Next.js frontend calls the FastAPI service directly. Start each service from its own folder in a separate terminal.

Terminal 1, FastAPI (from the project root):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r api/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Terminal 2, Next.js:

```powershell
cd web
pnpm install
pnpm dev
```

Open `http://localhost:3000`. The frontend uses `NEXT_PUBLIC_ASAG_API_URL` (default `http://localhost:8000`); set `WEB_ORIGIN` if the frontend uses a different address.

Both model folders are required: `models/minilm-asag-finetuned` and
`models/asag-v4-bundle`. Models are loaded once when the API starts. The notebook
and model weights are not modified by the web app.

## Layout

```
api/        FastAPI service
notebooks/  training notebook and notes
models/     MiniLM V2 checkpoint and DeBERTa V4 bundle
data/       dataset documentation
```

## Quick start

```bash
curl -X POST http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"question":"What is photosynthesis?","reference_answer":"Photosynthesis converts light into chemical energy.","student_answer":"Plants use sunlight to make food.","max_score":5}'
```

## How scoring works

1. Inputs are cleaned using HTML decoding, tag removal, Unicode normalization, and whitespace cleanup.
2. MiniLM embeds the reference and student answer, calculates cosine similarity,
   and applies its saved calibration to predict a grade.
3. The DeBERTa V4 scorer reads the question, reference, and student answer together
   and predicts a normalized grade directly.
4. Both scores are scaled to `max_score`, thresholded, and rounded (default: nearest 0.5).
5. `/compare` returns separate `minilm` and `deberta` results. No ensemble is used.

The MiniLM-only `/grade` endpoint remains available for existing clients.

## Docs

- [API reference](api/README.md)
- [Training notebook guide](notebooks/README.md)
- [V4 notebook: question-aware MiniLM and DeBERTa experiments](notebooks/ASAG_MiniLM_Finetuning_v4.ipynb)
