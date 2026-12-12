# ASAG

Grades short student answers by comparing them to a reference answer using a fine-tuned MiniLM sentence embedding model.

The model embeds both answers into 384-dimensional vectors, computes cosine similarity, and maps the result to a score on the question's grading scale.

## Run the app

The Next.js frontend calls the FastAPI service directly. Start each service from its own folder in a separate terminal.

Terminal 1, FastAPI:

```powershell
cd api
pip install -r requirements.txt
uvicorn main:app --reload
```

Terminal 2, Next.js:

```powershell
cd web
pnpm install
pnpm dev
```

Open `http://localhost:3000`. The frontend uses `NEXT_PUBLIC_ASAG_API_URL` (default `http://localhost:8000`); set `WEB_ORIGIN` if the frontend uses a different address.

## Layout

```
api/        FastAPI service
notebooks/  training notebook and notes
models/     trained model and calibration file (Git LFS)
data/       dataset documentation
```

## Quick start

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload
```

```bash
curl -X POST http://localhost:8000/grade \
  -H "Content-Type: application/json" \
  -d '{"reference_answer":"Photosynthesis converts light into chemical energy.","student_answer":"Plants use sunlight to make food.","max_score":5}'
```

## How scoring works

1. Both texts are cleaned (HTML stripped, entities decoded, Unicode normalized).
2. The model encodes them into 384-dimensional vectors and computes cosine similarity.
3. The model was fine-tuned using `score_avg / 5` labels. The saved CoSENT model learns score ordering; calibration maps its similarity values onto the grading scale.
4. Similarity is clipped to [0, 1]. If `calibration.json` is present, it is mapped through a calibration curve.
5. The normalized score is multiplied by `max_score`, then rounded (default: nearest 0.5) and thresholded.
6. The response includes both the raw `similarity` and the `final_score`.

## Docs

- [API reference](api/README.md)
- [Training notebook guide](notebooks/README.md)
- [Colab V3 notebook: NLI regression, question-aware input, and real hard negatives](notebooks/ASAG_NLI_QuestionAware_v3.ipynb)

The V3 notebook compares a single Cross-Encoder with a MiniLM ensemble using
validation scores and measured inference latency. It exports a separate V3 bundle
with a score-only inference helper; the running API above still uses the existing
MiniLM model until the trained V3 bundle is integrated.
