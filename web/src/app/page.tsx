"use client";

import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  CircularProgress,
  FormControl,
  InputLabel,
  MenuItem,
  Select,
  TextField,
  ThemeProvider,
  createTheme,
} from "@mui/material";
import { WhyThisScore, isExplanation, type Explanation } from "@/components/score-explanation";
import { agreementText, modelsDisagree } from "@/components/score-scale";

const theme = createTheme({
  palette: {
    mode: "light",
    primary: { main: "#2856d8", dark: "#1d43b5" },
    background: { default: "#f3f6fa", paper: "#ffffff" },
    text: { primary: "#182438", secondary: "#66748a" },
    divider: "#e1e7ef",
  },
  shape: { borderRadius: 10 },
  typography: {
    fontFamily: "var(--font-geist-sans), Arial, sans-serif",
    button: { textTransform: "none", fontWeight: 600 },
  },
});

const example = {
  question: "What is the difference between a stack and a queue?",
  reference:
    "A stack removes the most recently added element first (last in, first out), while a queue removes the element that was added earliest (first in, first out).",
  student:
    "In a stack, the last item pushed is the first one popped. A queue serves items in the order they arrive.",
};

type ComparisonResult = {
  max_score: number;
  minilm: { similarity: number; final_score: number };
  deberta: { final_score: number };
};
const apiUrl = process.env.NEXT_PUBLIC_ASAG_API_URL ?? "http://localhost:8000";
const scoreFormatter = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
// In testing, MiniLM over-graded answers with a human score of 3/5 or lower by about one point.
const LOW_SCORE_SHARE = 0.6;

async function postJson(path: string, body: object) {
  const response = await fetch(`${apiUrl}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: AbortSignal.timeout(60000),
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail: unknown = data?.detail;
    const message = typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail.map((issue) => (
          typeof issue === "object" && issue !== null && "msg" in issue
            ? String(issue.msg)
            : "Invalid input."
        )).join(" ")
        : "The answer could not be graded.";
    throw new Error(message);
  }
  return data;
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [reference, setReference] = useState("");
  const [student, setStudent] = useState("");
  const [maxScore, setMaxScore] = useState(5);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [apiAvailable, setApiAvailable] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${apiUrl}/health`, { signal: AbortSignal.timeout(5000) })
      .then((response) => response.ok)
      .then((available) => { if (active) setApiAvailable(available); })
      .catch(() => { if (active) setApiAvailable(false); });
    return () => { active = false; };
  }, []);

  async function gradeAnswer() {
    setError("");
    setResult(null);
    setExplanation(null);
    setLoading(true);
    const answers = { reference_answer: reference.trim(), student_answer: student.trim(), max_score: maxScore };
    try {
      // The explanation is optional: grading still works if it fails.
      const [data, explanationData] = await Promise.all([
        postJson("/compare", { question: question.trim(), ...answers }),
        postJson("/explain", answers).catch(() => null),
      ]);
      if (
        typeof data?.minilm?.final_score !== "number"
        || typeof data?.minilm?.similarity !== "number"
        || typeof data?.deberta?.final_score !== "number"
        || typeof data?.max_score !== "number"
      ) {
        throw new Error("The API returned an incomplete comparison. Restart the updated backend.");
      }
      setResult(data as ComparisonResult);
      setExplanation(isExplanation(explanationData) ? explanationData : null);
      setApiAvailable(true);
    } catch (caught) {
      setError(
        caught instanceof DOMException && caught.name === "TimeoutError"
          ? "The grading service took too long to respond. Check the backend and try again."
          : caught instanceof TypeError
          ? `Could not reach the grading API. Make sure it is running on ${apiUrl}.`
          : caught instanceof Error
            ? caught.message
            : "Something went wrong while grading this answer.",
      );
    } finally {
      setLoading(false);
    }
  }

  const similarity = result ? Math.round(result.minilm.similarity * 100) / 100 : 0;
  const lowScore = result !== null && result.minilm.final_score <= LOW_SCORE_SHARE * result.max_score;
  const disagree = result !== null
    && modelsDisagree(result.minilm.final_score, result.deberta.final_score, result.max_score);

  return (
    <ThemeProvider theme={theme}>
      <main className="app-shell">
        <header className="topbar">
          <a className="brand" href="#top" aria-label="home">
            <span className="brand-mark" aria-hidden="true"><span /></span>
            <span>ASAG</span>
          </a>
          <span className="topbar-note">Short answer assessment</span>
        </header>

        <section className="intro" id="top">
          <div>
            <p className="eyebrow"><span className={`status-dot ${apiAvailable === false ? "offline" : ""}`} /> {apiAvailable === null ? "Checking API connection" : apiAvailable ? "API ready" : "API unavailable"}</p>
            <h1>One student answer.<br className="desktop-break" /> One calibrated score.</h1>
            <p className="intro-copy">Enter a question, reference answer, and student response. A fine-tuned MiniLM grades the answer, and a DeBERTa-v3 baseline gives a second estimate on the same scale.</p>
          </div>
          <div className="model-note">
            <span className="model-note-label">Assessment model</span>
            <strong>Fine-tuned MiniLM</strong>
            <span>Compared with a DeBERTa-v3 baseline</span>
          </div>
        </section>

        <section className="workspace" aria-label="Short answer grading">
          <div className="editor-column">
            <div className="section-heading">
              <div><h2>Grade an answer</h2><p>Use English text, matching the models&apos; training data.</p></div>
              <Button className="example-button" disabled={loading} onClick={() => { setQuestion(example.question); setReference(example.reference); setStudent(example.student); setResult(null); setError(""); }}>
                Load example
              </Button>
            </div>

            <TextField
              className="answer-field question-field"
              label="Question"
              placeholder="What question is the student answering?"
              multiline minRows={2} maxRows={4} fullWidth
              disabled={loading}
              value={question}
              onChange={(event) => { setQuestion(event.target.value); setResult(null); setError(""); }}
              slotProps={{ htmlInput: { maxLength: 2000, "aria-label": "Question" } }}
              helperText={`Used by the DeBERTa-v3 baseline only · ${question.length} / 2000 characters`}
            />
            <TextField
              className="answer-field"
              label="Reference answer"
              placeholder="Write the answer you would consider correct…"
              multiline minRows={5} maxRows={8} fullWidth
              disabled={loading}
              value={reference}
              onChange={(event) => { setReference(event.target.value); setResult(null); setError(""); }}
              slotProps={{ htmlInput: { maxLength: 2000, "aria-label": "Reference answer" } }}
              helperText={`${reference.length} / 2000 characters`}
            />
            <TextField
              className="answer-field student-field"
              label="Student answer"
              placeholder="Paste or write the response to assess…"
              multiline minRows={5} maxRows={8} fullWidth
              disabled={loading}
              value={student}
              onChange={(event) => { setStudent(event.target.value); setResult(null); setError(""); }}
              slotProps={{ htmlInput: { maxLength: 2000, "aria-label": "Student answer" } }}
              helperText={`${student.length} / 2000 characters`}
            />

            <div className="run-row">
              <FormControl className="score-select" size="small" disabled={loading}>
                <InputLabel id="max-score-label">Maximum score</InputLabel>
                <Select labelId="max-score-label" value={maxScore} label="Maximum score" onChange={(event) => { setMaxScore(Number(event.target.value)); setResult(null); setError(""); }}>
                  {[1, 2, 5, 10, 20].map((score) => <MenuItem key={score} value={score}>{score} points</MenuItem>)}
                </Select>
              </FormControl>
              <Button
                className="grade-button"
                variant="contained"
                disableElevation
                disabled={loading || !question.trim() || !reference.trim() || !student.trim()}
                onClick={gradeAnswer}
              >
                {loading ? <><CircularProgress size={17} color="inherit" /> <span>Grading…</span></> : "Grade answer"}
              </Button>
            </div>
          </div>

          <aside className="result-column" aria-live="polite">
            <div className="result-heading">
              <span className="result-icon" aria-hidden="true"><span /></span>
              <div><h2>Grading result</h2><p>{loading ? "Scoring the answer" : result ? "MiniLM score with a DeBERTa-v3 baseline" : "The result will appear here"}</p></div>
            </div>

            {error ? (
              <Alert severity="error" className="error-alert">{error}</Alert>
            ) : loading ? (
              <div className="loading-result" role="status">
                <CircularProgress size={26} />
                <p>Scoring the response with MiniLM and the DeBERTa-v3 baseline…</p>
              </div>
            ) : result ? (
              <>
                <div className="model-results">
                  <section className="model-result primary-result" aria-labelledby="minilm-result-title">
                    <div className="model-result-heading">
                      <h3 id="minilm-result-title">Fine-tuned MiniLM</h3>
                      <span>Main model</span>
                    </div>
                    <span className="result-label">Predicted score</span>
                    <div className="model-score">
                      <strong>{scoreFormatter.format(result.minilm.final_score)}</strong>
                      <span>/ {result.max_score}</span>
                    </div>
                    <dl className="similarity-summary">
                      <dt>Cosine similarity</dt><dd>{similarity.toFixed(2)}</dd>
                    </dl>
                    <div className="meter-track" role="progressbar" aria-label="MiniLM cosine similarity" aria-valuenow={similarity} aria-valuemin={0} aria-valuemax={1}>
                      <div className="meter-fill" style={{ width: `${similarity * 100}%` }} />
                    </div>
                    <p className="model-result-note">Compares the student answer with the reference answer only. Isotonic calibration maps the similarity to the score.</p>
                    {lowScore && (
                      <p className="review-note">In testing, MiniLM over-graded weak answers by about one point. Review this answer manually.</p>
                    )}
                  </section>
                  <section className="model-result baseline-result" aria-labelledby="deberta-result-title">
                    <div className="model-result-heading">
                      <h3 id="deberta-result-title">DeBERTa-v3</h3>
                      <span>Baseline · question-aware</span>
                    </div>
                    <span className="result-label">Predicted score</span>
                    <div className="model-score">
                      <strong>{scoreFormatter.format(result.deberta.final_score)}</strong>
                      <span>/ {result.max_score}</span>
                    </div>
                    <p className="model-result-note">Assesses the question, reference answer, and student response together.</p>
                    {disagree && (
                      <p className="review-note">
                        {agreementText(result.minilm.final_score, result.deberta.final_score, result.max_score)}
                      </p>
                    )}
                  </section>
                  <WhyThisScore
                    explanation={explanation}
                    similarity={result.minilm.similarity}
                    minilmScore={result.minilm.final_score}
                    debertaScore={result.deberta.final_score}
                    maxScore={result.max_score}
                  />
                </div>
              </>
            ) : (
              <div className="empty-result">
                <div className="empty-rule"><span /><span /><span /></div>
                <p>Enter the question and both answers to get the MiniLM score and the DeBERTa-v3 baseline.</p>
              </div>
            )}

            <div className="connection-note">
              <span className={`connection-dot ${apiAvailable === false ? "offline" : ""}`} />
              <span>{apiAvailable ? "Connected to the FastAPI grading service" : apiAvailable === false ? "FastAPI service is not responding" : "Checking FastAPI connection"}</span>
            </div>
          </aside>
        </section>

        <footer className="page-footer">
          <span>Built for careful assessment</span>
          <span>Scores are model estimates and should be reviewed in context.</span>
        </footer>
      </main>
    </ThemeProvider>
  );
}
