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
  question: "What is photosynthesis?",
  reference:
    "Photosynthesis is the process by which green plants use sunlight to convert water and carbon dioxide into glucose and oxygen.",
  student:
    "Plants use energy from the sun to turn water and carbon dioxide into sugar, releasing oxygen as a by-product.",
};

type ComparisonResult = {
  max_score: number;
  minilm: { similarity: number; final_score: number };
  deberta: { final_score: number };
};
const apiUrl = process.env.NEXT_PUBLIC_ASAG_API_URL ?? "http://localhost:8000";
const scoreFormatter = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });

export default function Home() {
  const [question, setQuestion] = useState("");
  const [reference, setReference] = useState("");
  const [student, setStudent] = useState("");
  const [maxScore, setMaxScore] = useState(5);
  const [result, setResult] = useState<ComparisonResult | null>(null);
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
    setLoading(true);
    try {
      const response = await fetch(`${apiUrl}/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(60000),
        body: JSON.stringify({
          question: question.trim(),
          reference_answer: reference.trim(),
          student_answer: student.trim(),
          max_score: maxScore,
        }),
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
      if (
        typeof data?.minilm?.final_score !== "number"
        || typeof data?.minilm?.similarity !== "number"
        || typeof data?.deberta?.final_score !== "number"
        || typeof data?.max_score !== "number"
      ) {
        throw new Error("The API returned an incomplete comparison. Restart the updated backend.");
      }
      setResult(data as ComparisonResult);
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

  const similarityPercent = result ? Math.round(result.minilm.similarity * 100) : 0;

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
            <h1>Two perspectives.<br className="desktop-break" /> One student answer.</h1>
            <p className="intro-copy">Enter a question, reference answer, and student response to compare two model predictions on the same grading scale.</p>
          </div>
          <div className="model-note">
            <span className="model-note-label">Assessment models</span>
            <strong>MiniLM v2 · DeBERTa v4</strong>
            <span>Two independent predictions</span>
          </div>
        </section>

        <section className="workspace" aria-label="Short answer grading comparison">
          <div className="editor-column">
            <div className="section-heading">
              <div><h2>Compare answers</h2><p>Use English text, matching the models&apos; training data.</p></div>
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
              helperText={`${question.length} / 2000 characters`}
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
                {loading ? <><CircularProgress size={17} color="inherit" /> <span>Comparing…</span></> : "Compare answers"}
              </Button>
            </div>
          </div>

          <aside className="result-column" aria-live="polite">
            <div className="result-heading">
              <span className="result-icon" aria-hidden="true"><span /></span>
              <div><h2>Model comparison</h2><p>{loading ? "Assessing with both models" : result ? "Two independent results" : "Both results will appear here"}</p></div>
            </div>

            {error ? (
              <Alert severity="error" className="error-alert">{error}</Alert>
            ) : loading ? (
              <div className="loading-result" role="status">
                <CircularProgress size={26} />
                <p>Assessing the same response with MiniLM and DeBERTa…</p>
              </div>
            ) : result ? (
              <>
                <div className="model-results">
                  <section className="model-result" aria-labelledby="minilm-result-title">
                    <div className="model-result-heading">
                      <h3 id="minilm-result-title">MiniLM v2</h3>
                      <span>Semantic matching</span>
                    </div>
                    <span className="result-label">Predicted score</span>
                    <div className="model-score">
                      <strong>{scoreFormatter.format(result.minilm.final_score)}</strong>
                      <span>/ {result.max_score}</span>
                    </div>
                    <dl className="similarity-summary">
                      <dt>Raw similarity</dt><dd>{similarityPercent}%</dd>
                    </dl>
                    <div className="meter-track" role="progressbar" aria-label="MiniLM raw cosine similarity" aria-valuenow={similarityPercent} aria-valuemin={0} aria-valuemax={100}>
                      <div className="meter-fill" style={{ width: `${similarityPercent}%` }} />
                    </div>
                    <p className="model-result-note">Similarity is a separate signal, not the percentage of marks earned.</p>
                  </section>
                  <section className="model-result deberta-result" aria-labelledby="deberta-result-title">
                    <div className="model-result-heading">
                      <h3 id="deberta-result-title">DeBERTa v4</h3>
                      <span>Question-aware</span>
                    </div>
                    <span className="result-label">Predicted score</span>
                    <div className="model-score">
                      <strong>{scoreFormatter.format(result.deberta.final_score)}</strong>
                      <span>/ {result.max_score}</span>
                    </div>
                    <p className="model-result-note">Assesses the question, reference answer, and student response together.</p>
                  </section>
                </div>
                <p className="result-footnote">The scores are independent estimates. Review them alongside the answer and grading criteria.</p>
              </>
            ) : (
              <div className="empty-result">
                <div className="empty-rule"><span /><span /><span /></div>
                <p>Enter the question and both answers, then compare the scores from MiniLM v2 and DeBERTa v4.</p>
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
