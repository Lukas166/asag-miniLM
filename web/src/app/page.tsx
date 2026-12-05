"use client";

import { useEffect, useState } from "react";
import {
  Alert,
  Box,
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
  reference:
    "Photosynthesis is the process by which green plants use sunlight to convert water and carbon dioxide into glucose and oxygen.",
  student:
    "Plants use energy from the sun to turn water and carbon dioxide into sugar, releasing oxygen as a by-product.",
};

type GradeResult = { similarity: number; final_score: number };
const apiUrl = process.env.NEXT_PUBLIC_ASAG_API_URL ?? "http://localhost:8000";

export default function Home() {
  const [reference, setReference] = useState("");
  const [student, setStudent] = useState("");
  const [maxScore, setMaxScore] = useState(5);
  const [result, setResult] = useState<GradeResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [apiAvailable, setApiAvailable] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${apiUrl}/health`)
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
      const response = await fetch(`${apiUrl}/grade`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reference_answer: reference.trim(),
          student_answer: student.trim(),
          max_score: maxScore,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail?.[0]?.msg ?? data.detail ?? "The answer could not be graded.");
      }
      setResult(data as GradeResult);
    } catch (caught) {
      setError(
        caught instanceof TypeError
          ? "Could not reach the grading API. Make sure it is running on http://localhost:8000."
          : caught instanceof Error
            ? caught.message
            : "Something went wrong while grading this answer.",
      );
    } finally {
      setLoading(false);
    }
  }

  const similarityPercent = result ? Math.round(result.similarity * 100) : 0;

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
            <h1>See what an answer<br className="desktop-break" /> really understands.</h1>
            <p className="intro-copy">Compare a student response with your reference and get a similarity readout with a score on your scale.</p>
          </div>
          <div className="model-note">
            <span className="model-note-label">Assessment model</span>
            <strong>MiniLM · semantic matching</strong>
            <span>Meaning over exact wording</span>
          </div>
        </section>

        <section className="workspace" aria-label="Answer similarity checker">
          <div className="editor-column">
            <div className="section-heading">
              <div><h2>Compare answers</h2><p>Enter the expected answer and a student response.</p></div>
              <Button className="example-button" onClick={() => { setReference(example.reference); setStudent(example.student); setResult(null); setError(""); }}>
                Load example
              </Button>
            </div>

            <TextField
              className="answer-field"
              label="Reference answer"
              placeholder="Write the answer you would consider correct…"
              multiline minRows={5} maxRows={8} fullWidth
              value={reference} onChange={(event) => setReference(event.target.value)}
              slotProps={{ htmlInput: { maxLength: 2000, "aria-label": "Reference answer" } }}
              helperText={`${reference.length} / 2000 characters`}
            />
            <TextField
              className="answer-field student-field"
              label="Student answer"
              placeholder="Paste or write the response to assess…"
              multiline minRows={5} maxRows={8} fullWidth
              value={student} onChange={(event) => setStudent(event.target.value)}
              slotProps={{ htmlInput: { maxLength: 2000, "aria-label": "Student answer" } }}
              helperText={`${student.length} / 2000 characters`}
            />

            <div className="run-row">
              <FormControl className="score-select" size="small">
                <InputLabel id="max-score-label">Maximum score</InputLabel>
                <Select labelId="max-score-label" value={maxScore} label="Maximum score" onChange={(event) => setMaxScore(Number(event.target.value))}>
                  {[1, 2, 5, 10, 20].map((score) => <MenuItem key={score} value={score}>{score} points</MenuItem>)}
                </Select>
              </FormControl>
              <Button
                className="grade-button"
                variant="contained"
                disableElevation
                disabled={loading || !reference.trim() || !student.trim()}
                onClick={gradeAnswer}
              >
                {loading ? <><CircularProgress size={17} color="inherit" /> <span>Comparing…</span></> : "Compare answers"}
              </Button>
            </div>
          </div>

          <aside className="result-column" aria-live="polite">
            <div className="result-heading">
              <span className="result-icon" aria-hidden="true"><span /></span>
              <div><h2>Assessment</h2><p>{result ? "Comparison complete" : "Your result will appear here"}</p></div>
            </div>

            {error ? (
              <Alert severity="error" className="error-alert">{error}</Alert>
            ) : result ? (
              <>
                <div className="score-display">
                  <span className="result-label">Similarity</span>
                  <div className="score-number">{similarityPercent}<span>%</span></div>
                  <div className="meter-track" role="progressbar" aria-label="Answer similarity" aria-valuenow={similarityPercent} aria-valuemin={0} aria-valuemax={100}>
                    <div className="meter-fill" style={{ width: `${similarityPercent}%` }} />
                  </div>
                  <div className="meter-labels"><span>Low overlap</span><span>Strong overlap</span></div>
                </div>
                <div className="awarded-score">
                  <span>Score awarded</span>
                  <strong>{result.final_score}<small> / {maxScore}</small></strong>
                </div>
                <p className="result-footnote">Similarity reflects shared meaning, not exact word choice. Use the score as a guide for review.</p>
              </>
            ) : (
              <div className="empty-result">
                <div className="empty-rule"><span /><span /><span /></div>
                <p>Once both answers are ready, run a comparison to see how closely their meaning aligns.</p>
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
