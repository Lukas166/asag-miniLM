import { Fragment, useEffect, useRef, useState, type PointerEvent } from "react";
import { Button, Dialog, DialogActions, DialogContent, DialogTitle } from "@mui/material";
import { ScoreScale } from "@/components/score-scale";

type Curve = { similarity: number[]; score: number[] };
type ScoreBand = { similarity: number[]; low: number[]; high: number[]; neighbors: number };
type WordEffect = { word: string; effect: number };

export type Explanation = {
  calibration: Curve;
  typical_scores: ScoreBand | null;
  word_effects: WordEffect[];
};

type WhyThisScoreProps = {
  explanation: Explanation | null;
  similarity: number;
  minilmScore: number;
  debertaScore: number;
  maxScore: number;
};

const formatScore = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;

export function isExplanation(value: unknown): value is Explanation {
  const data = value as Partial<Explanation> | null;
  return Array.isArray(data?.calibration?.similarity)
    && Array.isArray(data?.calibration?.score)
    && Array.isArray(data?.word_effects);
}

/** Linear interpolation, held constant outside the given points (like numpy.interp). */
function interpolate(x: number, xs: number[], ys: number[]): number {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i += 1) {
    if (x <= xs[i]) {
      const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
      return ys[i - 1] + t * (ys[i] - ys[i - 1]);
    }
  }
  return ys[ys.length - 1];
}

/** Button that opens the MiniLM explanation and the comparison with the baseline. */
export function WhyThisScore({ explanation, similarity, minilmScore, debertaScore, maxScore }: WhyThisScoreProps) {
  const [open, setOpen] = useState(false);
  const band = explanation?.typical_scores ?? null;
  return (
    <>
      <Button className="why-button" onClick={() => setOpen(true)}>Why this score?</Button>
      <Dialog
        className="why-dialog"
        open={open}
        onClose={() => setOpen(false)}
        maxWidth="sm"
        fullWidth
        aria-labelledby="why-dialog-title"
      >
        <DialogTitle id="why-dialog-title">Why this score?</DialogTitle>
        <DialogContent dividers>
          {explanation && (
            <section className="why-section">
              <h3>Fine-tuned MiniLM</h3>
              <CalibrationChart
                curve={explanation.calibration}
                band={band}
                similarity={similarity}
                finalScore={minilmScore}
                maxScore={maxScore}
              />
              {band && (
                <p className="explanation-text">
                  The {band.neighbors} test answers closest to this similarity were graded{" "}
                  {formatScore(interpolate(similarity, band.similarity, band.low))}–
                  {formatScore(interpolate(similarity, band.similarity, band.high))} / {maxScore} by
                  instructors (middle 50%).
                </p>
              )}
              <WordEffects effects={explanation.word_effects} />
            </section>
          )}
          <section className="why-section">
            <h3>Compared with the DeBERTa-v3 baseline</h3>
            <ScoreScale minilm={minilmScore} deberta={debertaScore} maxScore={maxScore} />
          </section>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)}>Close</Button>
        </DialogActions>
      </Dialog>
    </>
  );
}

// ---------------------------------------------------------------------------
// Calibration chart: similarity on x, score on y
// ---------------------------------------------------------------------------

const HEIGHT = 200;
const PAD = { top: 8, right: 10, bottom: 34, left: 30 };
const X_TICKS = [0, 0.25, 0.5, 0.75, 1];

type CalibrationChartProps = {
  curve: Curve;
  band: ScoreBand | null;
  similarity: number;
  finalScore: number;
  maxScore: number;
};

function CalibrationChart({ curve, band, similarity, finalScore, maxScore }: CalibrationChartProps) {
  const frame = useRef<HTMLElement>(null);
  const [width, setWidth] = useState(480);
  const [hovered, setHovered] = useState<number | null>(null);

  // Draw at the real width so the labels keep their font size in the dialog and on phones.
  useEffect(() => {
    const element = frame.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(entry.contentRect.width);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const plotWidth = width - PAD.left - PAD.right;
  const x = (value: number) => PAD.left + value * plotWidth;
  const y = (score: number) => HEIGHT - PAD.bottom - (score / maxScore) * (HEIGHT - PAD.top - PAD.bottom);
  const points = (xs: number[], ys: number[]) => xs.map((value, i) => `${x(value)},${y(ys[i])}`).join(" ");
  const scoreAt = (value: number) => interpolate(value, curve.similarity, curve.score);
  const calibrated = scoreAt(similarity);

  function trackPointer(event: PointerEvent<SVGSVGElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    setHovered(Math.min(1, Math.max(0, (event.clientX - box.left - PAD.left) / plotWidth)));
  }

  return (
    <figure className="calibration-chart" ref={frame}>
      <svg
        viewBox={`0 0 ${width} ${HEIGHT}`}
        role="img"
        aria-label={`Calibration curve. Similarity ${similarity.toFixed(2)} maps to a score of ${formatScore(calibrated)} out of ${maxScore}.`}
        onPointerMove={trackPointer}
        onPointerLeave={() => setHovered(null)}
      >
        {[0, maxScore / 2, maxScore].map((tick) => (
          <g key={tick}>
            <line className="chart-grid" x1={PAD.left} x2={width - PAD.right} y1={y(tick)} y2={y(tick)} />
            <text className="chart-tick" x={PAD.left - 6} y={y(tick)} textAnchor="end" dominantBaseline="middle">{formatScore(tick)}</text>
          </g>
        ))}
        {X_TICKS.map((tick) => (
          <text key={tick} className="chart-tick" x={x(tick)} y={HEIGHT - PAD.bottom + 15} textAnchor="middle">{tick}</text>
        ))}
        <text className="chart-tick" x={x(0.5)} y={HEIGHT - 2} textAnchor="middle">Cosine similarity</text>
        {band && (
          <polygon
            className="chart-band"
            points={`${points(band.similarity, band.low)} ${points([...band.similarity].reverse(), [...band.high].reverse())}`}
          />
        )}
        <polyline className="chart-curve" points={points(curve.similarity, curve.score)} />
        {hovered !== null && (
          <g className="chart-hover">
            <line x1={x(hovered)} x2={x(hovered)} y1={PAD.top} y2={HEIGHT - PAD.bottom} />
            <circle cx={x(hovered)} cy={y(scoreAt(hovered))} r={3.5} />
          </g>
        )}
        <circle className="chart-point" cx={x(similarity)} cy={y(calibrated)} r={5} />
      </svg>
      <figcaption>
        <p className="chart-readout">
          {hovered === null
            ? `This answer: similarity ${similarity.toFixed(2)} → ${formatScore(calibrated)}, shown as ${formatScore(finalScore)} / ${maxScore}`
            : `Similarity ${hovered.toFixed(2)} → ${formatScore(scoreAt(hovered))} / ${maxScore}`}
        </p>
        <span className="chart-legend">
          <span><span className="swatch swatch-line" />Calibrated score</span>
          {band && <span><span className="swatch swatch-band" />Instructor scores, middle 50%</span>}
          <span><span className="swatch swatch-dot" />This answer</span>
        </span>
      </figcaption>
    </figure>
  );
}

// ---------------------------------------------------------------------------
// Word effects: how much the similarity drops when a word is left out
// ---------------------------------------------------------------------------

// Words below this share of the strongest effect are left unhighlighted to avoid noise.
const MIN_HIGHLIGHT = 0.25;

function WordEffects({ effects }: { effects: WordEffect[] }) {
  if (effects.length === 0) {
    return <p className="explanation-text">Word highlights are not available for this answer length.</p>;
  }
  const strongest = Math.max(...effects.map((item) => item.effect), 0);
  return (
    <div className="word-effects">
      <span className="explanation-label">Words that raise the similarity</span>
      <p className="word-effects-text">
        {effects.map((item, index) => {
          const weight = strongest > 0 ? item.effect / strongest : 0;
          const change = item.effect >= 0 ? "lowers" : "raises";
          return (
            <Fragment key={index}>
              {index > 0 && " "}
              <span
                className={weight >= MIN_HIGHLIGHT ? "word-effect" : undefined}
                style={weight >= MIN_HIGHLIGHT ? { backgroundColor: `rgba(40, 86, 216, ${(weight * 0.3).toFixed(3)})` } : undefined}
                title={`Leaving this word out ${change} the similarity by ${Math.abs(item.effect).toFixed(3)}`}
              >
                {item.word}
              </span>
            </Fragment>
          );
        })}
      </p>
      <p className="explanation-text">
        Darker words lower the similarity more when they are left out. This is an approximation,
        not the model&apos;s reasoning.
      </p>
    </div>
  );
}
