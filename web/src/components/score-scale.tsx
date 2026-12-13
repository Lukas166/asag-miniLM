type ScoreScaleProps = { minilm: number; deberta: number; maxScore: number };

// A gap of one point on a 0-5 scale is large enough to check the answer manually.
const DISAGREEMENT_SHARE = 0.2;

const formatScore = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;

export function modelsDisagree(minilm: number, deberta: number, maxScore: number): boolean {
  return Math.abs(minilm - deberta) >= DISAGREEMENT_SHARE * maxScore;
}

export function agreementText(minilm: number, deberta: number, maxScore: number): string {
  const gap = Math.abs(minilm - deberta);
  if (gap === 0) return "Both models give the same score.";
  const points = `${formatScore(gap)} ${gap === 1 ? "point" : "points"}`;
  return modelsDisagree(minilm, deberta, maxScore)
    ? `The models differ by ${points}. Review this answer manually.`
    : `The models differ by ${points}.`;
}

export function ScoreScale({ minilm, deberta, maxScore }: ScoreScaleProps) {
  const position = (score: number) => `${(score / maxScore) * 100}%`;
  return (
    <div className="score-scale">
      <div
        className="score-scale-track"
        role="img"
        aria-label={`MiniLM ${formatScore(minilm)} and DeBERTa-v3 ${formatScore(deberta)} out of ${maxScore}`}
      >
        <span className="score-marker score-marker-deberta" style={{ left: position(deberta) }} title={`DeBERTa-v3: ${formatScore(deberta)}`} />
        <span className="score-marker score-marker-minilm" style={{ left: position(minilm) }} title={`MiniLM: ${formatScore(minilm)}`} />
      </div>
      <div className="score-scale-axis"><span>0</span><span>{maxScore}</span></div>
      <span className="chart-legend">
        <span><span className="swatch swatch-dot" />MiniLM</span>
        <span><span className="swatch swatch-ring" />DeBERTa-v3</span>
      </span>
      <p className={modelsDisagree(minilm, deberta, maxScore) ? "review-note" : "explanation-text"}>
        {agreementText(minilm, deberta, maxScore)}
      </p>
    </div>
  );
}
