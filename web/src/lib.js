// Pure functions for model post-processing and input checks (unit tested).
export function toScores(logits, activation, thresholds) {
  if (activation === "softmax") {
    const max = Math.max(...logits), e = logits.map(v => Math.exp(v - max)), sum = e.reduce((a, b) => a + b);
    return e.map(v => v / sum);
  }
  return logits.map((v, i) => {
    const p = 1 / (1 + Math.exp(-v)), t = thresholds?.[i];
    return t == null ? p : p < t ? p / (2 * t) : 1 - (1 - p) / (2 * (1 - t)); // 0.5 = operating point
  });
}

// Heuristic only: radiographs are grey and have visible contrast. Not an out-of-distribution detector.
export function inputWarnings(rgba, width, height) {
  const n = rgba.length / 4;
  let colour = 0, sum = 0, sq = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2], y = (r + g + b) / 3;
    colour += Math.max(r, g, b) - Math.min(r, g, b);
    sum += y; sq += y * y;
  }
  const out = [];
  if (colour / n > 12) out.push("This image has colour, so it may not be a radiograph.");
  if (Math.sqrt(Math.max(0, sq / n - (sum / n) ** 2)) < 25) out.push("Contrast is very low.");
  if (Math.min(width, height) < 224) out.push("Resolution is below the model input of 224 px.");
  return out;
}

export const spread = runs => runs[0].map((_, i) => {
  const v = runs.map(r => r[i]);
  return { min: Math.min(...v), max: Math.max(...v), flips: v.some(x => x >= 0.5) && v.some(x => x < 0.5) };
});
