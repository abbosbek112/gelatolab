// Live metrics for hand-driven curves over [[x, y], ...].
export function curveMetrics(points, predict) {
  const n = points.length;
  const abs = new Float64Array(n);
  let sumAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.abs(points[i][1] - predict(points[i][0]));
    abs[i] = e;
    sumAbs += e;
    sumSq += e * e;
  }
  // How much of each loss the 1% largest errors are responsible for.
  abs.sort();
  let topAbs = 0;
  let topSq = 0;
  for (let i = n - Math.ceil(n / 100); i < n; i++) {
    topAbs += abs[i];
    topSq += abs[i] * abs[i];
  }
  return {
    n,
    mae: sumAbs / n,
    mse: sumSq / n,
    rmse: Math.sqrt(sumSq / n),
    topShareAbs: topAbs / sumAbs,
    topShareSq: topSq / sumSq,
  };
}

export function lineMetrics(points, w, b) {
  return curveMetrics(points, (x) => w * x + b);
}

export function polyMetrics(points, a, w, b) {
  return curveMetrics(points, (x) => a * x * x + w * x + b);
}
