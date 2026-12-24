// Browser inference and live metrics must match scikit-learn.  node ml/parity.mjs
import { readFileSync } from 'node:fs';
import { predictRegression, predictProba, argmax } from '../web/js/lib/models.js';
import { lineMetrics } from '../web/js/lib/metrics.js';

const load = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
const cases = load('./parity_cases.json');
const results = load('../web/data/results.json');
const models = load('../web/data/models.json').classifiers;
let failed = false;

for (const [key, expected] of Object.entries(cases.regression)) {
  const worst = Math.max(...cases.inputs.map((x, i) =>
    Math.abs(predictRegression(results.regression.params[key], x) - expected[i])));
  console.log(`regression ${key.padEnd(7)} max |diff| = ${worst.toExponential(2)}`);
  if (worst > 1e-3) failed = true;
}

for (const [key, expected] of Object.entries(cases.classification)) {
  let labels = 0;
  let worst = 0;
  cases.inputs.forEach((x, i) => {
    const proba = predictProba(key, models[key], x);
    if (argmax(proba) !== argmax(expected[i])) labels++;
    proba.forEach((p, j) => (worst = Math.max(worst, Math.abs(p - expected[i][j]))));
  });
  console.log(`classify   ${key.padEnd(7)} label mismatches = ${labels}/${cases.inputs.length}, max |proba diff| = ${worst.toExponential(2)}`);
  if (labels > 0 || worst > 1e-3) failed = true;
}

for (const key of ['raw', 'clean']) {
  const { fit, points } = results.lab[key];
  const live = lineMetrics(points, fit.w, fit.b);
  const worst = Math.max(...['mae', 'mse', 'rmse'].map((m) => Math.abs(live[m] / fit[m] - 1)));
  console.log(`lab        ${key.padEnd(7)} n=${live.n}/${fit.n}, max relative metric diff = ${worst.toExponential(2)}`);
  if (worst > 1e-4 || live.n !== fit.n) failed = true;
}

console.log(failed ? 'PARITY FAILED' : 'PARITY OK');
process.exit(failed ? 1 : 0);
