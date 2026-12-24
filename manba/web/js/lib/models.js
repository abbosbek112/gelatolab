// Browser-side inference for the exported scikit-learn models.
// ml/parity.mjs verifies that these functions reproduce sklearn outputs.

const fill = (x, medians) => x.map((v, i) => (v === null || Number.isNaN(v) ? medians[i] : v));

export function predictRegression(params, x) {
  const v = fill(x, params.medians);
  let out = params.intercept;
  params.powers.forEach((powers, i) => {
    let term = params.coef[i];
    for (let j = 0; j < powers.length; j++) if (powers[j]) term *= v[j] ** powers[j];
    out += term;
  });
  return out;
}

function treeProba(tree, x) {
  let node = 0;
  while (tree.l[node] !== -1) {
    // sklearn trees compare float32 inputs against float64 thresholds.
    node = Math.fround(x[tree.f[node]]) <= tree.th[node] ? tree.l[node] : tree.r[node];
  }
  return tree.p[node];
}

function forestProba(model, x) {
  const v = fill(x, model.medians);
  const sum = [0, 0, 0];
  for (const tree of model.trees) treeProba(tree, v).forEach((p, i) => (sum[i] += p));
  return sum.map((s) => s / model.trees.length);
}

function knnProba(model, x) {
  const z = fill(x, model.medians).map((v, i) => (v - model.mean[i]) / model.scale[i]);
  const dim = z.length;
  const nearest = []; // ascending [distance², label], at most k entries
  for (let row = 0; row < model.y.length; row++) {
    let d = 0;
    for (let j = 0; j < dim; j++) d += (z[j] - model.X[row * dim + j]) ** 2;
    if (nearest.length === model.k && d >= nearest[model.k - 1][0]) continue;
    let at = nearest.length;
    while (at > 0 && nearest[at - 1][0] > d) at--;
    nearest.splice(at, 0, [d, model.y[row]]);
    if (nearest.length > model.k) nearest.pop();
  }
  const votes = [0, 0, 0];
  const exact = nearest.filter(([d]) => d < 1e-9);
  for (const [d, label] of exact.length && model.weights === 'distance' ? exact : nearest) {
    votes[label] += model.weights === 'distance' && !exact.length ? 1 / Math.sqrt(d) : 1;
  }
  const total = votes[0] + votes[1] + votes[2];
  return votes.map((v) => v / total);
}

export function predictProba(key, model, x) {
  return key === 'knn' ? knnProba(model, x) : forestProba(model, x);
}

export const argmax = (a) => a.indexOf(Math.max(...a));
