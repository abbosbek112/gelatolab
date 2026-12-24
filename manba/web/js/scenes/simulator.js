import { $, $$, t, fmt, int, pct, hbars, segmented } from '../lib/ui.js';
import { predictRegression, predictProba, argmax } from '../lib/models.js';

export function initSimulator(R) {
  const reg = R.regression;
  const c = R.classification;
  const names = c.class_names;
  const bestKey = reg.best_degree === 1 ? 'linear' : `poly${reg.best_degree}`;
  const best = reg.models.find((m) => m.key === bestKey);
  const inputs = { t: $('#sim-t'), h: $('#sim-h'), r: $('#sim-r'), w: $('#sim-w') };
  inputs.t.min = Math.ceil(R.ranges.Temperature[0]);
  inputs.t.max = Math.floor(R.ranges.Temperature[1]);
  let classifiers = null;
  let timer = 0;

  const rainMap = Object.entries(R.audit.rain_map);
  $('#sim-rain').innerHTML = rainMap.map(([name, mm]) => `<button type="button" data-v="${mm}">${name[0].toUpperCase()}${name.slice(1)}</button>`).join('');
  const vector = () => [+inputs.t.value, +inputs.h.value, inputs.w.checked ? 1 : 0, +inputs.r.value];
  const classOf = (sales) => (sales <= c.thresholds[0] ? 0 : sales <= c.thresholds[1] ? 1 : 2);

  function regression() {
    const x = vector();
    $('#sim-t-out').textContent = fmt(x[0], 1);
    $('#sim-h-out').textContent = int(x[1]);
    $('#sim-r-out').textContent = fmt(x[3], 1);
    $$('#sim-rain button').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.v === x[3])));
    const value = predictRegression(reg.params[bestKey], x);
    $('#sim-value').textContent = int(value);
    $('#sim-range').innerHTML = `${best.label} (GridSearchCV tanlovi). Testdagi o‘rtacha xato ±${int(best.test.mae)}. Bu summa “${names[classOf(value)]}” oralig‘iga tushadi.`;
    $('#sim-regs').innerHTML = `<p class="sim-label">Boshqa regressiya modellari</p>` + reg.models.filter((m) => m.key !== bestKey).map((m) =>
      `<div class="stat-row"><span>${m.label}</span><output>${int(predictRegression(reg.params[m.key], x))}</output></div>`).join('');
  }

  function classification() {
    const box = $('#sim-classes');
    if (!classifiers) return;
    const x = vector();
    const results = c.models.map((m) => ({ model: m, proba: predictProba(m.key, classifiers[m.key], x) }));
    const winner = results.find((r) => r.model.key === c.best);
    const votes = results.map((r) => argmax(r.proba));
    const agree = votes.every((v) => v === votes[0]);
    box.innerHTML = `<p class="sim-label">Savdo toifasi (${winner.model.label})</p><p class="vote">${names[argmax(winner.proba)]} savdo kuni</p>
      <p class="note">${agree ? 'Uchala tasniflagich bir xil fikrda.' : 'Modellar kelishmadi: bu nuqta klasslar chegarasiga yaqin.'}</p>`
      + results.map((r) => `<div class="group"><b>${r.model.label}: ${names[argmax(r.proba)]}</b>${hbars(r.proba.map((p, i) => ({ label: names[i], value: p, color: ['var(--c-low)', 'var(--c-mid)', 'var(--c-high)'][i] })), { max: 1, format: (v) => pct(v, 0) })}</div>`).join('');
  }

  const update = () => {
    regression();
    clearTimeout(timer);
    timer = setTimeout(classification, 60);
  };
  $('#sim-form').addEventListener('input', update);
  segmented($('#sim-rain'), (v) => { inputs.r.value = v; update(); });

  // The tree ensembles and KNN training rows are only fetched when this scene is near.
  async function loadModels() {
    $('#sim-classes').innerHTML = '<p class="sim-label">Tasniflash modellari yuklanmoqda…</p>';
    try {
      const response = await fetch('data/models.json');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      classifiers = (await response.json()).classifiers;
      classification();
    } catch (error) {
      $('#sim-classes').innerHTML = `<p>models.json yuklanmadi (${error.message}). Sahifani lokal server orqali oching va yangilang.</p>`;
    }
  }
  const watcher = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) { watcher.disconnect(); loadModels(); }
  }, { rootMargin: '600px' });
  watcher.observe($('#s6'));

  const meta = R.meta;
  $('#foot').innerHTML = `Barcha sonlar ml/train_and_export.py chiqargan results.json dan olinadi. Python ${meta.python}, scikit-learn ${meta.sklearn}, pandas ${meta.pandas}, seed ${meta.seed}. Train ${int(R.cleaning.train_clean)} qator, test ${int(R.cleaning.test_clean)} qator. Yomg‘ir kategoriyalarining mm qiymati (${rainMap.map(([k, v]) => `${k}=${v}`).join(', ')}) bizning farazimiz.`;
  regression();
}
