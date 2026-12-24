import { $, $$, t, fmt, int, pct, chart, polyline, hbars } from '../lib/ui.js';

const PARAM_NAMES = { max_depth: 'max_depth', min_samples_leaf: 'min_samples_leaf', n_neighbors: 'n_neighbors', weights: 'weights', n_estimators: 'n_estimators' };
const showParams = (p) => Object.entries(p).map(([k, v]) => `${PARAM_NAMES[k] ?? k}=${v ?? 'None'}`).join(', ');

export function initClassify(R) {
  const c = R.classification;
  const [low, high] = c.thresholds;
  const names = c.class_names;
  let selected = c.best;
  let cell = [0, 0];
  const model = () => c.models.find((m) => m.key === selected);

  $('#clf-lead').innerHTML = t(
    `Kunlarni uch guruhga bo‘ldik: Past (${int(low)} gacha), O‘rta va Yuqori (${int(high)} dan ko‘p). Uch model qaysi guruh ekanini topishga harakat qiladi.`,
    `Klass chegaralari toza train tertillari: ${fmt(low, 1)} va ${fmt(high, 1)}. GridSearchCV + stratified 5-Fold, scoring = F1 macro. Majority baseline accuracy: ${pct(c.baseline.accuracy)}.`);

  function contenders() {
    $('#clf-contenders').innerHTML = c.models.map((m) => `<button data-key="${m.key}" aria-pressed="${m.key === selected}"><b>${m.label}</b><strong>${pct(m.test.accuracy)}</strong>test accuracy${m.key === c.best ? ', CV bo‘yicha eng yaxshi' : ''}<code>${showParams(m.best_params)}<br>CV F1 ${fmt(m.cv.f1.mean, 4)} ± ${fmt(m.cv.f1.std, 4)}<br>${m.candidates} kombinatsiya sinaldi</code></button>`).join('');
  }

  function bars() {
    $('#clf-bars').innerHTML = [['accuracy', 'Accuracy'], ['precision', 'Precision (macro)'], ['recall', 'Recall (macro)'], ['f1', 'F1 (macro)']].map(([k, title]) =>
      `<div class="group"><b>${title}</b>${hbars([...c.models.map((m) => ({ label: m.label, value: m.test[k], color: m.key === selected ? 'var(--c-fit)' : 'var(--c-low)' })), { label: 'Baseline', value: c.baseline[k], color: 'var(--muted)' }], { max: 1, format: (v) => pct(v) })}</div>`).join('');
  }

  function matrix() {
    const m = model().test.confusion;
    const percent = $('#clf-norm').checked;
    const totals = m.map((row) => row.reduce((a, b) => a + b, 0));
    $('#clf-matrix').innerHTML = `<div class="matrix"><span>haqiqiy ↓<br>bashorat →</span>${names.map((n) => `<span>${n}</span>`).join('')}${m.map((row, i) => `<span>${names[i]}</span>${row.map((v, j) => {
      const share = v / totals[i];
      const hue = i === j ? '181, 211, 104' : '255, 111, 145';
      return `<button data-i="${i}" data-j="${j}" aria-pressed="${cell[0] === i && cell[1] === j}" style="background:rgba(${hue},${(0.06 + share * 0.55).toFixed(2)})">${percent ? pct(share) : int(v)}</button>`;
    }).join('')}`).join('')}</div>`;
    const [i, j] = cell;
    $('#clf-cell').innerHTML = `Haqiqatda “${names[i]}” bo‘lgan ${int(totals[i])} kundan ${int(m[i][j])} tasi (${pct(m[i][j] / totals[i])}) “${names[j]}” deb bashorat qilindi: ${i === j ? 'to‘g‘ri javob.' : Math.abs(i - j) === 2 ? 'ikki pog‘onalik og‘ir xato.' : 'qo‘shni klass bilan adashish.'}`;
  }

  const curve = chart($('#clf-curve'), ({ ctx, color, axes }) => {
    const { rows } = model().curve;
    const values = rows.flatMap((r) => [r.cv, r.train]);
    const bottom = Math.min(...values) - 0.01, top = Math.max(...values) + 0.015;
    const a = axes({ x: [-0.4, rows.length - 0.6], y: [bottom, top], xTicks: rows.map((r, i) => ({ at: i, text: String(r.value) })), xLabel: model().curve.param, yLabel: 'F1 macro' });
    polyline(ctx, rows.map((r, i) => [a.X(i), a.Y(r.train)]), color('--muted'), 2, [6, 5]);
    polyline(ctx, rows.map((r, i) => [a.X(i), a.Y(r.cv)]), color('--c-fit'), 3);
    ctx.fillStyle = color('--c-fit');
    rows.forEach((r, i) => { ctx.beginPath(); ctx.arc(a.X(i), a.Y(r.cv), 4, 0, 7); ctx.fill(); });
    ctx.fillStyle = color('--muted'); ctx.textAlign = 'right';
    ctx.fillText('yashil: CV, punktir: train', a.right, a.top);
  });

  function details() {
    const m = model();
    $('#clf-curve-title').textContent = `${m.label}: GridSearchCV egri chizig‘i`;
    $('#clf-board').innerHTML = `<table class="data"><tr><th>Parametrlar</th><th>CV F1</th><th>± std</th><th>Train F1</th></tr>${m.leaderboard.map((r, i) => `<tr class="${i === 0 ? 'on' : ''}"><td>${showParams(r.params)}</td><td>${fmt(r.f1, 4)}</td><td>${fmt(r.std, 4)}</td><td>${fmt(r.train_f1, 4)}</td></tr>`).join('')}</table>`;
    $('#clf-classes').innerHTML = `<table class="data"><tr><th>Klass</th><th>Precision</th><th>Recall</th><th>F1</th><th>Test qatorlari</th></tr>${m.test.per_class.map((r, i) => `<tr><td>${names[i]}</td><td>${pct(r.precision)}</td><td>${pct(r.recall)}</td><td>${pct(r.f1)}</td><td>${int(r.support)}</td></tr>`).join('')}</table>
      <p class="note">CV (5-fold) — accuracy ${pct(m.cv.accuracy.mean)}, precision ${pct(m.cv.precision.mean)}, recall ${pct(m.cv.recall.mean)}, F1 ${pct(m.cv.f1.mean)}.</p>`;

    const gap = `<div class="stat-row"><span>Train F1 (to‘liq train)</span><output>${fmt(m.train.f1, 4)}</output></div><div class="stat-row"><span>CV F1</span><output>${fmt(m.cv.f1.mean, 4)}</output></div><div class="stat-row"><span>Test F1</span><output>${fmt(m.test.f1, 4)}</output></div>`;
    let extra;
    if (m.importances) {
      extra = hbars(Object.entries(m.importances).map(([k, v]) => ({ label: k, value: v, color: 'var(--c-fit)' })), { max: 1, format: (v) => pct(v) })
        + `<p class="note">${t('Model qaror qabul qilishda eng ko‘p haroratga tayanadi.', 'Impurity-based feature importance (train). Kardinalligi yuqori sonli belgilar foydasiga siljishi mumkin.')}</p>`;
    } else {
      extra = `<p class="note">${t(
        'KNN eng yaqin qo‘shni kunlarga qaraydi. weights=distance bo‘lsa, o‘qitishdagi har bir kun o‘zini o‘zi topadi, shuning uchun train bahosi sun’iy ravishda 100% chiqadi. Haqiqiy bahoni CV va test beradi.',
        'weights="distance" da train nuqtasi o‘ziga masofa 0 bilan qo‘shni bo‘ladi: train F1 = 1.0 overfitting o‘lchovi sifatida ma’nosiz. StandardScaler Pipeline ichida, har fold’da qayta fit qilinadi.')}</p>`;
    }
    $('#clf-extra').innerHTML = gap + `<div style="margin-top:18px">${extra}</div>`;
  }

  const refresh = () => { contenders(); bars(); matrix(); details(); curve(); };
  $('#clf-contenders').addEventListener('click', (e) => {
    const button = e.target.closest('button[data-key]');
    if (!button) return;
    selected = button.dataset.key;
    refresh();
    $$('#clf-contenders button').find((b) => b.dataset.key === selected)?.focus({ preventScroll: true });
  });
  $('#clf-matrix').addEventListener('click', (e) => {
    const button = e.target.closest('button[data-i]');
    if (button) { cell = [+button.dataset.i, +button.dataset.j]; matrix(); }
  });
  $('#clf-norm').addEventListener('change', matrix);
  refresh();
}
