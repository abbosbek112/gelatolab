import { $, $$, t, fmt, int, chart, polyline, segmented, hbars } from '../lib/ui.js';

export function initArena(R) {
  const models = R.regression.models;
  let selected = 'poly2';
  let metric = 'rmse';
  const current = () => models.find((m) => m.key === selected);
  const digits = (k) => (k === 'mse' ? 0 : 1);

  const low = (get) => Math.min(...models.map(get));
  const best = Object.fromEntries(['mae', 'mse', 'rmse'].flatMap((k) => [
    [`cv_${k}`, low((m) => m.cv[k].mean)], [`test_${k}`, low((m) => m.test[k])]]));

  function table() {
    const cell = (value, key, d, std) => `<td class="${value === best[key] ? 'best' : ''}">${fmt(value, d)}${std === undefined ? '' : `<small>± ${fmt(std, d)}</small>`}</td>`;
    $('#arena-table').innerHTML = `<thead><tr><th>Model</th><th>Hadlar</th><th>CV MAE</th><th>CV MSE</th><th>CV RMSE</th><th>Test MAE</th><th>Test MSE</th><th>Test RMSE</th><th>Test R²</th></tr></thead><tbody>${models.map((m) => `<tr data-key="${m.key}" tabindex="0" class="${m.key === selected ? 'on' : ''}"><td>${m.label}</td><td>${m.terms}</td>${['mae', 'mse', 'rmse'].map((k) => cell(m.cv[k].mean, `cv_${k}`, digits(k), m.cv[k].std)).join('')}${['mae', 'mse', 'rmse'].map((k) => cell(m.test[k], `test_${k}`, digits(k))).join('')}<td>${fmt(m.test.r2, 4)}</td></tr>`).join('')}</tbody>`;
  }

  function bars() {
    const max = Math.max(...models.map((m) => Math.max(m.cv[metric].mean, m.test[metric])));
    const group = (title, get) => `<div class="group"><b>${title}</b>${hbars(models.map((m) => ({ label: m.label, value: get(m), color: m.key === selected ? 'var(--c-err)' : 'var(--c-fit)' })), { max, digits: digits(metric) })}</div>`;
    $('#arena-bars').innerHTML = group(`5-Fold CV ${metric.toUpperCase()} (o‘rtacha)`, (m) => m.cv[metric].mean)
      + group(`Hold-out test ${metric.toUpperCase()}`, (m) => m.test[metric])
      + `<p class="note">Fold qiymatlari (${current().label}): ${current().cv[metric].folds.map((v) => fmt(v, digits(metric))).join(', ')}</p>`;
  }

  const bias = chart($('#arena-bias'), ({ ctx, color, axes }) => {
    const rows = current().residual_by_temp;
    const linear = models[0].residual_by_temp;
    const limit = Math.max(...linear.map((r) => Math.abs(r.mean))) * 1.1;
    const a = axes({ x: [-5, 42], y: [-limit, limit], xLabel: 'Harorat, °C' });
    polyline(ctx, [[a.left, a.Y(0)], [a.right, a.Y(0)]], color('--ink'), 1);
    rows.forEach((r) => {
      ctx.fillStyle = color(r.mean > 0 ? '--c-err' : '--c-fit');
      ctx.fillRect(a.X(r.from) + 2, Math.min(a.Y(0), a.Y(r.mean)), Math.max(2, a.X(r.from + 5) - a.X(r.from) - 4), Math.max(1.5, Math.abs(a.Y(r.mean) - a.Y(0))));
    });
  });

  const scatter = chart($('#arena-resid'), ({ ctx, color, axes }) => {
    const a = axes({ x: [200, 2000], y: [-620, 620], xLabel: 'Bashorat', yLabel: 'y − ŷ' });
    ctx.save(); a.clip();
    ctx.fillStyle = color('--c-fit'); ctx.globalAlpha = 0.45;
    current().residuals.forEach(([x, y]) => ctx.fillRect(a.X(x) - 1.5, a.Y(y) - 1.5, 3, 3));
    ctx.globalAlpha = 1;
    polyline(ctx, [[a.left, a.Y(0)], [a.right, a.Y(0)]], color('--c-err'), 1.5);
    ctx.restore();
  });

  const hist = chart($('#arena-hist'), ({ ctx, color, axes }) => {
    const { edges, counts } = current().residual_hist;
    const max = Math.max(...models.flatMap((m) => m.residual_hist.counts)) * 1.08;
    const a = axes({ x: [edges[0], edges[edges.length - 1]], y: [0, max], xLabel: 'Residual', yLabel: 'Qatorlar' });
    ctx.fillStyle = color('--c-fit');
    counts.forEach((c, i) => ctx.fillRect(a.X(edges[i]) + 1, a.Y(c), a.X(edges[i + 1]) - a.X(edges[i]) - 2, a.Y(0) - a.Y(c)));
  });

  function biasNote() {
    $('#arena-bias-note').innerHTML = selected === 'linear' ? t(
      'Chiziqli model ba’zi haroratlarda doim past, boshqalarida doim yuqori bashorat qiladi.',
      'Residual o‘rtachasi haroratga qarab tizimli o‘zgaradi: model shakli noto‘g‘ri (high bias).') : t(
      'Ustunlar nolga qancha yaqin bo‘lsa, model har bir haroratda shuncha adolatli. Linear qatorini bosib solishtiring.',
      'Nolga yaqin va tuzilmasiz o‘rtacha residual egri bog‘liqlik ushlanganini ko‘rsatadi. Shkala Linear bo‘yicha qotirilgan.');
  }

  const rows = R.regression.fe_ablation;
  const base = rows[0].cv_rmse;
  const winner = rows.slice(1).reduce((a, b) => (a.cv_rmse < b.cv_rmse ? a : b));
  $('#arena-ablation').innerHTML = hbars(rows.map((r) => ({ label: r.added === '—' ? 'T², T³, T×Rain' : `+ ${r.added}`, value: r.cv_rmse, color: r === winner ? 'var(--c-err)' : 'var(--c-fit)' })), { digits: 2 })
    + `<p class="note">${t(
      `Qo‘lda yaratilgan belgilar Polynomial 2 dan zaifroq. Eng katta yetishmayotgan qism: ${winner.added}. U qo‘shilsa CV RMSE ${fmt(base, 1)} dan ${fmt(winner.cv_rmse, 1)} ga tushadi.`,
      `FE (T², T³, T×Rain) Poly-2 ga yutqazadi, chunki kerakli o‘zaro ta’sirlarning hammasini o‘z ichiga olmaydi. Ablation (CV, train): ${winner.added} qo‘shilganda ${fmt(base, 2)} → ${fmt(winner.cv_rmse, 2)}.`)}</p>`;

  const linear = models[0];
  const two = models.find((m) => m.key === 'poly2');
  $('#arena-dirty').innerHTML = t(
    `Testdagi sun’iy cho‘qqilar qoldirilsa, Poly-2 ning RMSE si ${fmt(two.test.rmse, 1)} dan ${fmt(two.test_with_outliers.rmse, 1)} ga chiqadi. MAE esa ${fmt(two.test.mae, 1)} dan ${fmt(two.test_with_outliers.mae, 1)} ga. Hech bir model tasodifiy cho‘qqini oldindan bila olmaydi.`,
    `Filtrsiz testda (n=${int(two.test_with_outliers.n)}) Poly-2: RMSE ${fmt(two.test.rmse, 1)} → ${fmt(two.test_with_outliers.rmse, 1)}, MAE ${fmt(two.test.mae, 1)} → ${fmt(two.test_with_outliers.mae, 1)}; Linear RMSE ${fmt(linear.test_with_outliers.rmse, 1)}. Toza test metrikasi train’da o‘rganilgan fence bilan filtrlangan, shuning uchun ikkala natija ham ko‘rsatiladi.`);

  const refresh = () => { table(); bars(); biasNote(); bias(); scatter(); hist(); };
  const pick = (e) => {
    const row = e.target.closest('tr[data-key]');
    if (!row || (e.type === 'keydown' && e.key !== 'Enter' && e.key !== ' ')) return;
    e.preventDefault();
    selected = row.dataset.key;
    refresh();
    if (e.type === 'keydown') $$('#arena-table tr[data-key]').find((r) => r.dataset.key === selected)?.focus();
  };
  $('#arena-table').addEventListener('click', pick);
  $('#arena-table').addEventListener('keydown', pick);
  segmented($('#arena-metric'), (v) => { metric = v; bars(); });
  refresh();
  initFoldLens(R);
}

function initFoldLens(R) {
  const lens = R.regression.fold_lens;
  if (!lens) return;
  const select = $('#lens-model');
  const slider = $('#lens-temp');
  const tempOut = $('#lens-t-out');
  const readout = $('#lens-readout');
  if (!select || !slider) return;

  select.innerHTML = R.regression.models
    .filter((m) => lens.models[m.key])
    .map((m) => `<option value="${m.key}"${m.key === 'poly2' ? ' selected' : ''}>${m.label}</option>`)
    .join('');

  let modelKey = select.value || 'poly2';
  let mode = 'clean';
  let temp = Number(slider.value);

  const foldColors = ['#8c6239', '#a67647', '#b88652', '#704b29', '#c99762'];
  const updateReadout = () => {
    const idx = Math.max(0, Math.min(lens.temps.length - 1, Math.round(temp - lens.temps[0])));
    const curves = lens.models[modelKey][mode];
    const vals = curves.map((c) => c[idx]);
    const spread = Math.max(...vals) - Math.min(...vals);
    tempOut.textContent = `${lens.temps[idx]}°C`;
    readout.innerHTML = `Harorat <b>${lens.temps[idx]}°C</b> da 5 ta fold bashorati: `
      + vals.map((v, i) => `F${i + 1}: $${int(Math.round(v))}`).join(' · ')
      + ` → tarqoqlik (max-min): <b>$${fmt(spread, 1)}</b>`;
  };

  const drawLens = chart($('#lens-canvas'), ({ ctx, color, axes }) => {
    const curves = lens.models[modelKey][mode];
    const maxY = Math.max(2500, Math.ceil(Math.max(...curves.flat()) / 500) * 500);
    const a = axes({
      x: [lens.temps[0], lens.temps[lens.temps.length - 1]],
      y: [0, maxY],
      xLabel: 'Harorat, °C',
      yLabel: 'Savdo ($)',
    });
    curves.forEach((ys, i) => {
      const pts = lens.temps.map((x, j) => [a.X(x), a.Y(ys[j])]);
      polyline(ctx, pts, foldColors[i % foldColors.length], 2);
    });
    const idx = Math.max(0, Math.min(lens.temps.length - 1, Math.round(temp - lens.temps[0])));
    const xPos = a.X(lens.temps[idx]);
    ctx.save();
    ctx.strokeStyle = color('--ink');
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(xPos, a.top);
    ctx.lineTo(xPos, a.bottom);
    ctx.stroke();
    ctx.restore();
    curves.forEach((ys, i) => {
      ctx.beginPath();
      ctx.arc(xPos, a.Y(ys[idx]), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = foldColors[i % foldColors.length];
      ctx.fill();
      ctx.strokeStyle = color('--ink');
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });
  });

  const render = () => {
    updateReadout();
    drawLens();
  };

  select.addEventListener('change', () => { modelKey = select.value; render(); });
  segmented($('#lens-mode'), (v) => { mode = v; render(); });
  slider.addEventListener('input', () => { temp = Number(slider.value); render(); });

  const canvas = $('#lens-canvas');
  const scrub = (e) => {
    const rect = canvas.getBoundingClientRect();
    const padL = 62, padR = 20;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR)));
    temp = Math.round(lens.temps[0] + ratio * (lens.temps[lens.temps.length - 1] - lens.temps[0]));
    slider.value = String(temp);
    render();
  };
  canvas.addEventListener('pointermove', (e) => { if (e.buttons || e.pointerType === 'mouse') scrub(e); });
  canvas.addEventListener('pointerdown', scrub);

  render();
}
