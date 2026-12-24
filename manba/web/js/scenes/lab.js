import { $, t, fmt, int, pct, chart, polyline, segmented, hbars, reducedMotion } from '../lib/ui.js';
import { lineMetrics, polyMetrics } from '../lib/metrics.js';

const Y_MAX = 2500;

function fitQuadratic(points) {
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, sy0 = 0, sy1 = 0, sy2 = 0;
  for (let i = 0; i < points.length; i++) {
    const x = points[i][0], y = points[i][1], x2 = x * x;
    s0 += 1; s1 += x; s2 += x2; s3 += x2 * x; s4 += x2 * x2;
    sy0 += y; sy1 += x * y; sy2 += x2 * y;
  }
  const M = [[s4, s3, s2, sy2], [s3, s2, s1, sy1], [s2, s1, s0, sy0]];
  for (let i = 0; i < 3; i++) {
    let piv = i;
    for (let r = i + 1; r < 3; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    [M[i], M[piv]] = [M[piv], M[i]];
    for (let r = i + 1; r < 3; r++) {
      const f = M[r][i] / M[i][i];
      for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
    }
  }
  const b = M[2][3] / M[2][2];
  const w = (M[1][3] - M[1][2] * b) / M[1][1];
  const a = (M[0][3] - M[0][1] * w - M[0][2] * b) / M[0][0];
  return { a, w, b, ...polyMetrics(points, a, w, b) };
}

export function initLab(R) {
  const lab = R.lab;
  const polyFits = { clean: fitQuadratic(lab.clean.points), raw: fitQuadratic(lab.raw.points) };
  const state = { data: 'clean', kind: 'linear', a: 1.5, w: 5, b: 600 };
  const aEl = $('#lab-a');
  const w = $('#lab-w');
  const b = $('#lab-b');
  let metrics;
  let tween;

  // Evenly spaced subset used only for drawing residuals; metrics use every row.
  const residualSample = (points) => points.filter((_, i) => i % Math.ceil(points.length / 90) === 0);

  const predict = (x) => (state.kind === 'poly' ? state.a * x * x + state.w * x + state.b : state.w * x + state.b);

  const draw = chart($('#lab-canvas'), ({ ctx, color, axes }) => {
    const points = lab[state.data].points;
    const a = axes({ x: [-22, 62], y: [0, Y_MAX], xLabel: 'Harorat, °C', yLabel: 'Savdo' });
    ctx.save();
    a.clip();
    ctx.fillStyle = color('--muted');
    ctx.globalAlpha = 0.16;
    for (let i = 0; i < points.length; i += 2) {
      const [x, y] = points[i];
      if (y <= Y_MAX) ctx.fillRect(a.X(x) - 1.2, a.Y(y) - 1.2, 2.4, 2.4);
    }
    ctx.globalAlpha = 1;
    const showResiduals = $('#lab-resid').checked;
    const showSquares = $('#lab-squares').checked;
    residualSample(points).forEach(([x, y]) => {
      if (y > Y_MAX) return;
      const from = a.Y(y), to = a.Y(predict(x));
      if (showSquares) {
        const side = Math.abs(from - to);
        ctx.fillStyle = color('--c-err');
        ctx.globalAlpha = 0.09;
        ctx.fillRect(a.X(x), Math.min(from, to), side, side);
        ctx.globalAlpha = 1;
      }
      if (showResiduals) polyline(ctx, [[a.X(x), from], [a.X(x), to]], color('--c-err'), 1.1);
      ctx.fillStyle = color('--ink');
      ctx.beginPath(); ctx.arc(a.X(x), from, 2.4, 0, 7); ctx.fill();
    });
    if (state.kind === 'poly') {
      const curve = [];
      for (let x = -22; x <= 62; x += 0.5) curve.push([a.X(x), a.Y(predict(x))]);
      polyline(ctx, curve, color('--c-fit'), 3);
    } else {
      polyline(ctx, [[a.X(-22), a.Y(predict(-22))], [a.X(62), a.Y(predict(62))]], color('--c-fit'), 3);
    }
    // Values above the axis are pinned to the top edge instead of being hidden.
    ctx.fillStyle = color('--c-warn');
    points.forEach(([x, y]) => {
      if (y <= Y_MAX) return;
      ctx.beginPath(); ctx.moveTo(a.X(x), a.top); ctx.lineTo(a.X(x) - 6, a.top + 11); ctx.lineTo(a.X(x) + 6, a.top + 11); ctx.fill();
    });
    ctx.restore();
  });

  function update() {
    const points = lab[state.data].points;
    const isPoly = state.kind === 'poly';
    const fit = isPoly ? polyFits[state.data] : lab[state.data].fit;
    metrics = isPoly ? polyMetrics(points, state.a, state.w, state.b) : lineMetrics(points, state.w, state.b);
    $('#lab-a-wrap').hidden = !isPoly;
    $('#lab-opt').textContent = isPoly ? 'Optimal Polynomial Regression ni topish' : 'Optimal Linear Regression ni topish';
    aEl.value = state.a; w.value = state.w; b.value = state.b;
    $('#lab-a-out').textContent = fmt(state.a, 2);
    $('#lab-w-out').textContent = fmt(state.w, 2);
    $('#lab-b-out').textContent = fmt(state.b, 1);
    $('#lab-eq').textContent = isPoly
      ? `ŷ = ${fmt(state.a, 2)}·x² + ${fmt(state.w, 2)}·x + ${fmt(state.b, 1)}`
      : `ŷ = ${fmt(state.w, 2)} · x + ${fmt(state.b, 1)}`;

    const info = {
      mae: t('O‘rtacha necha birlik adashamiz.', 'mean |y − ŷ|. Har xato o‘z kattaligicha og‘irlikka ega.'),
      mse: t('Katta xatolar kvadratga ko‘tarilib, juda og‘irlashadi.', 'mean (y − ŷ)². Birligi savdo², optimizatsiya aynan shuni kamaytiradi.'),
      rmse: t('MSE ildizi: yana savdo birligida.', '√MSE. Target birligida, lekin outlierga MSE kabi sezgir.'),
    };
    $('#lab-meters').innerHTML = ['mae', 'mse', 'rmse'].map((key) => {
      // Square-root scale keeps both tiny and huge errors visible.
      const scale = Math.sqrt(fit[key] * (key === 'mse' ? 16 : 4));
      const width = Math.min(100, (100 * Math.sqrt(metrics[key])) / scale);
      const mark = (100 * Math.sqrt(fit[key])) / scale;
      return `<div class="meter"><b>${key.toUpperCase()}</b><div class="track"><i style="width:${width}%"></i><u style="left:${mark}%" title="Optimal qiymat"></u></div><output>${int(metrics[key])}</output><small>${info[key]}</small></div>`;
    }).join('');

    $('#lab-why').innerHTML = t(
      `Eng katta 1% xato oddiy yig‘indida <b>${pct(metrics.topShareAbs)}</b> ulushga ega. Kvadratlar yig‘indisida esa <b>${pct(metrics.topShareSq)}</b>.`,
      `Eng katta 1% residual Σ|e| ning <b>${pct(metrics.topShareAbs)}</b> qismini, Σe² ning <b>${pct(metrics.topShareSq)}</b> qismini tashkil qiladi. Gradient ∂e²/∂e = 2e xato bilan chiziqli o‘sadi.`);
    $('#lab-share').innerHTML = hbars([
      { label: 'MAE dagi ulush', value: metrics.topShareAbs, color: 'var(--c-fit)' },
      { label: 'MSE dagi ulush', value: metrics.topShareSq, color: 'var(--c-err)' },
    ], { max: 1, format: (v) => pct(v) });
    $('#lab-caption').innerHTML = `${int(metrics.n)} ta train nuqtasi bo‘yicha hisoblandi; chiziqlar ko‘rinishi uchun faqat bir qismi chizilgan.${state.data === 'raw' ? ' Sariq uchburchaklar: grafik tepasidan chiqib ketgan savdo qiymatlari.' : ''}`;
    draw();
  }

  function compare() {
    const rows = ['raw', 'clean'].map((k) => lab[k].fit);
    const line = (label, key, digits) => `<tr><td>${label}</td><td>${fmt(rows[0][key], digits)}</td><td>${fmt(rows[1][key], digits)}</td></tr>`;
    $('#lab-compare').innerHTML = `<div class="table-wrap"><table class="data"><tr><th></th><th>Xom</th><th>Toza</th></tr>${line('Slope w', 'w', 2)}${line('Intercept b', 'b', 1)}${line('MAE', 'mae', 1)}${line('MSE', 'mse', 0)}${line('RMSE', 'rmse', 1)}</table></div>
      <p class="note">Tozalash RMSE ni ${fmt(rows[0].rmse / rows[1].rmse, 2)} marta, MAE ni ${fmt(rows[0].mae / rows[1].mae, 2)} marta kamaytiradi. Ikkala chiziq ham train’da o‘qitilgan.</p>`;
  }

  const stop = () => { tween?.kill(); tween = null; };
  aEl.addEventListener('input', () => { stop(); state.a = +aEl.value; update(); });
  w.addEventListener('input', () => { stop(); state.w = +w.value; update(); });
  b.addEventListener('input', () => { stop(); state.b = +b.value; update(); });
  $('#lab-resid').addEventListener('change', draw);
  $('#lab-squares').addEventListener('change', draw);
  segmented($('#lab-data'), (v) => { stop(); state.data = v; update(); });
  segmented($('#lab-kind'), (v) => {
    stop();
    state.kind = v;
    if (v === 'poly') {
      const f = polyFits[state.data];
      Object.assign(state, { a: f.a, w: f.w, b: f.b });
    } else {
      Object.assign(state, { w: 5, b: 600 });
    }
    update();
  });
  $('#lab-opt').addEventListener('click', () => {
    stop();
    const fit = state.kind === 'poly' ? polyFits[state.data] : lab[state.data].fit;
    const ta = state.kind === 'poly' ? fit.a : state.a;
    const { w: tw, b: tb } = fit;
    if (reducedMotion) { Object.assign(state, { a: ta, w: tw, b: tb }); update(); return; }
    const from = { a: state.a, w: state.w, b: state.b };
    const p = { k: 0 };
    tween = gsap.to(p, {
      k: 1, duration: 1.8, ease: 'power3.inOut',
      onUpdate: () => {
        state.a = from.a + (ta - from.a) * p.k;
        state.w = from.w + (tw - from.w) * p.k;
        state.b = from.b + (tb - from.b) * p.k;
        update();
      },
      // Sliders snap to their step, so lock the exact fitted values at the end.
      onComplete: () => { state.a = ta; state.w = tw; state.b = tb; update(); },
    });
  });
  compare();
  update();
}
