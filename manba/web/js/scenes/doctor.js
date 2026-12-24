import { $, $$, t, fmt, int, chart, polyline, reducedMotion } from '../lib/ui.js';

const Y_MAX = 2500;
const NAMES = { Temperature: 'Harorat', Humidity: 'Namlik', Is_Weekend: 'Dam olish', Rain_mm: 'Yomg‘ir, mm' };

export function initDoctor(R) {
  const { states, points, median_t: medianT } = R.doctor;
  const a = R.audit;
  const flags = [0, 0, 0, 0];
  const mix = { mixed: 0, dedup: 0, impute: 0, outliers: 0, w: states['0000'].line.w, b: states['0000'].line.b };
  const keys = ['mixed', 'dedup', 'impute', 'outliers'];

  const operations = [
    ['Mixed-type', `${int(a.rain_mm_count)} ta “12.3mm” va 5 ta matnli kategoriya bitta songa`],
    ['Dublikatlar', `${int(a.duplicates)} ta aynan takror qator (${fmt(a.duplicate_pct, 2)}%)`],
    ['Bo‘sh qiymatlar', `T: ${a.columns.Temperature.missing}, namlik: ${a.columns.Humidity.missing}; train medianasi bilan`],
    ['Outlierlar', 'Harorat oralig‘ida 3×IQR + imkonsiz haroratlar'],
  ];
  $('#doc-buttons').innerHTML = operations.map(([name, text], i) =>
    `<button data-i="${i}" aria-pressed="false"><b>${name}</b><span>${text}</span></button>`).join('')
    + '<button class="all" id="doc-all" aria-pressed="false">Hammasini yoqish</button>';

  const draw = chart($('#doc-canvas'), ({ ctx, color, axes }) => {
    const ax = axes({ x: [-31, 62], y: [0, Y_MAX], xLabel: 'Harorat, °C', yLabel: 'Savdo' });
    ctx.save();
    ax.clip();
    // Strip for rows whose temperature is empty.
    ctx.fillStyle = color('--soft');
    ctx.globalAlpha = 1 - mix.impute;
    ctx.fillRect(ax.X(-31), ax.top, ax.X(-24) - ax.X(-31), ax.bottom - ax.top);
    ctx.fillStyle = color('--muted');
    ctx.textAlign = 'center';
    ctx.fillText('bo‘sh T', ax.X(-27.5), ax.bottom - 16);
    ctx.globalAlpha = 1;

    if (mix.outliers > 0.01) {
      ctx.globalAlpha = mix.outliers * 0.55;
      R.cleaning.fences.forEach((f) => {
        const from = Math.max(f.from, -10), to = Math.min(f.to, 50);
        for (const v of [f.low, f.high]) polyline(ctx, [[ax.X(from), ax.Y(v)], [ax.X(to), ax.Y(v)]], color('--c-warn'), 1.5, [5, 4]);
      });
      ctx.globalAlpha = 1;
    }

    points.forEach((p, i) => {
      const jitter = ((i * 37) % 60) / 10;
      let x = p.t;
      if (x === null) x = -30.5 + jitter + (medianT - (-30.5 + jitter)) * mix.impute;
      let alpha = 0.5, fill = color('--ink'), radius = 2;
      let y = p.s;
      if (p.k === 'outlier') { fill = color('--c-err'); alpha = 0.95 * (1 - mix.outliers); radius = 3.6; }
      if (p.k === 'dup') { fill = color('--c-low'); alpha = 0.95 * (1 - mix.dedup); radius = 3.4; }
      if (p.k === 'missing') { fill = color('--c-mid'); alpha = 0.75; radius = 2.6; }
      if (p.k === 'mm') { fill = color('--c-warn'); alpha = 0.85; radius = 2.8; }
      if (alpha < 0.02) return;
      const above = y > Y_MAX;
      if (above) y = Y_MAX - 30 - (i % 5) * 18;
      const px = ax.X(x), py = ax.Y(y);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = ctx.strokeStyle = fill;
      ctx.beginPath();
      if (above) { ctx.moveTo(px, py - 6); ctx.lineTo(px - 5, py + 4); ctx.lineTo(px + 5, py + 4); ctx.fill(); return; }
      ctx.arc(px, py, radius, 0, 7);
      // Unparsed millimetre strings are hollow until the mixed-type fix is on.
      if (p.k === 'mm' && mix.mixed < 0.5) { ctx.lineWidth = 1.2; ctx.stroke(); } else ctx.fill();
    });
    ctx.globalAlpha = 1;
    const seg = (w, b) => [[ax.X(-22), ax.Y(w * -22 + b)], [ax.X(62), ax.Y(w * 62 + b)]];
    const raw = states['0000'].line;
    polyline(ctx, seg(raw.w, raw.b), color('--muted'), 1.5, [7, 6]);
    polyline(ctx, seg(mix.w, mix.b), color('--c-fit'), 3.2);
    ctx.restore();
  });

  const delta = (now, before, digits = 1) => {
    const d = now - before;
    if (Math.abs(d) < 0.5 * 10 ** -digits) return '<span class="delta">o‘zgarmadi</span>';
    return `<span class="delta ${d < 0 ? 'good' : 'bad'}">${d > 0 ? '+' : '−'}${fmt(Math.abs(d), digits)} xomga nisbatan</span>`;
  };

  function panel() {
    const s = states[flags.join('')];
    const raw = states['0000'];
    const block = (label, key, digits) => `<div><span>${label}</span><output>${fmt(s.line[key], digits)}</output>${key === 'w' || key === 'b' ? `<small>xom: ${fmt(raw.line[key], digits)}</small>` : delta(s.line[key], raw.line[key], digits)}</div>`;
    const onlyOutliers = flags[3] ? t(
      'Chiziqni asosan outlier davolashi o‘zgartiradi.',
      'w, b va xatolarni sezilarli o‘zgartiradigan yagona qadam: outlier filtri.') : t(
      'Dublikat va bo‘sh qiymatlar ulushi kichik, shu sabab chiziq deyarli siljimaydi. Ular baribir to‘g‘ri tozalanishi shart.',
      'Dedup (~0.5%) va median impute (~2%) OLS yechimiga deyarli ta’sir qilmaydi; ularning ahamiyati leakage va yaroqlilikda.');
    $('#doc-panel').innerHTML = `
      <p class="equation">ŷ = ${fmt(s.line.w, 2)} · T + ${fmt(s.line.b, 1)}</p>
      <div class="big">${block('Slope w', 'w', 2)}${block('Intercept b', 'b', 1)}${block('MAE', 'mae', 1)}${block('RMSE', 'rmse', 1)}</div>
      <div class="big"><div style="grid-column:1/-1"><span>MSE</span><output>${int(s.line.mse)}</output>${delta(s.line.mse, raw.line.mse, 0)}</div></div>
      <div class="stat-row"><span>O‘zgarmas toza testda RMSE</span><output>${fmt(s.line_test.rmse, 1)}</output></div>
      <div class="stat-row"><span>O‘qitishdagi qatorlar</span><output>${int(s.rows)}</output></div>
      <p class="note">${onlyOutliers}</p>`;

    const m = s.multi;
    const rowsHtml = ['Temperature', 'Humidity', 'Is_Weekend', 'Rain_mm'].map((f) =>
      `<tr><td>${NAMES[f]} koeffitsienti</td><td>${m.features.includes(f) ? fmt(m.coef[f], 2) : 'ishlatilmaydi'}</td></tr>`).join('');
    $('#doc-multi').innerHTML = `<div class="table-wrap"><table class="data">${rowsHtml}
      <tr><td>Intercept</td><td>${fmt(m.intercept, 1)}</td></tr>
      <tr><td>RMSE, o‘z train datasida</td><td>${fmt(m.own.rmse, 1)}</td></tr>
      <tr><td>RMSE, o‘zgarmas testda</td><td>${fmt(m.test.rmse, 1)}</td></tr></table></div>
      <p class="note">${flags[0] ? 'Yomg‘ir endi son: modelga 4-feature sifatida kiradi.' : 'Yomg‘ir ustuni matn bo‘lgani uchun modelga kira olmaydi. Yuqoridagi bitta haroratli chiziqqa bu qadam ta’sir qilmaydi.'}</p>`;
  }

  const strategies = R.lab.strategies;
  const binned = strategies.find((s) => s.key === 'binned');
  const blind = strategies.find((s) => s.key === 'blind');
  $('#doc-strategies').innerHTML = `<div class="table-wrap"><table class="data"><tr><th>Usul</th><th>O‘chirildi</th><th>Sun’iy cho‘qqi</th><th>Tabiiy sovuq kun</th><th>w</th><th>RMSE</th></tr>
    ${strategies.map((s) => `<tr class="${s.key === 'binned' ? 'on' : ''}"><td>${s.label}</td><td>${s.removed}</td><td>${s.removed_injected}</td><td>${s.removed_natural_cold}</td><td>${fmt(s.fit.w, 2)}</td><td>${fmt(s.fit.rmse, 1)}</td></tr>`).join('')}</table></div>
    <p class="note">Global IQR pastroq RMSE beradi, lekin ${blind.removed_natural_cold} ta haqiqiy sovuq kunni ham o‘chirib, slope’ni ${fmt(blind.fit.w, 2)} ga siljitadi. Tanlangan usulda bunday kunlar soni ${binned.removed_natural_cold} ta. “Sun’iy cho‘qqi” deb 4000 dan katta savdo hisoblandi (2500–8000 oralig‘ida birorta qiymat yo‘q); bu chegara faqat usulni baholash uchun.</p>`;

  $('#doc-legend').innerHTML = [['--c-err', 'outlier'], ['--c-low', 'dublikat nusxa'], ['--c-mid', 'bo‘sh qiymatli qator'], ['--c-warn', '“mm” matni (ichi bo‘sh = o‘qilmagan)']]
    .map(([c, text]) => `<span class="dot" style="--c:var(${c})"></span>${text}`).join('')
    + `. Punktir: xom chiziq. Grafikda ${int(points.length)} ta tanlanma nuqta; metrikalar to‘liq datada. “Bo‘sh qiymatlar” yoqilganda harorati yo‘q kunlar ${fmt(medianT, 1)} °C medianaga ko‘chib, tik ustun hosil qiladi: bu median bilan to‘ldirishning cheklovi.`;

  function apply() {
    $$('#doc-buttons button[data-i]').forEach((b, i) => b.setAttribute('aria-pressed', String(!!flags[i])));
    const all = flags.every(Boolean);
    $('#doc-all').setAttribute('aria-pressed', String(all));
    $('#doc-all').textContent = all ? 'Xom holatga qaytarish' : 'Hammasini yoqish';
    panel();
    const target = Object.fromEntries(keys.map((k, i) => [k, flags[i]]));
    const { w, b } = states[flags.join('')].line;
    gsap.to(mix, { ...target, w, b, duration: reducedMotion ? 0 : 1.1, ease: 'power3.inOut', overwrite: true, onUpdate: draw, onComplete: draw });
  }

  $('#doc-buttons').addEventListener('click', (e) => {
    const button = e.target.closest('button');
    if (!button) return;
    if (button.id === 'doc-all') flags.fill(flags.every(Boolean) ? 0 : 1);
    else flags[+button.dataset.i] ^= 1;
    apply();
  });
  panel();
}
