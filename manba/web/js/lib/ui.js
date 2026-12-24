// Small DOM and canvas helpers shared by all scenes.
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

export const fmt = (v, digits = 1) =>
  v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace(/,/g, ' ');
export const int = (v) => fmt(v, 0);
export const pct = (v, digits = 1) => `${fmt(v * 100, digits)}%`;

/** Text in two registers; CSS shows the one matching the language switch. */
export const t = (simple, ml) => `<span class="s">${simple}</span><span class="m">${ml}</span>`;

export function cssVar(el, name) {
  return getComputedStyle(el).getPropertyValue(name).trim();
}

/** Segmented control: calls onPick(value) and keeps aria-pressed in sync. */
export function segmented(root, onPick) {
  root.addEventListener('click', (e) => {
    const button = e.target.closest('button[data-v]');
    if (!button) return;
    $$('button', root).forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
    onPick(button.dataset.v);
  });
}

export function hbars(rows, { max, digits = 1, format } = {}) {
  const top = max ?? Math.max(...rows.map((r) => r.value));
  return rows.map((r) => `<div class="hbar"><span>${r.label}</span><div class="track"><i style="width:${(100 * Math.max(r.value, 0)) / top}%;--c:${r.color ?? 'var(--ink)'}"></i></div><output>${format ? format(r.value) : fmt(r.value, digits)}</output></div>`).join('');
}

const nice = (span, count) => {
  const step = 10 ** Math.floor(Math.log10(span / count));
  const err = span / count / step;
  return step * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
};

/** Canvas chart with linear scales. `draw(p)` runs again whenever the canvas resizes. */
export function chart(canvas, draw) {
  const ctx = canvas.getContext('2d');
  const render = () => {
    const { clientWidth: width, clientHeight: height } = canvas;
    if (!width || !height) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const color = (name) => cssVar(canvas, name);
    draw({ ctx, width, height, color, axes: (opts) => axes(ctx, width, height, color, opts) });
  };
  new ResizeObserver(render).observe(canvas);
  document.fonts?.ready.then(render);
  return render;
}

function axes(ctx, width, height, color, { x, y, xLabel, yLabel, xTicks, pad = [14, 12, 40, 58] }) {
  const [top, right, bottom, left] = pad;
  const X = (v) => left + ((v - x[0]) / (x[1] - x[0])) * (width - left - right);
  const Y = (v) => height - bottom - ((v - y[0]) / (y[1] - y[0])) * (height - top - bottom);
  ctx.font = '12px "DM Mono", monospace';
  ctx.lineWidth = 1;
  ctx.strokeStyle = color('--line');
  ctx.fillStyle = color('--muted');
  const ys = nice(y[1] - y[0], 5);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = Math.ceil(y[0] / ys) * ys; v <= y[1] + 1e-9; v += ys) {
    ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(width - right, Y(v)); ctx.stroke();
    ctx.fillText(+v.toFixed(4), left - 8, Y(v));
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xs = nice(x[1] - x[0], width < 500 ? 5 : 8);
  const ticks = xTicks ?? [];
  if (!xTicks) for (let v = Math.ceil(x[0] / xs) * xs; v <= x[1] + 1e-9; v += xs) ticks.push({ at: v, text: +v.toFixed(4) });
  ticks.forEach((k) => ctx.fillText(k.text, X(k.at), height - bottom + 8));
  if (xLabel) { ctx.textAlign = 'right'; ctx.fillText(xLabel, width - right, height - 14); }
  if (yLabel) {
    ctx.save(); ctx.translate(11, top + (height - top - bottom) / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(yLabel, 0, 0); ctx.restore();
  }
  const clip = () => { ctx.beginPath(); ctx.rect(left, top, width - left - right, height - top - bottom); ctx.clip(); };
  return { X, Y, clip, left, right: width - right, top, bottom: height - bottom };
}

export function polyline(ctx, pts, stroke, width = 2, dash = []) {
  ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke(); ctx.setLineDash([]);
}
