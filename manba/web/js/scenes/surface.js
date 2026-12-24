import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { $, t, fmt, int, chart, polyline, segmented, reducedMotion } from '../lib/ui.js';
import { predictRegression } from '../lib/models.js';

const T = [-5, 42], RAIN = [0, 50], SALES = [0, 2200];
const GRID = 48;
// World box: x = temperature, z = rain, y = sales.
const wx = (v) => ((v - T[0]) / (T[1] - T[0])) * 10 - 5;
const wz = (v) => ((v - RAIN[0]) / (RAIN[1] - RAIN[0])) * 7 - 3.5;
const wy = (v) => ((v - SALES[0]) / (SALES[1] - SALES[0])) * 5.2 - 2.6;

export function initSurface(R) {
  const reg = R.regression;
  const byKey = Object.fromEntries(reg.models.map((m) => [m.key, m]));
  const bestKey = reg.best_degree === 1 ? 'linear' : `poly${reg.best_degree}`;
  const options = [['linear', '1-daraja'], ['poly2', '2-daraja'], ['poly3', '3-daraja'], ['fe', 'Feature Eng.'], ['best', `GridSearchCV tanlovi (${reg.best_degree}-daraja)`]];
  let selected = 'linear';

  $('#surf-models').innerHTML = options.map(([k, label]) => `<button data-v="${k}" aria-pressed="${k === selected}">${label}</button>`).join('');
  const modelKey = () => (selected === 'best' ? bestKey : selected);
  const humidity = $('#surf-h');
  humidity.value = Math.round(R.cleaning.medians.Humidity);

  const info = () => {
    const m = byKey[modelKey()];
    $('#surf-h-out').textContent = humidity.value;
    $('#surf-info').innerHTML = `<h4>${m.label}</h4>
      <div class="stat-row"><span>Hadlar soni</span><output>${m.terms}</output></div>
      <div class="stat-row"><span>5-Fold CV RMSE</span><output>${fmt(m.cv.rmse.mean, 2)} ± ${fmt(m.cv.rmse.std, 2)}</output></div>
      <div class="stat-row"><span>Test MAE</span><output>${fmt(m.test.mae, 1)}</output></div>
      <div class="stat-row"><span>Test RMSE</span><output>${fmt(m.test.rmse, 1)}</output></div>
      <div class="stat-row"><span>Test R²</span><output>${fmt(m.test.r2, 3)}</output></div>`;
  };

  gridChart(R, byKey);

  const canvas = $('#surf-canvas');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch {
    canvas.replaceWith(Object.assign(document.createElement('p'), { textContent: 'Bu brauzerda WebGL ishlamadi. Metrikalar o‘ng panelda.' }));
    segmented($('#surf-models'), (v) => { selected = v; info(); });
    info();
    return;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
  camera.position.set(9.5, 5.2, 11);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.autoRotate = !reducedMotion;
  controls.autoRotateSpeed = 0.7;
  controls.minDistance = 8;
  controls.maxDistance = 28;
  controls.enablePan = false;
  controls.enableZoom = false;
  // Zoom only after the user clicks the stage, so page scrolling is never trapped.
  canvas.addEventListener('pointerdown', () => { controls.autoRotate = false; controls.enableZoom = true; });
  canvas.addEventListener('pointerleave', () => (controls.enableZoom = false));

  scene.add(new THREE.HemisphereLight(0xffffff, 0x6b4a58, 2.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(4, 10, 6);
  scene.add(sun);

  const geometry = new THREE.PlaneGeometry(1, 1, GRID, GRID);
  const count = (GRID + 1) ** 2;
  const position = geometry.attributes.position;
  const colors = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
  geometry.setAttribute('color', colors);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.65, transparent: true, opacity: 0.88 }));
  scene.add(mesh);
  const wire = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x23101c, wireframe: true, transparent: true, opacity: 0.09 }));
  scene.add(wire);

  const current = new Float32Array(count);
  const from = new Float32Array(count);
  const to = new Float32Array(count);
  const grid = (i) => {
    const row = Math.floor(i / (GRID + 1)), col = i % (GRID + 1);
    return [T[0] + (col / GRID) * (T[1] - T[0]), RAIN[0] + (row / GRID) * (RAIN[1] - RAIN[0])];
  };
  const stops = [new THREE.Color('#2b45c4'), new THREE.Color('#9db53f'), new THREE.Color('#c2174a')];
  const tint = new THREE.Color();
  const paint = () => {
    for (let i = 0; i < count; i++) {
      const [temp, rain] = grid(i);
      position.setXYZ(i, wx(temp), wy(current[i]), wz(rain));
      const k = Math.min(1, Math.max(0, (current[i] - 350) / 1300)) * 2;
      tint.copy(stops[Math.floor(Math.min(k, 1.999))]).lerp(stops[Math.floor(Math.min(k, 1.999)) + 1], k % 1 || (k === 2 ? 1 : 0));
      colors.setXYZ(i, tint.r, tint.g, tint.b);
    }
    position.needsUpdate = colors.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  };

  const morph = (instant = false) => {
    const params = reg.params[modelKey()];
    from.set(current);
    for (let i = 0; i < count; i++) {
      const [temp, rain] = grid(i);
      to[i] = predictRegression(params, [temp, +humidity.value, $('#surf-weekend').checked ? 1 : 0, rain]);
    }
    const p = { k: 0 };
    const step = () => { for (let i = 0; i < count; i++) current[i] = from[i] + (to[i] - from[i]) * p.k; paint(); };
    if (instant || reducedMotion) { p.k = 1; step(); return; }
    morph.tween?.kill();
    morph.tween = gsap.to(p, { k: 1, duration: 0.9, ease: 'power3.inOut', onUpdate: step });
  };

  // Test rows at their own temperature, rain and sales.
  const dots = new THREE.BufferGeometry();
  dots.setFromPoints(reg.points.filter((r) => r[0] !== null && r[3] !== null).map((r) => new THREE.Vector3(wx(r[0]), wy(r[4]), wz(r[3]))));
  const cloud = new THREE.Points(dots, new THREE.PointsMaterial({ color: 0x23101c, size: 0.085 }));
  scene.add(cloud);

  // Axes frame and labels.
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(10, 5.2, 7)), new THREE.LineBasicMaterial({ color: 0x23101c, transparent: true, opacity: 0.22 }));
  scene.add(frame);
  const label = (text, x, y, z, size = 1) => {
    const c = document.createElement('canvas');
    c.width = 512; c.height = 96;
    const g = c.getContext('2d');
    g.font = '500 46px Jost, sans-serif';
    g.fillStyle = '#23101c';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(text, 256, 48);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
    sprite.position.set(x, y, z);
    sprite.scale.set(2.7 * size, 0.5 * size, 1);
    scene.add(sprite);
  };
  document.fonts.ready.then(() => {
    label('Harorat, °C', 0, -3.45, 4.2, 1.2);
    label('Yomg‘ir, mm', 6.1, -3.45, 0, 1.2);
    label('Savdo', -5, 3.1, 3.5, 1.2);
    [-5, 10, 25, 40].forEach((v) => label(String(v), wx(v), -2.9, 3.85, 0.75));
    [0, 25, 50].forEach((v) => label(String(v), 5.55, -2.9, wz(v), 0.75));
    [500, 1000, 1500, 2000].forEach((v) => label(String(v), -5.55, wy(v), 3.6, 0.75));
  });

  segmented($('#surf-models'), (v) => { selected = v; info(); morph(); });
  humidity.addEventListener('input', () => { info(); morph(true); });
  $('#surf-weekend').addEventListener('change', () => morph());
  $('#surf-dots').addEventListener('change', (e) => (cloud.visible = e.target.checked));

  let visible = false;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w / h < 1 ? 56 : 38;
    camera.updateProjectionMatrix();
  }).observe(canvas);
  controls.target.set(0, -0.2, 0);
  info();
  morph(true);
  renderer.setAnimationLoop(() => { if (visible) { controls.update(); renderer.render(scene, camera); } });
}

function gridChart(R, byKey) {
  const reg = R.regression;
  const grid = reg.grid;
  chart($('#grid-canvas'), ({ ctx, color, axes }) => {
    const max = Math.max(...grid.map((g) => g.cv_rmse + g.cv_rmse_std)) * 1.1;
    const a = axes({ x: [0.6, 4.4], y: [0, max], xTicks: grid.map((g) => ({ at: g.degree, text: `${g.degree}-daraja` })), yLabel: 'RMSE' });
    polyline(ctx, grid.map((g) => [a.X(g.degree), a.Y(g.train_rmse)]), color('--muted'), 2, [6, 5]);
    polyline(ctx, grid.map((g) => [a.X(g.degree), a.Y(g.cv_rmse)]), color('--c-fit'), 3);
    grid.forEach((g) => {
      const x = a.X(g.degree);
      polyline(ctx, [[x, a.Y(g.cv_rmse - g.cv_rmse_std)], [x, a.Y(g.cv_rmse + g.cv_rmse_std)]], color('--c-fit'), 1.5);
      ctx.fillStyle = g.degree === reg.best_degree ? color('--c-err') : color('--c-fit');
      ctx.beginPath(); ctx.arc(x, a.Y(g.cv_rmse), g.degree === reg.best_degree ? 7 : 4.5, 0, 7); ctx.fill();
      ctx.fillStyle = color('--ink'); ctx.textAlign = 'center';
      ctx.fillText(fmt(g.cv_rmse, 2), x, a.Y(g.cv_rmse) - 24);
    });
    ctx.fillStyle = color('--muted'); ctx.textAlign = 'right';
    ctx.fillText('ko‘k: CV (± std), punktir: train', a.right, a.top + 4);
  });

  const best = grid.find((g) => g.degree === reg.best_degree);
  const two = grid.find((g) => g.degree === 2);
  const gap = two.cv_rmse - best.cv_rmse;
  const within = gap <= best.cv_rmse_std / Math.sqrt(5);
  $('#grid-verdict').innerHTML = `<p>${t(
    `Kompyuter ${reg.best_degree}-darajani tanladi. Lekin u 2-darajadan atigi ${fmt(gap, 2)} birlikka yaxshi. Bu farq juda kichik.`,
    `GridSearchCV (scoring: RMSE) degree=${reg.best_degree} ni tanladi. Degree 2 bilan farq ${fmt(gap, 2)}, fold std esa ${fmt(best.cv_rmse_std, 2)}.`)}</p>
    <p style="margin-top:12px">${within ? t(
      `Amalda 2-daraja ham shuncha yaxshi va ancha sodda: ${byKey.poly2.terms} ta had, ${reg.best_degree}-darajada esa ${byKey[`poly${reg.best_degree}`]?.terms ?? '?'} ta.`,
      `1-SE qoidasi bo‘yicha (farq ≤ std/√5) parsimon tanlov degree=2: ${byKey.poly2.terms} had va ${byKey[`poly${reg.best_degree}`]?.terms ?? '?'} had.`) : ''}</p>
    <p style="margin-top:12px">${t(
      `Overfitting yo‘q: o‘qitishdagi va sinovdagi xato deyarli teng (${fmt(best.train_rmse, 2)} va ${fmt(best.cv_rmse, 2)}). 1-darajada esa ikkalasi ham katta: bu underfitting.`,
      `Train/CV gap ${fmt(best.cv_rmse - best.train_rmse, 2)}: overfitting belgisi yo‘q (train n=${int(R.cleaning.train_clean)}, hadlar kam). Degree 1 da train RMSE ham ${fmt(grid[0].train_rmse, 1)}: high bias.`)}</p>`;
}
