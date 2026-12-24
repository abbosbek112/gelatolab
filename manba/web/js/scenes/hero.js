// A gelato built from real (temperature, sales) rows that unfolds into the scatter on scroll.
import * as THREE from 'three';
import { $, t, int, reducedMotion } from '../lib/ui.js';

const FLAVORS = ['#2b45c4', '#647f27', '#b8123f'];

export function initHero(R) {
  const audit = R.audit;
  $('#hero-lead').innerHTML = t(
    `${int(audit.rows)} qatorlik haqiqiy jadval. Bu muzqaymoqdagi har bir nuqta bitta savdo kuni.`,
    `${int(audit.rows)} qator, ${audit.cols.length} ustun. Har bir nuqta toza train’dagi bitta (Temperature, Sales_Revenue) juftligi.`);
  $('#hero-after-text').innerHTML = t(
    'Eng kam savdo 15–25 °C da. Bitta to‘g‘ri chiziq bu egri shaklni ko‘rsata olmaydi.',
    'Temperature va Sales orasidagi bog‘liqlik U-shaklida: chiziqli model yuqori bias beradi.');

  const canvas = $('#hero-canvas');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch {
    canvas.remove();
    return;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -100, 100);

  const rows = R.lab.clean.points;
  const step = Math.max(1, Math.floor(rows.length / 5200));
  const sample = rows.filter((_, i) => i % step === 0);
  const n = sample.length;
  const [q1, q2] = R.classification.thresholds;
  const maxSales = Math.max(...sample.map((p) => p[1]));

  const cone = new Float32Array(n * 3);
  const flat = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  // Flavor (sales class) decides the scoop: low sales at the bottom, high on top.
  const scoops = [{ y: 0.12, r: 0.5 }, { y: 0.64, r: 0.43 }, { y: 1.08, r: 0.34 }];
  let seed = 7;
  const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
  const color = new THREE.Color();
  sample.forEach(([temp, sales], i) => {
    const flavor = sales <= q1 ? 0 : sales <= q2 ? 1 : 2;
    let x, y, z;
    if (i % 3 === 0) { // waffle cone, with a criss-cross pattern
      const h = Math.sqrt(random());
      const a = random() < 0.5 ? h * 9 + Math.floor(random() * 12) * (Math.PI / 6) : -h * 9 + Math.floor(random() * 12) * (Math.PI / 6);
      x = Math.cos(a) * 0.5 * h; y = -1.35 + 1.35 * h; z = Math.sin(a) * 0.5 * h;
    } else {
      const s = scoops[flavor];
      const u = random() * 2 - 1;
      const a = random() * Math.PI * 2;
      const wobble = s.r * (1 + 0.06 * Math.sin(5 * a) * (1 - u * u));
      x = Math.sqrt(1 - u * u) * Math.cos(a) * wobble; y = s.y + u * s.r * 0.86; z = Math.sqrt(1 - u * u) * Math.sin(a) * wobble;
    }
    cone.set([x, y, z], i * 3);
    flat.set([(temp + 6) / 48, sales / maxSales, 0], i * 3);
    color.set(i % 3 === 0 ? '#b97a26' : FLAVORS[flavor]);
    colors.set([color.r, color.g, color.b], i * 3);
  });

  const geometry = new THREE.BufferGeometry();
  const position = new Float32Array(cone);
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const dot = document.createElement('canvas');
  dot.width = dot.height = 64;
  const g = dot.getContext('2d');
  g.fillStyle = '#fff'; g.beginPath(); g.arc(32, 32, 30, 0, Math.PI * 2); g.fill();
  const material = new THREE.PointsMaterial({ size: 4.2, vertexColors: true, map: new THREE.CanvasTexture(dot), alphaTest: 0.5, sizeAttenuation: false });
  const points = new THREE.Points(geometry, material);
  scene.add(points);

  let progress = 0;
  let spin = 0;
  let visible = true;
  let width = 1, height = 1;
  const resize = () => {
    width = canvas.clientWidth; height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.left = -width / 2; camera.right = width / 2; camera.top = height / 2; camera.bottom = -height / 2;
    camera.updateProjectionMatrix();
    material.size = (width < 900 ? 2.6 : 3.6) * Math.min(devicePixelRatio, 2);
  };
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  resize();

  const copy = $('#hero-copy');
  const after = $('#hero-after');
  ScrollTrigger.create({ trigger: '#hero-track', start: 'top top', end: 'bottom bottom', scrub: true, onUpdate: (s) => (progress = s.progress) });

  const ease = (v) => v * v * (3 - 2 * v);
  const clamp = (v) => Math.min(1, Math.max(0, v));
  let last = 0;
  const frame = (now) => {
    requestAnimationFrame(frame);
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (!visible) return;
    const m = ease(clamp((progress - 0.12) / 0.62));
    if (!reducedMotion) spin += dt * 0.35;
    const angle = spin * (1 - m);
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const narrow = width < 1000;
    const scale = Math.min(height * (narrow ? 0.15 : 0.29), width * (narrow ? 0.38 : 0.26));
    const cx = narrow ? 0 : width * 0.22;
    const cy = narrow ? height * 0.13 : -height * 0.03;
    const left = -width / 2 + Math.max(70, width * 0.07), plotWidth = width / 2 - 40 - left;
    const bottom = -height / 2 + height * 0.09, plotHeight = height * 0.62;
    for (let i = 0; i < n; i++) {
      const j = i * 3;
      const ax = (cone[j] * cos - cone[j + 2] * sin) * scale + cx;
      const ay = cone[j + 1] * scale + cy;
      const local = ease(clamp(m * 1.5 - (i % 100) / 200)); // staggered flight
      position[j] = ax + (left + flat[j] * plotWidth - ax) * local;
      position[j + 1] = ay + (bottom + flat[j + 1] * plotHeight - ay) * local;
      position[j + 2] = (cone[j] * sin + cone[j + 2] * cos) * (1 - local);
    }
    geometry.attributes.position.needsUpdate = true;
    copy.style.opacity = String(1 - clamp(progress / 0.3));
    after.style.opacity = String(clamp((progress - 0.66) / 0.2));
    renderer.render(scene, camera);
  };
  requestAnimationFrame(frame);
}
