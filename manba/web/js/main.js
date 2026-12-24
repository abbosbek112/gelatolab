import { $, $$, segmented, reducedMotion } from './lib/ui.js';
import { initScrollCraft } from './lib/scroll.js';
import { initHero } from './scenes/hero.js';
import { initLab } from './scenes/lab.js';
import { initDoctor } from './scenes/doctor.js';
import { initSurface } from './scenes/surface.js';
import { initArena } from './scenes/arena.js';
import { initClassify } from './scenes/classify.js';
import { initSimulator } from './scenes/simulator.js';

function topBar() {
  $$('[data-lang]').forEach((button) => button.addEventListener('click', () => {
    document.body.dataset.mode = button.dataset.lang;
    $$('[data-lang]').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
  }));

  const scenes = $$('[data-scene]');
  const links = $$('.nav a');
  // Scene 01 spans both the hero and the line lab.
  const linkFor = ['s1', 's1', 's2', 's3', 's4', 's5', 's6'];
  const currentIndex = () => {
    let index = 0;
    scenes.forEach((s, i) => { if (s.getBoundingClientRect().top <= innerHeight * 0.45) index = i; });
    return index;
  };
  const mark = () => {
    const id = linkFor[currentIndex()];
    links.forEach((a) => a.classList.toggle('on', a.hash === `#${id}`));
  };
  addEventListener('scroll', mark, { passive: true });
  mark();
}

async function main() {
  const status = $('#status');
  let results;
  try {
    const response = await fetch('data/results.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    results = await response.json();
  } catch (error) {
    status.textContent = `results.json yuklanmadi (${error.message}).\nAvval ml/train_and_export.py ni ishga tushiring, so‘ng sahifani lokal server orqali oching.`;
    return;
  }
  if (!window.gsap || !window.ScrollTrigger) {
    status.textContent = 'GSAP yuklanmadi. Internet aloqasini tekshirib, sahifani yangilang.';
    return;
  }
  gsap.registerPlugin(ScrollTrigger);
  status.hidden = true;
  $('#app').hidden = false;
  topBar();
  // One failing scene (for example without WebGL) must not blank the others.
  for (const init of [initHero, initLab, initDoctor, initSurface, initArena, initClassify, initSimulator]) {
    try {
      init(results);
    } catch (error) {
      console.error(`${init.name} failed`, error);
    }
  }
  initScrollCraft();
  ScrollTrigger.refresh();
  if (location.hash) $(location.hash)?.scrollIntoView();
}

main();
