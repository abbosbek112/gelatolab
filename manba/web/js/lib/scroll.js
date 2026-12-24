import { $$, reducedMotion } from './ui.js';

export function initScrollCraft() {
  if (reducedMotion || !window.gsap || !window.ScrollTrigger) return;

  const bar = document.querySelector('.bar');
  if (bar && !bar.querySelector('.scroll-progress')) {
    const progress = document.createElement('span');
    progress.className = 'scroll-progress';
    progress.setAttribute('aria-hidden', 'true');
    bar.append(progress);

    gsap.to(progress, {
      scaleX: 1,
      ease: 'none',
      scrollTrigger: {
        trigger: '#app',
        start: 'top top',
        end: 'bottom bottom',
        scrub: 0.15,
      },
    });
  }

  const scenes = $$('#lab, #s2, #s3, #s4, #s5, #s6');
  scenes.forEach((scene) => {
    const headItems = $$('.head .num, .head h2, .head p', scene);
    if (headItems.length) {
      gsap.from(headItems, {
        y: 26,
        opacity: 0,
        duration: 0.75,
        stagger: 0.08,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        scrollTrigger: {
          trigger: scene,
          start: 'top 82%',
          once: true,
        },
      });
    }

    const num = scene.querySelector('.head .num');
    if (num) {
      gsap.fromTo(
        num,
        { y: 14 },
        {
          y: -14,
          ease: 'none',
          scrollTrigger: {
            trigger: scene,
            start: 'top bottom',
            end: 'bottom top',
            scrub: 0.5,
          },
        }
      );
    }

    const groups = [
      $$('.surgery > *', scene),
      $$('.split > .plot, .split > .stage3d, .split > .panel', scene),
      $$('.table-wrap', scene),
      $$('.contenders > *', scene),
      $$('.sim > *', scene),
      $$('.lens-card', scene),
    ];

    groups.forEach((items) => {
      if (!items.length) return;
      gsap.from(items, {
        y: 28,
        opacity: 0,
        duration: 0.75,
        stagger: 0.1,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        scrollTrigger: {
          trigger: items[0],
          start: 'top 86%',
          once: true,
        },
      });
    });

    $$('.cols', scene).forEach((cols) => {
      const children = $$(':scope > div', cols);
      if (!children.length) return;
      gsap.from(children, {
        y: 26,
        opacity: 0,
        duration: 0.7,
        stagger: 0.12,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        scrollTrigger: {
          trigger: cols,
          start: 'top 86%',
          once: true,
        },
      });
    });
  });

  const foot = document.querySelector('#foot');
  if (foot) {
    gsap.from(foot, {
      y: 20,
      opacity: 0,
      duration: 0.7,
      ease: 'power2.out',
      clearProps: 'transform,opacity',
      scrollTrigger: {
        trigger: foot,
        start: 'top 92%',
        once: true,
      },
    });
  }
}
