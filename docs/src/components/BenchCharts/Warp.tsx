import {useEffect, useRef} from 'react';

/**
 * Standing inside a ring of light, behind the "Ultra speed, ultra scale" headline. The viewer
 * is at the centre of a cylinder (vertical axis) and looks along z; fine streaks lie on the
 * cylinder at fixed heights and run round it. A point at angle th and height y projects to
 * X = f tan(th), Y = f y / cos(th), so each streak is a gently curved line that stays near the
 * middle band in front of the viewer and spreads up and down towards the sides of the screen.
 * Streaks are thin and white (pure, slightly warm, slightly cool, silver), brighter at the
 * head, and added onto the canvas ("lighter") so they glow where they cross. A few wider
 * faint ones give a haze.
 *
 * Runs only while the canvas is on screen; with prefers-reduced-motion it draws one still frame.
 */

type S = {th: number; y: number; w: number; len: number; a: number; c: number; lw: number};

const TH_MAX = 1.2;      // half the visible angle round the ring (rad)
const SEG = 4;           // points per chunk; each streak is drawn in 3 chunks (tail to head)
const OPACITY = 0.6;     // overall strength of the streaks

// rgb, weight
const COLORS: [number, number, number, number][] = [
  [255, 255, 255, 4],    // white
  [255, 244, 232, 3],    // warm white
  [232, 240, 255, 3],    // cool white
  [200, 204, 214, 2],    // silver
];
const CUM = (() => {
  const t = COLORS.reduce((s, c) => s + c[3], 0);
  let a = 0;
  return COLORS.map(c => (a += c[3] / t));
})();

function gauss() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export default function Warp({className, count = 1400}: {className?: string; count?: number}) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext('2d');
    if (!cv || !ctx) return undefined;
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let w = 0, h = 0, dpr = 1, raf = 0, last = 0, onScreen = false;

    const spawn = (s: S, fresh: boolean) => {
      const haze = Math.random() < 0.04;
      s.len = 0.12 + Math.random() ** 1.5 * 0.7;
      s.w = 0.05 + Math.random() ** 2 * 0.3;
      s.th = fresh ? -TH_MAX + Math.random() * (2 * TH_MAX + s.len) : -TH_MAX - Math.random() * 0.3;
      // heights: a band round the middle, denser a little above and below the centre line
      const side = Math.random() < 0.5 ? -1 : 1;
      s.y = side * Math.min(1.6, Math.abs(0.1 + gauss() * 0.34));
      s.a = (haze ? 0.03 + Math.random() * 0.04 : 0.22 + Math.random() ** 1.5 * 0.78) * OPACITY;
      s.lw = haze ? 2.5 + Math.random() * 2.5 : 0.5 + Math.random() ** 3 * 1.4;
      const r = Math.random();
      s.c = CUM.findIndex(t => r <= t);
    };
    const ss: S[] = Array.from({length: count}, () => {
      const s = {} as S;
      spawn(s, true);
      return s;
    });

    const resize = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      w = cv.clientWidth;
      h = cv.clientHeight;
      cv.width = Math.max(1, Math.round(w * dpr));
      cv.height = Math.max(1, Math.round(h * dpr));
    };

    const draw = (dt: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, w, h);
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      const cx = w / 2, cy = h / 2;
      const f = Math.max(w / 2 / Math.tan(TH_MAX), h * 0.3);
      const fy = Math.min(f, h * 0.3);

      for (const s of ss) {
        s.th += s.w * dt;
        if (s.th - s.len > TH_MAX) {
          spawn(s, false);
          continue;
        }
        const [r, g, b] = COLORS[s.c];
        ctx.lineWidth = s.lw;
        // tail -> head in three chunks of rising brightness
        for (let k = 0; k < 3; k++) {
          const t0 = s.th - s.len * (1 - k / 3), t1 = s.th - s.len * (1 - (k + 1) / 3);
          ctx.beginPath();
          let e = 0;
          for (let i = 0; i <= SEG; i++) {
            const th = Math.max(-TH_MAX, Math.min(TH_MAX, t0 + ((t1 - t0) * i) / SEG));
            const x = cx + f * Math.tan(th), y = cy + (fy * s.y) / Math.cos(th);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
            if (i === SEG / 2) e = Math.min(1, (1 - Math.abs(th) / TH_MAX) * 4); // edge fade
          }
          ctx.strokeStyle = `rgba(${r},${g},${b},${(s.a * e * (0.25 + 0.375 * k)).toFixed(3)})`;
          ctx.stroke();
        }
      }
    };

    const frame = (t: number) => {
      const dt = last ? Math.min(0.05, (t - last) / 1000) : 0.016;
      last = t;
      draw(dt);
      raf = onScreen ? requestAnimationFrame(frame) : 0;
    };

    resize();
    const ro = new ResizeObserver(() => {
      resize();
      if (reduce || !onScreen) draw(0);
    });
    ro.observe(cv);

    const io = new IntersectionObserver(([e]) => {
      onScreen = e.isIntersecting;
      if (reduce) {
        draw(0);
        return;
      }
      if (onScreen && !raf) {
        last = 0;
        raf = requestAnimationFrame(frame);
      }
    });
    io.observe(cv);

    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
      ro.disconnect();
    };
  }, [count]);

  return <canvas ref={ref} className={className} aria-hidden="true" />;
}
