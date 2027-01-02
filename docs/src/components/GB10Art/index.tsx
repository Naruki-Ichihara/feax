import type {ReactNode} from 'react';
import {useEffect, useRef} from 'react';
import data from './segments.json';

/* The GB10 article's opening figure: one chip, drawn in thin lines, that turns into the
   desktop box and the laptop built around it. The figure stays in place (sticky) while the page scrolls through a
   tall stage, and the scroll position inside the stage sets the mix, so the change is slow
   and plain to see. Every stroke is a straight segment with a partner in the other scene
   (docs/figures/gb10_art.py). Nothing moves on its own: the drawing changes only as far as
   the reader scrolls, so it runs under reduced motion too. Without script the stage stays
   short and the first scene shows. */

type Seg = [number, number, number, number, string, number, number];
const A = data.a as Seg[];
const B = data.b as Seg[];
const [VX, VY, VW, VH] = data.viewBox as number[];

const rgb = (h: string) => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const RA = A.map(s => rgb(s[4]));
const RB = B.map(s => rgb(s[4]));
const ease = (t: number) => t * t * (3 - 2 * t);

export default function GB10Art({label, children}: {label: string; children?: ReactNode}): ReactNode {
  const svg = useRef<SVGSVGElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const sticky = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = svg.current, st = stage.current, sk = sticky.current;
    if (!el || !st || !sk) return undefined;
    st.dataset.live = '1';
    const lines = Array.from(el.querySelectorAll('line'));
    let last = -1, frame = 0;
    const draw = () => {
      frame = 0;
      // progress through the stage while the figure is held: 0 when it sticks, 1 when it leaves
      const r = st.getBoundingClientRect(), top = parseFloat(getComputedStyle(sk).top) || 0;
      const run = r.height - sk.offsetHeight;
      const p = run > 0 ? Math.min(1, Math.max(0, (top - r.top) / run)) : 0;
      if (Math.abs(p - last) < 1e-3) return;
      last = p;
      const e = ease(p);
      for (let i = 0; i < lines.length; i++) {
        const a = A[i], b = B[i], ln = lines[i];
        // each stroke moves on its own short window, so the change sweeps across the figure
        const d = Math.min(1, Math.max(0, (e - 0.25 * (i / lines.length)) / 0.75));
        const m = (k: number) => (a[k] as number) * (1 - d) + (b[k] as number) * d;
        ln.setAttribute('x1', m(0).toFixed(1)); ln.setAttribute('y1', m(1).toFixed(1));
        ln.setAttribute('x2', m(2).toFixed(1)); ln.setAttribute('y2', m(3).toFixed(1));
        const ca = RA[i], cb = RB[i];
        ln.setAttribute('stroke', `rgb(${[0, 1, 2].map(k => Math.round(ca[k] * (1 - d) + cb[k] * d)).join(',')})`);
        ln.setAttribute('stroke-width', m(5).toFixed(2));
        ln.setAttribute('stroke-opacity', m(6).toFixed(2));
      }
    };
    // hold the figure at the middle of the viewport
    const centre = () => { sk.style.top = `${Math.max(0, (window.innerHeight - sk.offsetHeight) / 2)}px`; };
    const onScroll = () => { if (!frame) frame = requestAnimationFrame(draw); };
    const onResize = () => { centre(); last = -1; onScroll(); };
    centre();
    draw();
    window.addEventListener('scroll', onScroll, {passive: true});
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onResize);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <div ref={stage} className="fx-gb10-stage">
      <div ref={sticky} className="fx-gb10-sticky">
        <svg ref={svg} className="fx-gb10-art" viewBox={`${VX} ${VY} ${VW} ${VH}`} role="img" aria-label={label}
          fill="none" strokeLinecap="round">
          {A.map((s, i) => (
            <line key={i} x1={s[0]} y1={s[1]} x2={s[2]} y2={s[3]} stroke={s[4]} strokeWidth={s[5]} strokeOpacity={s[6]} />
          ))}
        </svg>
        {children}
      </div>
    </div>
  );
}
