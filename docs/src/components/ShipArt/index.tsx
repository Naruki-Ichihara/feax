import React, {useEffect, useRef} from 'react';
import type {ReactNode} from 'react';

/* FEAX shipped as a container, in the line work of DistributeArt: four image layers drop one
   by one into an open shipping container and the roof slides shut on them. Then it all comes
   apart again. */

type V2 = [number, number];

/* isometric projection: x right-down, y left-down, z up */
const S = 360;
const C30 = Math.cos(Math.PI / 6);
const iso = (x: number, y: number, z = 0): V2 => [(x - y) * C30 * S, (x + y) * 0.5 * S - z * S];

const W = 640, H = 700, OX = 165, OY = 366;

const LEN = 1.0;    // container length, along x
const DEP = 0.42;   // its depth, along y
const HGT = 0.42;   // its height
const PLATE = 0.035;            // thickness of a layer
const LAYER_Z0 = 0.03;          // the first layer, landed
const LAYER_DZ = 0.095;         // pitch of the landed layers
const LAYER_LIFT = 0.45;        // how far above its landed height a layer waits
const ROOF_SLIDE = 0.75;        // how far along x the roof waits
const LAYERS = ['python', 'jax', 'feax 497 KB', 'tesseract api'];
const PANEL = 'var(--sa-bg)';   // the page behind the drawing, set by .shipPanel

function seg(a: V2, b: V2) { return `M${(a[0] + OX).toFixed(1)} ${(a[1] + OY).toFixed(1)}L${(b[0] + OX).toFixed(1)} ${(b[1] + OY).toFixed(1)}`; }
function poly(ps: V2[]) { return ps.map((q, i) => `${i ? 'L' : 'M'}${(q[0] + OX).toFixed(1)} ${(q[1] + OY).toFixed(1)}`).join('') + 'Z'; }
const rect = (x0: number, y0: number, x1: number, y1: number, z: number) =>
  [iso(x0, y0, z), iso(x1, y0, z), iso(x1, y1, z), iso(x0, y1, z)];

/** A line drawn three times, orange and blue a pixel either side of a core in the text colour. */
function Fringe({d, w = 1.1, core = 1}: {d: string; w?: number; core?: number}) {
  return (
    <g>
      <path d={d} stroke="#ff7a1a" strokeOpacity={0.55} strokeWidth={w} transform="translate(-1.2 0)" />
      <path d={d} stroke="#2aa8ff" strokeOpacity={0.55} strokeWidth={w} transform="translate(1.2 0)" />
      <path d={d} stroke="currentColor" strokeOpacity={core} strokeWidth={1.2} />
    </g>
  );
}

/* the container: front edges in fringe, corrugated long side, doors at x = LEN */
function containerPaths() {
  const b = rect(0, 0, LEN, DEP, 0), t = rect(0, 0, LEN, DEP, HGT);
  // corners: 0 = (0,0) back, 1 = (L,0) right, 2 = (L,D) front, 3 = (0,D) left
  const front = seg(b[1], b[2]) + seg(b[2], b[3]) + seg(b[1], t[1]) + seg(b[2], t[2]) + seg(b[3], t[3])
    + poly(t);
  let ribs = '';
  for (let x = 0.04; x < LEN - 0.02; x += 0.04) ribs += seg(iso(x, DEP, 0.025), iso(x, DEP, HGT - 0.025));
  // doors: the split, four lock bars, the hinges' frame
  let doors = seg(iso(LEN, DEP / 2, 0.01), iso(LEN, DEP / 2, HGT - 0.01));
  for (const y of [0.07, 0.15, 0.27, 0.35]) doors += seg(iso(LEN, y, 0.03), iso(LEN, y, HGT - 0.03));
  doors += poly([iso(LEN, 0.02, 0.02), iso(LEN, DEP - 0.02, 0.02), iso(LEN, DEP - 0.02, HGT - 0.02), iso(LEN, 0.02, HGT - 0.02)]);
  // corner castings: small squares at the top corners of the visible faces
  const c = 0.03;
  const casts = [[LEN, 0], [LEN, DEP], [0, DEP]].map(([x, y]) =>
    poly([iso(x, y, HGT), iso(x, y, HGT - c), iso(x - (x ? c : -c), y, HGT - c), iso(x - (x ? c : -c), y, HGT)])).join('');
  // the two visible walls, filled with the panel colour so what is inside stays hidden
  const walls = poly([b[3], b[2], t[2], t[3]]) + poly([b[1], b[2], t[2], t[1]]);
  return {front, ribs, doors, casts, walls};
}

function layerPaths(z: number) {
  const i = 0.035;
  return {top: poly(rect(i, i, LEN - i, DEP - i, z + PLATE)), lab: iso(LEN - i, i, z + PLATE / 2)};
}

export default function ShipArt({className}: {className?: string}): ReactNode {
  const svg = useRef<SVGSVGElement>(null);
  const layerRefs = useRef<(SVGGElement | null)[]>([]);
  const roofRef = useRef<SVGGElement>(null);
  const tagRef = useRef<SVGGElement>(null);

  const box = containerPaths();
  const roof = poly(rect(0.01, 0.01, LEN - 0.01, DEP - 0.01, HGT + 0.012));
  let roofRibs = '';
  for (let x = 0.08; x < LEN - 0.04; x += 0.08) roofRibs += seg(iso(x, 0.02, HGT + 0.012), iso(x, DEP - 0.02, HGT + 0.012));

  useEffect(() => {
    const el = svg.current;
    if (!el) return undefined;
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    // drop[i] in [0, 1]: 0 waiting above, 1 landed; r: roof, 0 off to the side, 1 shut
    const apply = (drop: number[], r: number) => {
      drop.forEach((d, i) => {
        const g = layerRefs.current[i];
        if (!g) return;
        g.setAttribute('transform', `translate(0 ${(-(1 - d) * LAYER_LIFT * S).toFixed(2)})`);
        g.style.opacity = String(0.35 + 0.65 * Math.min(1, d * 3 + (d > 0 ? 0.2 : 0)));
      });
      const rf = roofRef.current;
      if (rf) {
        const [dx, dy] = iso((1 - r) * ROOF_SLIDE, 0, 0);
        rf.setAttribute('transform', `translate(${dx.toFixed(2)} ${dy.toFixed(2)})`);
        rf.style.opacity = String(r);
      }
      if (tagRef.current) tagRef.current.style.opacity = String(r);
    };
    if (still) { apply([1, 1, 1, 1], 1); return undefined; }
    const smooth = (u: number) => { const v = Math.min(1, Math.max(0, u)); return v * v * (3 - 2 * v); };
    const T = 10.5;
    let raf = 0, on = true;
    const t0 = performance.now();
    const frame = (now: number) => {
      raf = 0;
      if (!on) return;
      const t = (((now - t0) / 1000) % T + T) % T;
      // the layers drop one by one (0.6-3.9 s), the roof slides shut (4.0-5.0), held;
      // back: the roof (8.3-9.0), then the layers rise together (9.0-10.1)
      const up = t < 9 ? 0 : smooth((t - 9) / 1.1);
      const drop = LAYERS.map((_, i) => (t < 9 ? smooth((t - (0.6 + 0.8 * i)) / 0.9) : 1 - up));
      const r = t < 4 ? 0 : t < 5 ? smooth(t - 4) : t < 8.3 ? 1 : t < 9 ? 1 - smooth((t - 8.3) / 0.7) : 0;
      apply(drop, r);
      raf = requestAnimationFrame(frame);
    };
    const io = new IntersectionObserver(([en]) => {
      on = en.isIntersecting;
      if (on && !raf) raf = requestAnimationFrame(frame);
    });
    io.observe(el);
    apply([0, 0, 0, 0], 0);
    return () => { io.disconnect(); if (raf) cancelAnimationFrame(raf); };
  }, []);

  const tagAt = iso(0, 0, HGT);   // above the top back corner, the highest point of the box
  return (
    <div className={className}>
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label="Image layers (Python, JAX, FEAX, the Tesseract API) dropping into a shipping container, which is then sealed."
        style={{display: 'block', width: '100%', height: 'auto'}}>
        {/* the layers */}
        {LAYERS.map((name, i) => {
          const l = layerPaths(LAYER_Z0 + i * LAYER_DZ);
          return (
            <g key={name} ref={r => { layerRefs.current[i] = r; }} fill="none" strokeLinecap="round" strokeLinejoin="round">
              <Fringe d={l.top} core={0.7} />
              <text x={l.lab[0] + OX + 32} y={l.lab[1] + OY + 4} fill="currentColor" fillOpacity={0.72} stroke="none"
                fontFamily="var(--ifm-font-family-monospace)" fontSize={13} letterSpacing="0.08em">{name}</text>
            </g>
          );
        })}

        {/* the container, front: opaque walls, so a layer vanishes as it goes in */}
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          <path d={box.walls} fill={PANEL} stroke="none" />
          <path d={box.ribs} stroke="currentColor" strokeOpacity={0.16} strokeWidth={0.7} />
          <path d={box.doors} stroke="currentColor" strokeOpacity={0.32} strokeWidth={0.8} />
          <path d={box.casts} stroke="currentColor" strokeOpacity={0.55} strokeWidth={0.8} />
          <Fringe d={box.front} />
        </g>

        {/* the roof */}
        <g ref={roofRef} fill="none" strokeLinecap="round" strokeLinejoin="round" style={{opacity: 0}}>
          <path d={roof} fill={PANEL} stroke="none" />
          <path d={roofRibs} stroke="currentColor" strokeOpacity={0.22} strokeWidth={0.7} />
          <Fringe d={roof} />
        </g>

        <g fill="currentColor" fillOpacity={0.72} fontFamily="var(--ifm-font-family-monospace)" fontSize={13} letterSpacing="0.08em">
          <g ref={tagRef} style={{opacity: 0}}>
            <text x={tagAt[0] + OX} y={tagAt[1] + OY - 32} textAnchor="middle">ghcr.io</text>
            <text x={tagAt[0] + OX} y={tagAt[1] + OY - 14} textAnchor="middle" fill="var(--ifm-color-primary)">338 MB</text>
          </g>
        </g>
      </svg>
    </div>
  );
}
