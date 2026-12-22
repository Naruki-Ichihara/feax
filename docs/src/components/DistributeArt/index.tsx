import React, {useEffect, useMemo, useRef} from 'react';
import type {ReactNode} from 'react';

/* One unstructured mesh, split four ways: a plate with a hole, meshed by Delaunay with the
   size graded to the hole, cut by recursive coordinate bisection into four subdomains. Drawn
   in isometric line work: the whole mesh dotted above, the four parts below as slabs that
   draw apart and back, with dashed lines tying the interface nodes they share. */

type V2 = [number, number];
type Tri = [number, number, number];

function lcg(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const HOLE: V2 = [0.64, 0.38];
const HOLE_R = 0.15;
const size = (x: number, y: number) => {
  const d = Math.hypot(x - HOLE[0], y - HOLE[1]) - HOLE_R;
  return 0.022 + 0.05 * Math.min(1, Math.max(0, d) / 0.55);
};

function samplePoints(): V2[] {
  const rnd = lcg(7);
  const pts: V2[] = [];
  const far = (x: number, y: number, h: number) =>
    pts.every(([px, py]) => (px - x) ** 2 + (py - y) ** 2 > (0.8 * h) ** 2);
  // boundary: the square's edges and the hole, spaced by the size function
  const edge = (a: V2, b: V2) => {
    let t = 0;
    while (t < 1) {
      const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
      pts.push([x, y]);
      t += size(x, y) / Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
  };
  edge([0, 0], [1, 0]); edge([1, 0], [1, 1]); edge([1, 1], [0, 1]); edge([0, 1], [0, 0]);
  const nh = Math.round((2 * Math.PI * HOLE_R) / size(HOLE[0] + HOLE_R, HOLE[1]));
  for (let i = 0; i < nh; i++) {
    const a = (2 * Math.PI * i) / nh;
    pts.push([HOLE[0] + HOLE_R * Math.cos(a), HOLE[1] + HOLE_R * Math.sin(a)]);
  }
  // interior: dart throwing against the local size
  for (let k = 0; k < 20000; k++) {
    const x = 0.02 + 0.96 * rnd(), y = 0.02 + 0.96 * rnd();
    if (Math.hypot(x - HOLE[0], y - HOLE[1]) < HOLE_R + 0.4 * size(x, y)) continue;
    const h = size(x, y);
    if (x < 0.6 * h || y < 0.6 * h || x > 1 - 0.6 * h || y > 1 - 0.6 * h) continue;
    if (far(x, y, h)) pts.push([x, y]);
  }
  return pts;
}

/** Bowyer–Watson Delaunay triangulation. */
function delaunay(p: V2[]): Tri[] {
  const n = p.length;
  const P = [...p, [-10, -10], [12, -10], [0.5, 14]] as V2[];
  let tris: Tri[] = [[n, n + 1, n + 2]];
  const circ = (t: Tri) => {
    const [a, b, c] = t.map(i => P[i]);
    const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    const a2 = a[0] ** 2 + a[1] ** 2, b2 = b[0] ** 2 + b[1] ** 2, c2 = c[0] ** 2 + c[1] ** 2;
    const ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
    const uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
    return [ux, uy, (a[0] - ux) ** 2 + (a[1] - uy) ** 2];
  };
  let cc = tris.map(circ);
  for (let i = 0; i < n; i++) {
    const [x, y] = P[i];
    const bad: number[] = [];
    cc.forEach(([ux, uy, r2], k) => { if ((x - ux) ** 2 + (y - uy) ** 2 < r2) bad.push(k); });
    const count = new Map<string, [number, number]>();
    const seen = new Map<string, number>();
    for (const k of bad) {
      const t = tris[k];
      for (const [u, v] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]) {
        const key = u < v ? `${u},${v}` : `${v},${u}`;
        seen.set(key, (seen.get(key) ?? 0) + 1);
        count.set(key, [u, v]);
      }
    }
    const badSet = new Set(bad);
    const keep = tris.filter((_, k) => !badSet.has(k));
    const keepC = cc.filter((_, k) => !badSet.has(k));
    for (const [key, m] of seen) {
      if (m !== 1) continue;
      const [u, v] = count.get(key)!;
      const t: Tri = [u, v, i];
      keep.push(t); keepC.push(circ(t));
    }
    tris = keep; cc = keepC;
  }
  return tris.filter(t => t.every(i => i < n));
}

function buildMesh() {
  const pts = samplePoints();
  const tris = delaunay(pts).filter(t => {
    const cx = (pts[t[0]][0] + pts[t[1]][0] + pts[t[2]][0]) / 3;
    const cy = (pts[t[0]][1] + pts[t[1]][1] + pts[t[2]][1]) / 3;
    return Math.hypot(cx - HOLE[0], cy - HOLE[1]) > HOLE_R;
  });
  const cen = tris.map(t => [0, 1].map(d => (pts[t[0]][d] + pts[t[1]][d] + pts[t[2]][d]) / 3) as V2);
  // recursive coordinate bisection along u = x - y (across the picture): the median, then
  // each half's median, so the four parts lie side by side above their four GPUs
  const median = (a: number[]) => { const q = [...a].sort((u, v) => u - v); return q[q.length >> 1]; };
  const us = cen.map(c => c[0] - c[1]);
  const m0 = median(us);
  const mL = median(us.filter(u => u < m0)), mR = median(us.filter(u => u >= m0));
  const cuts = [-Infinity, mL, m0, mR, Infinity];
  const part = us.map(u => (u < m0 ? (u < mL ? 0 : 1) : (u < mR ? 2 : 3)));
  const parts = [0, 1, 2, 3].map(k => {
    const ts = tris.filter((_, i) => part[i] === k);
    const ec = new Map<string, number>();
    for (const t of ts) for (const [u, v] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]) {
      const key = u < v ? `${u},${v}` : `${v},${u}`;
      ec.set(key, (ec.get(key) ?? 0) + 1);
    }
    const inner: [number, number][] = [], bound: [number, number][] = [];
    for (const [key, m] of ec) {
      const e = key.split(',').map(Number) as [number, number];
      (m === 1 ? bound : inner).push(e);
    }
    const c = ts.reduce((a, t) => {
      const q = cen[tris.indexOf(t)];
      return [a[0] + q[0] / ts.length, a[1] + q[1] / ts.length];
    }, [0, 0] as V2);
    const vs = new Set(ts.flat());
    return {inner, bound, centroid: c, verts: vs, lo: cuts[k], hi: cuts[k + 1]};
  });
  // interface nodes: in exactly two parts; every other one, for a lighter drawing
  const links: {v: number; a: number; b: number}[] = [];
  pts.forEach((_, v) => {
    const owners = parts.map((p, k) => (p.verts.has(v) ? k : -1)).filter(k => k >= 0);
    if (owners.length === 2) links.push({v, a: owners[0], b: owners[1]});
  });
  const allEdges = new Set<string>();
  for (const t of tris) for (const [u, v] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
    allEdges.add(u < v ? `${u},${v}` : `${v},${u}`);
  return {
    pts, parts,
    edges: [...allEdges].map(k => k.split(',').map(Number) as [number, number]),
    links: links.filter((_, i) => i % 2 === 0),
  };
}

/* isometric projection: x right-down, y left-down, z up; screen x depends on x - y only */
const S = 226;
const C30 = Math.cos(Math.PI / 6);
const iso = (x: number, y: number, z = 0): V2 => [(x - y) * C30 * S, (x + y) * 0.5 * S - z * S];

const GHOST_Z = 1.25;   // the whole mesh, above
const SLAB = 0.07;      // thickness of each part
const GPU_PITCH = 0.58;  // spacing of the GPUs along u
const GPU_Z = -0.95;    // the GPUs, below
const GPU_HALF = 0.1;   // half the side of a GPU board
const GPU_T = 0.045;    // its thickness

const W = 640, H = 700, OX = 320, OY = 305;

function seg(a: V2, b: V2) { return `M${(a[0] + OX).toFixed(1)} ${(a[1] + OY).toFixed(1)}L${(b[0] + OX).toFixed(1)} ${(b[1] + OY).toFixed(1)}`; }
function poly(ps: V2[]) { return ps.map((q, i) => `${i ? 'L' : 'M'}${(q[0] + OX).toFixed(1)} ${(q[1] + OY).toFixed(1)}`).join('') + 'Z'; }

/** A line drawn three times, orange and blue a pixel either side of a white core. */
function Fringe({d, w = 1.1, core = 0.85}: {d: string; w?: number; core?: number}) {
  return (
    <g style={{mixBlendMode: 'screen'}}>
      <path d={d} stroke="#ff7a1a" strokeWidth={w} transform="translate(-1.2 0)" />
      <path d={d} stroke="#2aa8ff" strokeWidth={w} transform="translate(1.2 0)" />
      <path d={d} stroke={`rgba(255,255,255,${core})`} strokeWidth={0.7} />
    </g>
  );
}

export default function DistributeArt({className}: {className?: string}): ReactNode {
  const mesh = useMemo(buildMesh, []);
  const svg = useRef<SVGSVGElement>(null);
  const partRefs = useRef<(SVGGElement | null)[]>([]);
  const linkRefs = useRef<(SVGPathElement | null)[]>([]);
  const dropRefs = useRef<(SVGPathElement | null)[]>([]);
  const busRefs = useRef<(SVGPathElement | null)[]>([]);

  // the GPUs stand evenly along u = x - y; each part draws apart until its centroid is over
  // its GPU
  const slot = (k: number) => (k - 1.5) * GPU_PITCH;
  const shift = (k: number, e: number): V2 => {
    const c = mesh.parts[k].centroid;
    const t = (slot(k) - (c[0] - c[1])) * e;
    return [t / 2, -t / 2];
  };
  const offset = (k: number, e: number): V2 => { const [a, b] = shift(k, e); return iso(a, b); };
  const owner = (c: V2) => { const u = c[0] - c[1]; return mesh.parts.findIndex(p => u >= p.lo && u < p.hi + 1e-9); };
  const drops: {c: V2; k: number}[] = ([[0, 0], [1, 0], [1, 1], [0, 1]] as V2[]).map(c => ({c, k: owner(c)}));

  // each GPU on the line x + y = 1, at its slot
  const gpu = mesh.parts.map((_, k) => ({x: (1 + slot(k)) / 2, y: (1 - slot(k)) / 2}));

  useEffect(() => {
    const el = svg.current;
    if (!el) return undefined;
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const apply = (e: number, dash: number, f: number) => {
      mesh.parts.forEach((p, k) => {
        const [dx, dy] = offset(k, e);
        partRefs.current[k]?.setAttribute('transform', `translate(${dx.toFixed(2)} ${dy.toFixed(2)})`);
        const bus = busRefs.current[k];
        if (bus) {
          const c = iso(p.centroid[0], p.centroid[1], -SLAB);
          const g = iso(gpu[k].x, gpu[k].y, GPU_Z);
          // the line grows from the part down to its GPU, by f
          const a: V2 = [c[0] + dx, c[1] + dy];
          bus.setAttribute('d', seg(a, [a[0] + (g[0] - a[0]) * f, a[1] + (g[1] - a[1]) * f]));
          bus.style.opacity = f > 0 ? '1' : '0';
          bus.style.strokeDashoffset = String(dash);
        }
      });
      mesh.links.forEach((l, i) => {
        const q = linkRefs.current[i];
        if (!q) return;
        const v = iso(mesh.pts[l.v][0], mesh.pts[l.v][1]);
        const a = offset(l.a, e), b = offset(l.b, e);
        q.setAttribute('d', seg([v[0] + a[0], v[1] + a[1]], [v[0] + b[0], v[1] + b[1]]));
        q.style.opacity = String(Math.min(1, e * 1.4));
        q.style.strokeDashoffset = String(dash * 0.5);
      });
      drops.forEach((d, i) => {
        const q = dropRefs.current[i];
        if (!q) return;
        const [dx, dy] = offset(d.k, e);
        const bot = iso(d.c[0], d.c[1]);
        q.setAttribute('d', seg(iso(d.c[0], d.c[1], GHOST_Z), [bot[0] + dx, bot[1] + dy]));
      });
    };
    if (still) { apply(1, 0, 1); return undefined; }
    const smooth = (u: number) => u * u * (3 - 2 * u);
    const T = 10;
    let raf = 0, on = true;
    const t0 = performance.now();
    const frame = (now: number) => {
      raf = 0;
      if (!on) return;
      const t = (((now - t0) / 1000) % T + T) % T;
      // apart (1.2-3.4 s), then the lines down to the GPUs (3.4-4.4), held; the lines back up
      // (6.6-7.6), then together again (7.6-9.4)
      const e = t < 1.2 ? 0 : t < 3.4 ? smooth((t - 1.2) / 2.2) : t < 7.6 ? 1 : t < 9.4 ? 1 - smooth((t - 7.6) / 1.8) : 0;
      const f = t < 3.4 ? 0 : t < 4.4 ? smooth(t - 3.4) : t < 6.6 ? 1 : t < 7.6 ? 1 - smooth(t - 6.6) : 0;
      apply(e, -(now - t0) / 60, f);
      raf = requestAnimationFrame(frame);
    };
    const io = new IntersectionObserver(([en]) => {
      on = en.isIntersecting;
      if (on && !raf) raf = requestAnimationFrame(frame);
    });
    io.observe(el);
    apply(0, 0, 0);
    return () => { io.disconnect(); if (raf) cancelAnimationFrame(raf); };
  }, [mesh]);

  const P = (v: number, z = 0) => iso(mesh.pts[v][0], mesh.pts[v][1], z);
  const path = (es: [number, number][], z = 0) => es.map(([u, v]) => seg(P(u, z), P(v, z))).join('');
  const square = (z: number) => poly([iso(0, 0, z), iso(1, 0, z), iso(1, 1, z), iso(0, 1, z)]);
  const hole = (z: number) => poly(Array.from({length: 64}, (_, i) => {
    const a = (2 * Math.PI * i) / 64;
    return iso(HOLE[0] + HOLE_R * Math.cos(a), HOLE[1] + HOLE_R * Math.sin(a), z);
  }));

  const board = (k: number) => {
    const {x, y} = gpu[k], h = GPU_HALF, z = GPU_Z;
    const top = [iso(x - h, y - h, z), iso(x + h, y - h, z), iso(x + h, y + h, z), iso(x - h, y + h, z)];
    const bot = [iso(x - h, y - h, z - GPU_T), iso(x + h, y - h, z - GPU_T), iso(x + h, y + h, z - GPU_T), iso(x - h, y + h, z - GPU_T)];
    const c = 0.42 * h;
    const die = poly([iso(x - c, y - c, z), iso(x + c, y - c, z), iso(x + c, y + c, z), iso(x - c, y + c, z)]);
    // memory stacks either side of the die
    const hbm = [-1, 1].map(sg => poly([
      iso(x - 0.75 * h, y + sg * 0.55 * h - 0.12 * h, z), iso(x - 0.75 * h, y + sg * 0.55 * h + 0.12 * h, z),
      iso(x + 0.75 * h, y + sg * 0.55 * h + 0.12 * h, z), iso(x + 0.75 * h, y + sg * 0.55 * h - 0.12 * h, z),
    ])).join('');
    const legs = [1, 2, 3].map(i => seg(top[i], bot[i])).join('');
    const under = seg(bot[1], bot[2]) + seg(bot[2], bot[3]);
    const lab = iso(x + h, y + h, z - GPU_T);
    return {top: poly(top), die, hbm, legs, under, lab};
  };

  return (
    <div className={className}>
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label="One unstructured mesh, split into four subdomains, each wired to its own GPU, joined by the nodes they share."
        style={{display: 'block', width: '100%', height: 'auto'}}>
        <defs>
          <filter id="da-glow" x="-10%" y="-10%" width="120%" height="120%">
            <feGaussianBlur stdDeviation="1.4" result="b" />
            <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
        </defs>
        {/* the whole mesh, above */}
        <g fill="none" strokeLinecap="round">
          <path d={path(mesh.edges, GHOST_Z)} stroke="rgba(255,255,255,0.10)" strokeWidth={0.6} />
          <path d={square(GHOST_Z)} stroke="rgba(255,255,255,0.75)" strokeWidth={1.1} strokeDasharray="0.1 4.2" />
          <path d={hole(GHOST_Z)} stroke="rgba(255,255,255,0.6)" strokeWidth={1.1} strokeDasharray="0.1 4.2" />
        </g>
        <g fill="none" stroke="rgba(255,255,255,0.3)" strokeWidth={0.9} strokeDasharray="0.1 4" strokeLinecap="round">
          {drops.map((_, i) => <path key={i} ref={r => { dropRefs.current[i] = r; }} />)}
        </g>
        {/* the GPUs, below, and the lines that feed them */}
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          {mesh.parts.map((_, k) => {
            const b = board(k);
            return (
              <g key={k}>
                <path d={b.under} stroke="rgba(255,255,255,0.22)" strokeWidth={0.8} />
                <path d={b.legs} stroke="rgba(255,255,255,0.3)" strokeWidth={0.8} />
                <path d={b.hbm} stroke="rgba(255,255,255,0.3)" strokeWidth={0.7} />
                <path d={b.die} stroke="rgba(255,255,255,0.5)" strokeWidth={0.8} />
                <Fringe d={b.top} />
              </g>
            );
          })}
        </g>
        <g fill="none" stroke="#ff8a2a" strokeWidth={1} strokeDasharray="1.5 3.5" strokeLinecap="round" filter="url(#da-glow)">
          {mesh.parts.map((_, k) => <path key={k} ref={r => { busRefs.current[k] = r; }} />)}
        </g>
        {/* the four parts, back to front */}
        {[0, 1, 2, 3].map(k => {
          const p = mesh.parts[k];
          return (
            <g key={k} ref={r => { partRefs.current[k] = r; }} fill="none" strokeLinecap="round">
              <path d={path(p.bound, -SLAB)} stroke="rgba(255,255,255,0.16)" strokeWidth={0.8} />
              <path d={path(p.inner)} stroke="rgba(255,255,255,0.26)" strokeWidth={0.6} />
              <Fringe d={path(p.bound)} />
            </g>
          );
        })}
        {/* the nodes the parts share */}
        <g fill="none" stroke="#ff8a2a" strokeWidth={1} strokeDasharray="1.5 3" strokeLinecap="round" filter="url(#da-glow)">
          {mesh.links.map((_, i) => <path key={i} ref={r => { linkRefs.current[i] = r; }} style={{opacity: 0}} />)}
        </g>
        <g fill="rgba(255,255,255,0.6)" fontFamily="var(--ifm-font-family-monospace)" fontSize={13} letterSpacing="0.08em">
          {mesh.parts.map((_, k) => {
            const b = board(k);
            return <text key={k} x={b.lab[0] + OX} y={b.lab[1] + OY + 22} textAnchor="middle">GPU {k}</text>;
          })}
          <text x={OX + iso(1, 0, GHOST_Z)[0] + 16} y={OY + iso(1, 0, GHOST_Z)[1] + 4}>one mesh</text>
        </g>
      </svg>
    </div>
  );
}
