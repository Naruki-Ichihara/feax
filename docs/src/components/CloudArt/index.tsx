import type {ReactNode} from 'react';

/* FEAX on a rented GPU, in the site's isometric line work (as ShipArt and DistributeArt).
   Three objects on one diagonal: your laptop (lower left), the GPU instance (centre: a
   server with the FEAX container at the back of its lid and four GPU boards in front),
   and the registry (upper right). The ssh line and the pull line join them; every label
   sits centred under its object. Ink in currentColor on a transparent background; the
   moving dashes stop under reduced motion. */

type V2 = [number, number];
const S = 118;
const C30 = Math.cos(Math.PI / 6);
const W = 820, H = 420;

/** Isometric projection of (x, y, z), placed at screen offset o. */
const at = (o: V2) => (x: number, y: number, z = 0): V2 =>
  [o[0] + (x - y) * C30 * S, o[1] + (x + y) * 0.5 * S - z * S];
const P = (q: V2) => `${q[0].toFixed(1)} ${q[1].toFixed(1)}`;
const poly = (ps: V2[]) => 'M' + ps.map(P).join('L') + 'Z';
const seg = (a: V2, b: V2) => `M${P(a)}L${P(b)}`;

function box(iso: ReturnType<typeof at>, x: number, y: number, z: number, dx: number, dy: number, dz: number) {
  const t = [iso(x, y, z + dz), iso(x + dx, y, z + dz), iso(x + dx, y + dy, z + dz), iso(x, y + dy, z + dz)];
  const b = [iso(x, y, z), iso(x + dx, y, z), iso(x + dx, y + dy, z), iso(x, y + dy, z)];
  return {
    fill: poly([t[0], t[1], b[1], b[2], b[3], t[3]]),
    outline: poly([t[0], t[1], b[1], b[2], b[3], t[3]]) + seg(t[2], b[2]) + seg(t[1], t[2]) + seg(t[2], t[3]),
    t, b,
  };
}

function Fringe({d, w = 1.1}: {d: string; w?: number}) {
  return (
    <g>
      <path d={d} stroke="#ff7a1a" strokeOpacity={0.55} strokeWidth={w} transform="translate(-1.2 0)" />
      <path d={d} stroke="#2aa8ff" strokeOpacity={0.55} strokeWidth={w} transform="translate(1.2 0)" />
      <path d={d} stroke="currentColor" strokeWidth={1.2} />
    </g>
  );
}

export default function CloudArt({className}: {className?: string}): ReactNode {
  // ---- laptop, lower left
  const L = at([140, 270]);
  const lb = box(L, -0.42, -0.3, 0, 0.84, 0.6, 0.035);
  const screen = [L(-0.42, -0.3, 0.035), L(0.42, -0.3, 0.035), L(0.42, -0.38, 0.6), L(-0.42, -0.38, 0.6)];
  const inner = [L(-0.36, -0.305, 0.08), L(0.36, -0.305, 0.08), L(0.36, -0.37, 0.55), L(-0.36, -0.37, 0.55)];
  const keys = [0.0, 0.1, 0.2].map(v => seg(L(-0.32, v - 0.12, 0.035), L(0.32, v - 0.12, 0.035))).join('');
  const pad = poly([L(-0.12, 0.14, 0.035), L(0.12, 0.14, 0.035), L(0.12, 0.26, 0.035), L(-0.12, 0.26, 0.035)]);

  // ---- GPU instance, centre
  const G = at([420, 250]);
  const SW = 1.5, SD = 1.0, SH = 0.36;
  const srv = box(G, -SW / 2, -SD / 2, 0, SW, SD, SH);
  const vents = Array.from({length: 8}, (_, i) => {
    const y = -SD / 2 + 0.1 + i * 0.115;
    return seg(G(SW / 2, y, 0.07), G(SW / 2, y, SH - 0.07));
  }).join('');
  const ctr = box(G, -0.62, -0.42, SH, 1.24, 0.38, 0.3);
  const ribs = Array.from({length: 11}, (_, i) => {
    const x = -0.62 + 0.103 * (i + 1);
    return seg(G(x, -0.04, SH + 0.03), G(x, -0.04, SH + 0.27));
  }).join('');
  const boards = [0, 1, 2, 3].map(k => box(G, -0.66 + k * 0.335, 0.06, SH, 0.28, 0.36, 0.035));
  const dies = [0, 1, 2, 3].map(k => {
    const x = -0.66 + k * 0.335 + 0.08, y = 0.15, z = SH + 0.035;
    return poly([G(x, y, z), G(x + 0.12, y, z), G(x + 0.12, y + 0.18, z), G(x, y + 0.18, z)]);
  }).join('');

  // ---- registry, upper right
  const R = at([705, 92]);
  const slabs = [0, 0.17].map(z => box(R, -0.42, -0.22, z, 0.84, 0.44, 0.11));

  // ---- the two links
  const sshA = L(0.42, -0.34, 0.3), sshB = G(-SW / 2, 0.05, SH * 0.55);
  const pullA = R(0, 0.22, 0), pullB = G(0.3, -0.23, SH + 0.3);
  const mid = (a: V2, b: V2): V2 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const sshM = mid(sshA, sshB), pullM = mid(pullA, pullB);
  // labels: centred under each object, the same gap below its lowest point
  const GAP = 30;
  const bottom = (bx: {b: V2[]}) => Math.max(...bx.b.map(q => q[1]));

  return (
    <div className={className}>
      <style>{`
        .ca-flow { animation: ca-dash 1.6s linear infinite; }
        @keyframes ca-dash { to { stroke-dashoffset: -14; } }
        @media (prefers-reduced-motion: reduce) { .ca-flow { animation: none; } }
      `}</style>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" style={{display: 'block', width: '100%', height: 'auto'}}
        aria-label="A laptop connected by ssh to a GPU instance with four GPUs; the FEAX container is pulled into the instance from the ghcr.io registry.">
        <g fill="none" strokeLinecap="round" strokeLinejoin="round">
          {/* links first, under the objects */}
          <path className="ca-flow" d={seg(sshA, sshB)} stroke="#ff7a1a" strokeWidth={1.3} strokeDasharray="2 5" />
          <path className="ca-flow" d={seg(pullA, pullB)} stroke="#ff7a1a" strokeWidth={1.3} strokeDasharray="2 5" />

          {/* laptop */}
          <path d={lb.fill} fill="var(--ca-bg)" stroke="none" />
          <path d={keys} stroke="currentColor" strokeOpacity={0.3} strokeWidth={0.8} />
          <path d={pad} stroke="currentColor" strokeOpacity={0.3} strokeWidth={0.8} />
          <path d={lb.outline} stroke="currentColor" strokeOpacity={0.75} strokeWidth={1} />
          <path d={poly(screen)} fill="var(--ca-bg)" stroke="none" />
          <path d={poly(inner)} stroke="currentColor" strokeOpacity={0.3} strokeWidth={0.8} />
          <Fringe d={poly(screen)} />

          {/* server, then the container behind the boards, then the boards */}
          <path d={srv.fill} fill="var(--ca-bg)" stroke="none" />
          <path d={vents} stroke="currentColor" strokeOpacity={0.25} strokeWidth={0.8} />
          <Fringe d={srv.outline} />
          <path d={ctr.fill} fill="var(--ca-bg)" stroke="none" />
          <path d={ribs} stroke="currentColor" strokeOpacity={0.22} strokeWidth={0.7} />
          <Fringe d={ctr.outline} />
          {boards.map((b, k) => (
            <g key={k}>
              <path d={b.fill} fill="var(--ca-bg)" stroke="none" />
              <path d={b.outline} stroke="currentColor" strokeOpacity={0.65} strokeWidth={0.9} />
            </g>
          ))}
          <path d={dies} stroke="currentColor" strokeOpacity={0.4} strokeWidth={0.8} />

          {/* registry */}
          {slabs.map((s, i) => (
            <g key={i}>
              <path d={s.fill} fill="var(--ca-bg)" stroke="none" />
              <path d={s.outline} stroke="currentColor" strokeOpacity={0.6} strokeWidth={0.9} />
            </g>
          ))}
        </g>

        <g fill="currentColor" fillOpacity={0.72} fontFamily="var(--ifm-font-family-monospace)" fontSize={13} letterSpacing="0.06em">
          <text x={L(0, 0)[0]} y={bottom(lb) + GAP} textAnchor="middle">your laptop</text>
          <text x={G(0, 0)[0]} y={bottom(srv) + GAP} textAnchor="middle">GPU instance · 4 × H100</text>
          <text x={R(0, 0)[0]} y={bottom(slabs[0]) + GAP} textAnchor="middle">ghcr.io</text>
          <text x={sshM[0] - 14} y={sshM[1] - 14} textAnchor="middle">ssh</text>
          <text x={pullM[0] - 8} y={pullM[1] - 22} textAnchor="middle">docker pull</text>
          <text x={ctr.t[1][0] + 12} y={ctr.t[1][1] + 6}>feax:cuda13</text>
        </g>
      </svg>
    </div>
  );
}
