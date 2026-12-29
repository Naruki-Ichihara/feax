import type {ReactNode} from 'react';
import {useThemeZone} from '../scrollTheme';
import {useEffect, useRef} from 'react';
import Link from '@docusaurus/Link';
import CodeBlock from '@theme/CodeBlock';
import BrowserOnly from '@docusaurus/BrowserOnly';
import GLBoundary from '../GLSafe';
import useBaseUrl from '@docusaurus/useBaseUrl';
import bench from '@site/static/data/bench.json';
import Warp from './Warp';
import {LogChart, fmtN, fmtT, gpuName, shown} from './chart';
import type {Line, Num, Tone} from './chart';
import styles from './styles.module.css';

/**
 * The landing page's benchmark highlights: speed (feax's solves and gradients on one GPU,
 * timed by Mosaic), scale (cuDSS on one and several GPUs) and design (the largest topology
 * run). The tiles state what FEAX reaches; the other codes of the Mosaic run appear in the
 * charts for context, without ratios to any one of them. Every number comes
 * from static/data/bench.json, written by docs/tools/mosaic_bench_data.py; nothing is typed
 * in here. The full results live on the benchmarks page.
 */


type Solver = {name: string; feax: boolean; method: string; solve: Num[]; grad: Num[]};
type MgSeries = {gpus: number; factorize: Num[]; failed: number[]};
type Bench = {
  feax_version: string | null;
  timestamp: string | null;
  hardware: {gpu: string};
  sizes: {nx: number; dofs: number}[];
  solvers: Solver[];
  headline: {value: string; label: string; note: string}[];
  mg: Record<string, {sizes: number[]; series: MgSeries[]}> | null;
  topopt: {
    grid: number[]; voxels: number; part_cells: number | null; band_cells: number;
    s_per_iteration: number; hardware: string;
  } | null;
};

const B = bench as unknown as Bench;

/** Chart height on the landing page (the benchmarks page uses its own). */
const CHART_H = 430;

// ---- tiles -------------------------------------------------------------------------------

function Tiles({items}: {items: {value: string; label: ReactNode; note?: ReactNode}[]}) {
  return (
    <div className={styles.tiles}>
      {items.map((t, i) => (
        <div key={i} className={styles.tile}>
          <div className={styles.tileValue}>{t.value}</div>
          <div className={styles.tileLabel}>{t.label}</div>
          {t.note && <div className={styles.tileNote}>{t.note}</div>}
        </div>
      ))}
    </div>
  );
}

// ---- the three blocks ----------------------------------------------------------------------

/** FEAX as one line: the fastest of its solvers at each size, the solver named in the tooltip. */
function feaxBest(key: 'solve' | 'grad'): Line {
  const fx = B.solvers.filter(s => s.feax);
  const values: Num[] = [];
  const detail: (string | null)[] = [];
  B.sizes.forEach((_, i) => {
    let best: Solver | null = null;
    for (const s of fx) {
      const v = s[key][i];
      if (v != null && (best == null || v < (best[key][i] as number))) best = s;
    }
    values.push(best ? best[key][i] : null);
    detail.push(best ? best.method : null);
  });
  return {key: 'feax', label: 'FEAX', tone: 'accent', values, detail};
}

/** The other codes in grey for context, then FEAX: its exact direct solve and the fastest of
 *  its solvers at each size. */
function speedLines(key: 'solve' | 'grad'): Line[] {
  const others = B.solvers.filter(s => !s.feax).map(s => (
    {key: s.name, label: s.name, tone: 'context' as Tone, values: s[key], detail: s[key].map(() => s.method)}
  ));
  const direct = B.solvers.find(s => s.name === 'feax');
  const lines: Line[] = [...others];
  if (direct) {
    lines.push({key: 'direct', label: 'FEAX, exact', tone: 'accent2', values: direct[key],
                detail: direct[key].map(() => direct.method)});
  }
  lines.push({...feaxBest(key), label: 'FEAX, fastest'});
  return lines;
}

function Speed() {
  const x = B.sizes.map(s => s.dofs);
  return (
    <div className={styles.block} data-reveal>
      <div className={styles.headRow}>
        <h3 className={styles.blockHead}>Speed</h3>
        <Link className={styles.learn} to="/benchmarks">Learn more about the benchmarks →</Link>
      </div>
      <p className={styles.lead}>
        Linear elasticity solves and their gradients on one {gpuName(B.hardware.gpu)}, from 135 to{' '}
        {fmtN(B.sizes[B.sizes.length - 1].dofs)} unknowns, timed by{' '}
        <a href="https://github.com/pasteurlabs/mosaic">Mosaic</a>, an open benchmark for
        differentiable physics solvers.
      </p>
      <Tiles items={B.headline.map(h => ({value: h.value, label: h.label, note: shown(h.note)}))} />
      <div className={styles.charts}>
        <LogChart title="Forward solve" sub="Linear elasticity, cantilever plate, HEX8; fastest: the quickest FEAX solver at each size; exact: sparse direct, cuDSS"
                  x={x} lines={speedLines('solve')} xTitle="unknowns" height={CHART_H} yTitle="time per solve" />
        <LogChart title="Gradient" sub="Compliance with respect to the density, by the adjoint"
                  x={x} lines={speedLines('grad')} xTitle="unknowns" height={CHART_H} yTitle="time per gradient" />
      </div>
    </div>
  );
}

function mgChart(key: 'elasticity' | 'laplace', gpu: string) {
  const p = B.mg?.[key];
  if (!p) return null;
  const most = Math.max(...p.series.map(s => s.gpus));
  const tone = (g: number): Tone => (g === most ? 'accent' : g === most - 1 ? 'accent2' : 'context');
  const lines: Line[] = [...p.series].sort((a, b) => a.gpus - b.gpus).map(s => ({
    key: `g${s.gpus}`, label: `${s.gpus} GPU${s.gpus > 1 ? 's' : ''}`, tone: tone(s.gpus), values: s.factorize,
  }));
  // each size where some device counts first ran out of memory, and which counts
  const firsts = new Map<number, number[]>();
  for (const s of p.series) {
    if (!s.failed.length) continue;
    const f = Math.min(...s.failed);
    firsts.set(f, [...(firsts.get(f) ?? []), s.gpus]);
  }
  const limit = [...firsts.entries()].sort((a, b) => a[0] - b[0]).map(([x, g]) => ({
    x, label: `${g.sort().join(', ')} GPU${g.length > 1 || g[0] > 1 ? 's' : ''}: out of memory`,
  }));
  const what = key === 'elasticity' ? 'Linear elasticity' : 'Poisson';
  return (
    <LogChart key={key} title={`${what}, cuDSS on several GPUs`}
              sub={`${gpu} 80 GB each; refactorization with the analysis reused`}
              x={p.sizes} lines={lines} limit={limit} xTitle="unknowns" height={CHART_H} yTitle="time per factorization" />
  );
}

function Scale() {
  if (!B.mg) return null;
  const gpu = gpuName(B.hardware.gpu);
  // the largest size each problem reached, with the fewest GPUs that reached it
  const reach = (p: {sizes: number[]; series: MgSeries[]}) => {
    let i = p.sizes.length - 1;
    while (i > 0 && p.series.every(s => s.factorize[i] == null)) i--;
    const ok = p.series.filter(s => s.factorize[i] != null).sort((a, b) => a.gpus - b.gpus);
    return ok.length ? {n: p.sizes[i], gpus: ok[0].gpus, t: ok[0].factorize[i] as number,
                        failed: p.series.filter(s => s.failed.includes(p.sizes[i])).map(s => s.gpus)} : null;
  };
  // the largest size one GPU factorized
  const single = (p: {sizes: number[]; series: MgSeries[]}) => {
    const s1 = p.series.find(s => s.gpus === 1);
    if (!s1) return null;
    let i = p.sizes.length - 1;
    while (i >= 0 && s1.factorize[i] == null) i--;
    return i >= 0 ? {n: p.sizes[i], t: s1.factorize[i] as number} : null;
  };
  const tiles = (['elasticity', 'laplace'] as const).flatMap(k => {
    const p = B.mg?.[k];
    if (!p) return [];
    const what = k === 'elasticity' ? 'elasticity' : 'Poisson';
    const out: {value: string; label: string; note?: string}[] = [];
    const one = single(p);
    if (one) out.push({value: fmtN(one.n), label: `unknowns, ${what}, factorized in ${fmtT(one.t)} on one ${gpu}`});
    const r = reach(p);
    if (r && r.gpus > 1) {
      const fail = r.failed.length
        ? `${r.failed.join(' and ')} GPU${r.failed.length > 1 || r.failed[0] > 1 ? 's' : ''}: out of memory` : undefined;
      out.push({value: fmtN(r.n), label: `unknowns, ${what}, factorized in ${fmtT(r.t)} on ${r.gpus} ${gpu}s`, note: fail});
    }
    return out;
  });
  return (
    <div className={styles.block} data-reveal>
      <div className={styles.headRow}>
        <h3 className={styles.blockHead}>Exact, at scale.</h3>
        <Link className={styles.learn} to="/examples/multi_gpu_direct">Learn more →</Link>
      </div>
      <p className={styles.lead}>
        One sparse direct solve by cuDSS, exact to round-off, split across the GPUs of a machine
        and past the memory of one.
      </p>
      <Tiles items={tiles} />
      <div className={styles.charts}>
        {mgChart('elasticity', gpu)}
        {mgChart('laplace', gpu)}
      </div>
    </div>
  );
}

function Design() {
  const t = B.topopt;
  const model = useBaseUrl('/models/ge_bracket.pts');
  const surface = useBaseUrl('/models/ge_bracket.glb');
  if (!t) return null;
  return (
    <div className={`${styles.block} ${styles.blockCenter}`} data-reveal>
      <div className={styles.learnRow}>
        <Link className={styles.learn} to="/examples/gigavoxel_topology_optimization">Learn more →</Link>
      </div>
      <h3 className={`${styles.ultra} ${styles.giga}`}>Giga-voxel morphogenesis,<br /><em>on one machine.</em></h3>
      <div className={styles.designGrid}>
      <figure className={styles.model}>
        <BrowserOnly fallback={<div className={styles.modelStage} />}>
          {() => {
            const BracketViewer = require('./BracketViewer').default;
            return (
              <GLBoundary still="/img/stills/bracket.webp" blend="lighten" className={styles.modelStage}
                alt="The topology-optimized GE jet engine bracket">
                <BracketViewer src={model} meshSrc={surface} className={styles.modelStage} />
              </GLBoundary>
            );
          }}
        </BrowserOnly>
        <figcaption className={styles.modelCaption}>
          The GE jet engine bracket (GrabCAD, 2013) in Ti-6Al-4V, bolt seats clamped and 9,500 lb
          on the pin bores at 42° from vertical, optimized for minimum compliance with 10% of the
          part&rsquo;s volume on {fmtN(t.voxels)} voxels of 0.12 mm ({t.grid.join(' × ')}), reached
          coarse to fine from 1.92 mm. Each design iteration solves only a narrow band
          of {fmtN(t.band_cells)} cells around the material, of the {fmtN(t.part_cells)} in the
          part, by matrix-free multigrid CG on {t.hardware}, and updates the densities by
          optimality criteria with a density filter. Shown after 6 iterations on the finest grid, its compliance
          within 0.05% of the last. One point per 4 × 4 × 4 voxels with density
          above 0.15, colored and sized by it; Mesh shows the 0.5 density surface. Drag to turn; Ctrl/&#8984; + scroll, a pinch or
          the buttons zoom.
        </figcaption>
      </figure>
      <Tiles items={[
        {value: fmtN(t.voxels), label: 'voxels in the design grid', note: t.grid.join(' × ')},
        {value: fmtT(t.s_per_iteration), label: 'per design iteration', note: t.hardware},
        {value: fmtN(t.band_cells), label: 'cells solved each iteration',
         note: t.part_cells ? `a narrow band of the ${fmtN(t.part_cells)} cells in the part` : undefined},
      ]} />
      </div>
    </div>
  );
}

const COUPLE = `from tesseract_core import Tesseract

fluid = Tesseract.from_url("http://localhost:8711")  # XLB
solid = Tesseract.from_url("http://localhost:8712")  # FEAX

# 1. the flow: force on every flap voxel
flow = fluid.apply({"steps": 12000})  # 160 x 64 x 64 lattice

# 2. lattice units -> newtons, voxel for voxel
F = flow["force"] * rho * dx**4 / dt**2

# 3. the structure
inputs = {"voxels": flow["flap_voxels"], "voxel_size": dx,
          "youngs_modulus": E, "force": F}
res = solid.apply(inputs)

# 4. the adjoint, back through the Tesseract
g = solid.vector_jacobian_product(
    inputs, ["youngs_modulus"], ["compliance"],
    {"compliance": 1.0})
dC_dE = g["youngs_modulus"]`;

function Coupling() {
  const src = useBaseUrl('/data/flap.bin.gz');
  return (
    <div className={styles.block} data-reveal>
      <div className={styles.learnRow}>
        <Link className={styles.learn} to="/examples/fluid_structure_coupling">Learn more →</Link>
      </div>
      <h3 className={`${styles.ultra} ${styles.giga} ${styles.left}`}>Combination,<br /><em>through Tesseract.</em></h3>
      <div className={styles.flowGrid}>
        <BrowserOnly fallback={<div className={styles.flowStage} />}>
          {() => {
            const FlapFlow = require('./FlapFlow').default;
            return (
              <GLBoundary still="/img/stills/flap.webp" blend="lighten" className={styles.flowStage}
                alt="Streamlines of channel flow past an elastic flap, and the flap's deflection">
                <FlapFlow src={src} className={styles.flowStage} mag={20} />
              </GLBoundary>
            );
          }}
        </BrowserOnly>
        <div className={styles.flowCode}>
          <CodeBlock language="python" title="Couple">{COUPLE}</CodeBlock>
        </div>
      </div>
      <p className={`${styles.modelCaption} ${styles.flowCaption}`}>
        A 3D channel, 160 &times; 64 &times; 64 lattice cells of 1 mm (655,360 nodes, Re 38), with
        a soft flap (E = 1 MPa) of 3,072 voxels standing on its floor. XLB runs the D3Q19 lattice
        Boltzmann flow to a steady state and averages the
        momentum exchange on every flap voxel; FEAX takes those forces as body loads on the
        voxels&rsquo; HEX8 elements, clamped at the floor, and returns the displacement and the
        compliance gradient by its adjoint. Each code is its own Tesseract, served over HTTP and
        called from one script. One-way: the flow does not see the bend. Streamlines of the
        time-averaged velocity, colored by speed, with pulses running at the flow&rsquo;s pace; the flap is colored by |u| and its displacement
        magnified 20&times; (dashed: undeformed). The dots are the lattice nodes on the mid-plane. Drag to turn it.
      </p>
    </div>
  );
}

function Nonlinearity() {
  const base = useBaseUrl('/data/kink');
  const ref = useThemeZone<HTMLDivElement>('bright');
  return (
    <div ref={ref} className={`${styles.block} ${styles.nonlinear}`} data-reveal>
      <div className={styles.learnRow}>
        <Link className={styles.learn} to="/examples/kink_band">Learn more →</Link>
      </div>
      <h3 className={`${styles.ultra} ${styles.giga} ${styles.left}`}>Nonlinear,<br /><em>no matter how far.</em></h3>
      <BrowserOnly fallback={<div className={styles.kinkGrid}><div /><div className={styles.kinkStage} /></div>}>
        {() => {
          const KinkVolume = require('./KinkVolume').default;
          return (
            <GLBoundary still="/img/stills/kink.webp" blend="darken" className={styles.kinkStill}
              alt="A kink band forming in a carbon/epoxy cell compressed along its fibers">
              <KinkVolume base={base} className={styles.kinkGrid} stageClassName={styles.kinkStage} warp={3} />
            </GLBoundary>
          );
        }}
      </BrowserOnly>
      <p className={styles.modelCaption}>
        A unidirectional carbon/epoxy cell, 24 fibers in 1.59M TET4 elements with periodic
        sides, compressed along its fibers at finite strain. The resin is J2 deformation theory on its
        Ramberg&ndash;Osgood shear law and the fibers&rsquo; traced misalignment is the only
        imperfection. Arc-length continuation follows the load over its peak and through the
        snap-back, where the resin&rsquo;s shear localizes into a kink band, and on for 31 steps as
        the band widens at a nearly steady stress. Color: the resin&rsquo;s equivalent shear strain
        on the jet scale, fibers left clear (grey in the cross-section); displacements magnified 3&times;. Drag to turn it.
      </p>
    </div>
  );
}

export default function BenchHighlights(): ReactNode {
  const ref = useThemeZone<HTMLElement>('bench');
  const date = B.timestamp ? B.timestamp.slice(0, 10) : null;
  return (
    <section ref={ref} className={styles.root}>
      <div className="container">
        <div className={styles.ultraHero}>
          <Warp className={styles.warp} />
          <h2 className={styles.ultra} data-reveal>Ultra <em>speed</em>,<br />ultra <em>scale</em>.</h2>
        </div>
        <Speed />
        <Scale />
        <Design />
        <Coupling />
        <Nonlinearity />
        <div className={styles.foot}>
          <span>
            Speed: measured with <a href="https://github.com/pasteurlabs/mosaic">Mosaic</a> (Pasteur
            Labs), structural-mesh problem, on {B.hardware.gpu.replace(/^NVIDIA\s+/, '')}
            {B.feax_version ? `, FEAX ${B.feax_version}` : ''}{date ? `, ${date}` : ''}. Scale and
            design: FEAX&rsquo;s own runs.
          </span>
        </div>
      </div>
    </section>
  );
}
