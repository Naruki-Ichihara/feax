import type {ReactNode} from 'react';
import bench from '@site/static/data/bench.json';
import {LogChart, fmtN, tickN, shown} from './chart';
import type {Line, Num, Tone} from './chart';
import styles from './styles.module.css';

/**
 * The charts of the benchmarks page: every solver of the Mosaic structural-mesh cost suite,
 * one chart per measure, from static/data/bench.json (docs/tools/mosaic_bench_data.py).
 *
 * The four feax solvers are orange, the other codes grey. Within a color the dash tells
 * the solvers apart, and it follows the pairing of the comparison: feax Jacobi-CG and
 * torch-fem are both solid, feax Jacobi-BiCGSTAB and JAX-FEM both dashed. The colors
 * follow the docs theme (light or dark): see .doc in styles.module.css.
 */

type Key = 'solve' | 'grad' | 'vram' | 'grad_vram' | 'solve_first' | 'grad_first';
type Solver = {name: string; feax: boolean; method: string} & Record<Key, Num[]>;
const B = bench as unknown as {sizes: {nx: number; dofs: number}[]; solvers: Solver[]};
const X = B.sizes.map(s => s.dofs);

const DASH = '7 4';
const STYLE: Record<string, {tone: Tone; dash?: string}> = {
  feax: {tone: 'accent2'},
  'feax (AMG-CG)': {tone: 'accent2', dash: '2 4'},
  'feax (Jacobi-CG)': {tone: 'accent'},
  'feax (Jacobi-BiCGSTAB)': {tone: 'accent', dash: DASH},
  'torch-fem': {tone: 'context'},
  'JAX-FEM': {tone: 'context', dash: DASH},
};
const label = (s: Solver) => (s.name === 'feax' ? 'FEAX (direct)' : shown(s.name));

function lines(values: (s: Solver) => Num[]): Line[] {
  return B.solvers.map(s => ({
    key: s.name, label: label(s), ...(STYLE[s.name] ?? {tone: s.feax ? 'accent' : 'context'}),
    values: values(s), detail: values(s).map(() => s.method),
  }));
}

const solver = (name: string) => B.solvers.find(s => s.name === name);
const ratio = (a: Num[], b: Num[]): Num[] =>
  a.map((v, i) => (v != null && b[i] != null && v > 0 ? (b[i] as number) / v : null));

// memory in GiB (Mosaic records MiB)
const gb = (mib: number) => mib / 1024;
const fmtGB = (v: number) => `${v.toFixed(2)} GiB`;
const tickGB = (v: number) => `${+v.toPrecision(2)} GiB`;
const fmtX = (v: number) => `${v.toFixed(2)}×`;
const tickX = (v: number) => `${+v.toPrecision(3)}×`;
const fmtRate = (v: number) => `${fmtN(v)}/s`;

function Doc({children}: {children: ReactNode}) {
  return <div className={styles.doc}>{children}</div>;
}

const common = {x: X, xTitle: 'unknowns', legend: true, endLabels: false, height: 340};

export function ForwardTime() {
  return (
    <Doc>
      <LogChart {...common} title="Forward solve" sub="Wall-clock time of one call, mean over the trials"
                yTitle="time per solve" lines={lines(s => s.solve)} />
    </Doc>
  );
}

export function GradientTime() {
  return (
    <Doc>
      <LogChart {...common} title="Gradient (VJP)"
                sub="Compliance with respect to the element densities: forward solve and adjoint solve"
                yTitle="time per gradient" lines={lines(s => s.grad)} />
    </Doc>
  );
}

export function Throughput() {
  return (
    <Doc>
      <LogChart {...common} title="Forward throughput" sub="Unknowns solved per second of wall-clock time"
                yTitle="unknowns per second" fmtY={fmtRate} tickY={v => `${tickN(v)}/s`}
                lines={lines(s => s.solve.map((t, i) => (t != null && t > 0 ? X[i] / t : null)))} />
    </Doc>
  );
}

export function GradientOverhead() {
  const ls = lines(s => ratio(s.solve, s.grad));
  const top = Math.max(...ls.flatMap(l => l.values).filter((v): v is number => v != null));
  return (
    <Doc>
      <LogChart {...common} title="Cost of the gradient"
                sub="Time of one gradient over time of one forward solve; 2× is one extra solve"
                yTitle="gradient / forward" fmtY={fmtX} tickY={tickX}
                linY={[0, Math.max(3, Math.ceil(top))]} refY={{y: 2, label: '2×'}} lines={ls} />
    </Doc>
  );
}

export function Speedup() {
  const pairs = [
    {a: 'feax (Jacobi-CG)', b: 'torch-fem', tone: 'accent' as Tone},
    {a: 'feax (Jacobi-BiCGSTAB)', b: 'JAX-FEM', tone: 'accent2' as Tone},
  ];
  const ls: Line[] = pairs.flatMap(({a, b, tone}) => {
    const sa = solver(a), sb = solver(b);
    if (!sa || !sb) return [];
    return [
      {key: `${a}-f`, label: `${shown(a)} vs ${b}, forward`, tone, values: ratio(sa.solve, sb.solve)},
      {key: `${a}-g`, label: `${shown(a)} vs ${b}, gradient`, tone, dash: DASH, values: ratio(sa.grad, sb.grad)},
    ];
  });
  return (
    <Doc>
      <LogChart {...common} title="Speed-up over the matching code"
                sub="Same Krylov method and tolerance; above 1× FEAX is faster"
                yTitle="speed-up" fmtY={fmtX} tickY={tickX} refY={{y: 1, label: '1×, same speed'}} lines={ls} />
    </Doc>
  );
}

export function GpuMemory({gradient = false}: {gradient?: boolean}) {
  return (
    <Doc>
      <LogChart {...common} title={gradient ? 'GPU memory, gradient' : 'GPU memory, forward solve'}
                sub="Peak device memory of the call, as Mosaic records it"
                yTitle="peak GPU memory" fmtY={fmtGB} tickY={tickGB}
                lines={lines(s => (gradient ? s.grad_vram : s.vram).map(v => (v == null ? null : gb(v))))} />
    </Doc>
  );
}

export function FirstCall() {
  return (
    <Doc>
      <LogChart {...common} title="First call"
                sub="Time of the first forward call, which includes start-up and JIT compilation"
                yTitle="first call" lines={lines(s => s.solve_first)} />
    </Doc>
  );
}
