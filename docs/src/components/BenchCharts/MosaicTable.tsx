import bench from '@site/static/data/bench.json';
import {shown} from './chart';

/**
 * The Mosaic cost results as a plain table for the benchmarks page: forward and gradient
 * (VJP) wall-clock time in seconds of every solver at the largest mesh sizes, from
 * static/data/bench.json (docs/tools/mosaic_bench_data.py). The fastest time in each column
 * is bold; the linear solver of each row is in the solvers table above it. A plain <table>
 * so it takes the docs theme in light and dark mode.
 */

type Num = number | null;
type Solver = {name: string; feax: boolean; method: string; solve: Num[]; grad: Num[]};
const B = bench as unknown as {sizes: {nx: number; dofs: number}[]; solvers: Solver[]};

function fmt(t: Num) {
  if (t == null) return '—';
  return t < 10 ? t.toFixed(3) : t.toPrecision(3);   // seconds
}

function fmtDofs(n: number) {
  return n >= 1e6 ? `${(n / 1e6).toPrecision(3)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : `${n}`;
}

export default function MosaicTable({last = 3}: {last?: number}) {
  const idx = B.sizes.map((_, i) => i).slice(-last);
  const cols = [
    ...idx.map(i => ({key: 'solve' as const, i})),
    ...idx.map(i => ({key: 'grad' as const, i})),
  ];
  const best = cols.map(({key, i}) => {
    const v = B.solvers.map(s => s[key][i]).filter((x): x is number => x != null);
    return v.length ? Math.min(...v) : null;
  });
  return (
    <table>
      <thead>
        <tr>
          <th rowSpan={2}>Solver</th>
          <th colSpan={idx.length}>Forward solve (s), by DOF</th>
          <th colSpan={idx.length}>Gradient, VJP (s), by DOF</th>
        </tr>
        <tr>
          {cols.map(({key, i}) => (
            <th key={`${key}${i}`} style={{whiteSpace: 'nowrap'}}>{fmtDofs(B.sizes[i].dofs)}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {B.solvers.map(s => (
          <tr key={s.name}>
            <td style={{whiteSpace: 'nowrap'}}>{s.name === 'feax' ? 'FEAX (direct)' : shown(s.name)}</td>
            {cols.map(({key, i}, c) => {
              const v = s[key][i];
              return <td key={`${key}${i}`} style={{textAlign: 'right', fontVariantNumeric: 'tabular-nums'}}>{v != null && v === best[c] ? <strong>{fmt(v)}</strong> : fmt(v)}</td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
