import type {KeyboardEvent, PointerEvent} from 'react';
import {useEffect, useRef, useState} from 'react';
import styles from './styles.module.css';

/**
 * The log-log line chart shared by the landing page's benchmark highlights (index.tsx) and
 * the benchmarks page (BenchPage.tsx), with its formatting helpers. Colors come from the
 * --bc-* custom properties of the surrounding section; a line's tone picks one of them and
 * its dash tells lines of the same tone apart.
 */

export type Num = number | null;
export type Tone = 'accent' | 'accent2' | 'context';
export type Line = {key: string; label: string; tone: Tone; dash?: string; values: Num[]; detail?: (string | null)[]};

// ---- formatting ---------------------------------------------------------------------------

export const fmtT = (s: number) =>
  s < 0.01 ? `${(s * 1e3).toFixed(1)} ms` : s < 1 ? `${Math.round(s * 1e3)} ms`
    : s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(1)} s`;

export const fmtN = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(2)}G` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M`
    : n >= 1e3 ? `${Math.round(n / 1e3)}k` : `${Math.round(n)}`;

export const tickT = (s: number) =>
  s >= 1 ? `${+s.toPrecision(3)} s` : `${+(s * 1e3).toPrecision(3)} ms`;

export const tickN = (n: number) =>
  n >= 1e6 ? `${+(n / 1e6).toPrecision(3)}M` : n >= 1e3 ? `${+(n / 1e3).toPrecision(3)}k` : `${n}`;

/** A solver as the page names it: the project is FEAX; `feax` is its package name. */
export const shown = (name: string) => name.replace(/\bfeax\b/g, 'FEAX');

export const gpuName = (s: string) => s.replace(/^NVIDIA\s+/, '').split(/\s+/)[0];

/** Round linear ticks from lo to hi, about n of them. */
function linTicks(lo: number, hi: number, n = 5): number[] {
  const raw = (hi - lo) / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(k => k * p).find(s => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toPrecision(12));
  return out;
}

/** Log ticks between lo and hi (log10): decades, or 1-2-5 steps when there are few decades. */
function logTicks(lo: number, hi: number): number[] {
  const out: number[] = [];
  const mult = Math.floor(hi) - Math.ceil(lo) >= 2 ? [1] : [1, 2, 5];
  for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) {
    for (const m of mult) {
      const v = m * 10 ** d;
      const l = Math.log10(v);
      if (l >= lo - 1e-9 && l <= hi + 1e-9) out.push(v);
    }
  }
  return out;
}

function useWidth(initial: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(initial);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(es => {
      const cw = es[0].contentRect.width;
      if (cw > 0) setW(Math.round(cw));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

export const toneVar: Record<Tone, string> = {
  accent: 'var(--bc-accent)', accent2: 'var(--bc-accent2)', context: 'var(--bc-context)',
};

/** The key of a line in legends and tooltips: a short stroke in its color and dash. */
function Swatch({line}: {line: Line}) {
  return (
    <svg className={styles.swatch} width={22} height={10} aria-hidden="true">
      <line x1={1} x2={21} y1={5} y2={5} stroke={toneVar[line.tone]} strokeWidth={2.5}
            strokeDasharray={line.dash ? line.dash.split(' ').map(v => +v * 0.6).join(' ') : undefined} />
    </svg>
  );
}

// ---- the chart ----------------------------------------------------------------------------

type ChartProps = {
  title: string;
  sub: string;
  x: number[];
  lines: Line[];
  xTitle: string;
  yTitle: string;
  /** Sizes past a limit (out of memory): a dashed line each, labelled at its foot. */
  limit?: {x: number; label: string} | {x: number; label: string}[];
  /** a dashed horizontal reference, e.g. 1x on a ratio chart */
  refY?: {y: number; label: string};
  height?: number;
  /** values in tooltips and the table (default: time) */
  fmtY?: (v: number) => string;
  /** tick labels on the y axis (default: time) */
  tickY?: (v: number) => string;
  /** a linear y axis over [lo, hi] instead of the log axis fitted to the data */
  linY?: [number, number];
  /** always show the legend (with many lines, or lines told apart by dash) */
  legend?: boolean;
  /** names at the right ends of the lines (default true) */
  endLabels?: boolean;
};

/** Log-log line chart: 2px lines, end dots with a surface ring, names at the line ends, a
 *  crosshair that snaps to the nearest size with every series in one tooltip, arrow keys
 *  for the same, and a table view. */
export function LogChart({title, sub, x, lines, xTitle, yTitle, limit, refY, height = 300, fmtY = fmtT,
                          tickY = tickT, linY, legend: legendOn = false, endLabels = true}: ChartProps) {
  const [box, width] = useWidth(520);
  const [idx, setIdx] = useState<number | null>(null);
  const m = endLabels ? {l: 58, r: 112, t: 30, b: 46} : {l: 58, r: 18, t: 30, b: 46};
  const pw = Math.max(120, width - m.l - m.r);
  const ph = height - m.t - m.b;

  const ys = lines.flatMap(l => l.values).filter((v): v is number => v != null && v > 0);
  let y0 = Math.floor(Math.log10(Math.min(...ys, refY?.y ?? Infinity)));
  let y1 = Math.ceil(Math.log10(Math.max(...ys, refY?.y ?? 0)));
  if (y1 === y0) y1 = y0 + 1;
  if (linY) [y0, y1] = linY;
  const xl0 = Math.log10(x[0]);
  const limits = limit == null ? [] : Array.isArray(limit) ? limit : [limit];
  const xl1 = Math.log10(Math.max(x[x.length - 1], ...limits.map(l => l.x)));
  const X = (v: number) => m.l + ((Math.log10(v) - xl0) / (xl1 - xl0)) * pw;
  const Y = (v: number) => m.t + ((y1 - (linY ? v : Math.log10(v))) / (y1 - y0)) * ph;
  const yTicks = linY ? linTicks(y0, y1) : logTicks(y0, y1);

  const path = (vals: Num[]) => {
    let d = '';
    let pen = false;
    vals.forEach((v, i) => {
      if (v == null || (!linY && v <= 0)) { pen = false; return; }
      d += `${pen ? 'L' : 'M'}${X(x[i]).toFixed(1)},${Y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };

  // names at the line ends; the ones that reach the right edge share a column, pushed apart
  const ends = lines.map(l => {
    let i = l.values.length - 1;
    while (i >= 0 && (l.values[i] == null || (!linY && (l.values[i] as number) <= 0))) i--;
    return i < 0 ? null : {line: l, i, cx: X(x[i]), cy: Y(l.values[i] as number), ly: Y(l.values[i] as number)};
  }).filter(Boolean) as {line: Line; i: number; cx: number; cy: number; ly: number}[];
  // a line that stops early (out of memory) gets no end name, which would sit on the others: a legend instead
  const legend = legendOn || !endLabels || ends.some(e => e.i !== x.length - 1);
  const edge = ends.filter(e => e.i === x.length - 1).sort((a, b) => a.ly - b.ly);
  for (let k = 1; k < edge.length; k++) edge[k].ly = Math.max(edge[k].ly, edge[k - 1].ly + 16);
  const over = edge.length ? edge[edge.length - 1].ly - (m.t + ph) : 0;
  if (over > 0) edge.forEach(e => { e.ly -= over; });

  const nearest = (px: number) => {
    let best = 0;
    x.forEach((v, i) => { if (Math.abs(X(v) - px) < Math.abs(X(x[best]) - px)) best = i; });
    return best;
  };
  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    setIdx(nearest(e.clientX - r.left));
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (e.key === 'ArrowRight') { setIdx(i => (i == null ? 0 : Math.min(x.length - 1, i + 1))); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { setIdx(i => (i == null ? x.length - 1 : Math.max(0, i - 1))); e.preventDefault(); }
    if (e.key === 'Escape') setIdx(null);
  };

  const tipLeft = idx == null ? 0 : X(x[idx]) + 14 + 190 > width ? X(x[idx]) - 14 - 190 : X(x[idx]) + 14;
  const order: Tone[] = ['context', 'accent2', 'accent'];        // the emphasized line on top
  const drawn = order.flatMap(t => lines.filter(l => l.tone === t));

  return (
    <div className={styles.card}>
      <p className={styles.chartTitle}>{title}</p>
      <p className={styles.chartSub}>{sub}</p>
      {legend && (
        <div className={styles.legend}>
          {lines.map(l => (
            <span key={l.key} className={styles.legendItem}>
              <Swatch line={l} />{l.label}
            </span>
          ))}
        </div>
      )}
      <div ref={box} style={{position: 'relative'}}>
        <svg className={styles.svg} width={width} height={height} viewBox={`0 0 ${width} ${height}`}
             role="img" aria-label={`${title}. ${sub}. Arrow keys step through the sizes.`}
             tabIndex={0} onKeyDown={onKey} onBlur={() => setIdx(null)}>
          {yTicks.map(v => (
            <g key={`y${v}`}>
              <line x1={m.l} x2={m.l + pw} y1={Y(v)} y2={Y(v)} stroke="var(--bc-grid)" strokeWidth={1} />
              <line x1={m.l - 5} x2={m.l} y1={Y(v)} y2={Y(v)} stroke="var(--bc-axis)" strokeWidth={1} />
              <text className={styles.tick} x={m.l - 9} y={Y(v)} dy="0.32em" textAnchor="end">{tickY(v)}</text>
            </g>
          ))}
          {logTicks(xl0, xl1).map(v => (
            <g key={`x${v}`}>
              <line x1={X(v)} x2={X(v)} y1={m.t + ph} y2={m.t + ph + 5} stroke="var(--bc-axis)" strokeWidth={1} />
              <text className={styles.tick} x={X(v)} y={m.t + ph + 18} textAnchor="middle">{tickN(v)}</text>
            </g>
          ))}
          <line x1={m.l} x2={m.l + pw} y1={m.t + ph} y2={m.t + ph} stroke="var(--bc-axis)" strokeWidth={1} />
          <line x1={m.l} x2={m.l} y1={m.t} y2={m.t + ph} stroke="var(--bc-axis)" strokeWidth={1} />
          <text className={styles.axisTitle} x={m.l + pw / 2} y={height - 6} textAnchor="middle">{xTitle}</text>
          <text className={styles.axisTitle} x={0} y={m.t - 16} textAnchor="start">{yTitle}</text>

          {limits.map(l => (
            <g key={l.x}>
              <line x1={X(l.x)} x2={X(l.x)} y1={m.t} y2={m.t + ph} stroke="var(--bc-muted)"
                    strokeWidth={1.5} strokeDasharray="6 4" />
              {/* along the line, reading upwards, so neighboring limits never collide */}
              <text className={styles.refLabel} transform={`translate(${X(l.x) - 7} ${m.t + ph - 8}) rotate(-90)`}
                    textAnchor="start">{l.label}</text>
            </g>
          ))}

          {refY && (
            <g>
              <line x1={m.l} x2={m.l + pw} y1={Y(refY.y)} y2={Y(refY.y)} stroke="var(--bc-muted)"
                    strokeWidth={1.5} strokeDasharray="6 4" />
              <text className={styles.refLabel} x={m.l + 6} y={Y(refY.y) - 7}>{refY.label}</text>
            </g>
          )}

          {idx != null && (
            <line x1={X(x[idx])} x2={X(x[idx])} y1={m.t} y2={m.t + ph} stroke="var(--bc-axis)" strokeWidth={1} />
          )}

          {drawn.map(l => (
            <path key={l.key} d={path(l.values)} fill="none" stroke={toneVar[l.tone]}
                  strokeWidth={l.tone === 'context' ? 2 : 2.5} strokeDasharray={l.dash}
                  strokeLinejoin="round" strokeLinecap={l.dash ? 'butt' : 'round'} />
          ))}
          {ends.map(e => (
            <circle key={`d${e.line.key}`} cx={e.cx} cy={e.cy} r={4.5} fill={toneVar[e.line.tone]}
                    stroke="var(--bc-surface)" strokeWidth={2} />
          ))}
          {idx != null && lines.map(l => {
            const v = l.values[idx];
            return v == null ? null : (
              <circle key={`h${l.key}`} cx={X(x[idx])} cy={Y(v)} r={4.5} fill={toneVar[l.tone]}
                      stroke="var(--bc-surface)" strokeWidth={2} />
            );
          })}
          {endLabels && ends.filter(e => e.i === x.length - 1).map(e => {
            const atEdge = true;
            return (
              <text key={`l${e.line.key}`} x={atEdge ? m.l + pw + 10 : e.cx + 8} y={atEdge ? e.ly : e.cy - 9}
                    dy="0.32em" textAnchor="start"
                    className={e.line.tone === 'context' ? styles.endLabelContext : styles.endLabel}>
                {e.line.label}
              </text>
            );
          })}

          <rect x={m.l} y={m.t} width={pw} height={ph} fill="transparent"
                onPointerMove={onMove} onPointerDown={onMove} onPointerLeave={() => setIdx(null)} />
        </svg>

        {idx != null && (
          <div className={styles.tip} style={{left: tipLeft, top: m.t + 4}}>
            <div className={styles.tipHead}>{fmtN(x[idx])} unknowns</div>
            {lines.map(l => (
              <div key={l.key} className={styles.tipRow}>
                <Swatch line={l} />
                <span className={styles.tipValue}>{l.values[idx] == null ? '–' : fmtY(l.values[idx] as number)}</span>
                <span>{l.label}{l.detail?.[idx] ? ` · ${l.detail[idx]}` : ''}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      <details className={styles.table}>
        <summary>Table</summary>
        <table>
          <thead>
            <tr><th>unknowns</th>{lines.map(l => <th key={l.key}>{l.label}</th>)}</tr>
          </thead>
          <tbody>
            {x.map((v, i) => (
              <tr key={v}>
                <td>{v.toLocaleString('en-US')}</td>
                {lines.map(l => <td key={l.key}>{l.values[i] == null ? '–' : fmtY(l.values[i] as number)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
