import { quadtree } from "d3-quadtree";
import { scaleLinear } from "d3-scale";
import { area, line } from "d3-shape";
import { useMemo, useRef, useState, type ReactNode } from "react";

export const M = { t: 12, r: 16, b: 40, l: 48 };

export function useWidth(initial = 800) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(initial);
  const obs = useRef<ResizeObserver | null>(null);
  const attach = (el: HTMLDivElement | null) => {
    obs.current?.disconnect();
    (ref as { current: HTMLDivElement | null }).current = el;
    if (el) {
      obs.current = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)));
      obs.current.observe(el);
    }
  };
  return { ref, attach, w };
}

function ticks(scale: ReturnType<typeof scaleLinear<number, number>>, n = 5) {
  return scale.ticks(n);
}

// ------------------------------------------------------------------ scatter
export type Dot = { id: number; x: number; y: number; color: string; dim?: boolean; ring?: boolean };

export function Scatter({ dots, xLabel, yLabel, height = 460, renderHover, onPick, highlight }: {
  dots: Dot[]; xLabel: string; yLabel: string; height?: number;
  renderHover: (id: number) => ReactNode; onPick?: (id: number) => void; highlight?: number | null;
}) {
  const { attach, w } = useWidth();
  const [hover, setHover] = useState<{ id: number; px: number; py: number } | null>(null);
  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  const { x, y, tree } = useMemo(() => {
    const xs = dots.map((d) => d.x), ys = dots.map((d) => d.y);
    const pad = (a: number[], f = 0.06) => { const lo = Math.min(...a), hi = Math.max(...a); const p = (hi - lo) * f; return [lo - p, hi + p]; };
    const x = scaleLinear().domain(pad(xs)).range([0, iw]).nice();
    const y = scaleLinear().domain(pad(ys)).range([ih, 0]).nice();
    const tree = quadtree<Dot>().x((d) => x(d.x)).y((d) => y(d.y)).addAll(dots);
    return { x, y, tree };
  }, [dots, iw, ih]);

  const nearest = (e: React.MouseEvent<SVGRectElement>, radius: number) => {
    const r = (e.currentTarget as SVGRectElement).getBoundingClientRect();
    const d = tree.find(e.clientX - r.left, e.clientY - r.top, radius); // hit target larger than the mark
    return d ? { id: d.id, px: x(d.x) + M.l, py: y(d.y) + M.t } : null;
  };
  const onMove = (e: React.MouseEvent<SVGRectElement>) => { if (!touch.current) setHover(nearest(e, 18)); };
  // Touch: the first tap on a dot shows its card, a second tap on the same dot opens it.
  const touch = useRef(false);
  const onClick = (e: React.MouseEvent<SVGRectElement>) => {
    const d = nearest(e, touch.current ? 26 : 18);
    if (!d) { setHover(null); return; }
    if (touch.current && hover?.id !== d.id) { setHover(d); return; }
    onPick?.(d.id);
  };
  const flipX = hover && hover.px > w - 260;
  const flipY = hover && hover.py > height - 230;
  const hl = dots.find((d) => d.id === highlight);

  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={height}>
        <g transform={`translate(${M.l},${M.t})`}>
          <g className="grid">
            {ticks(y).map((t) => <line key={`y${t}`} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}
          </g>
          {ticks(y).map((t) => <text key={`yl${t}`} x={-10} y={y(t)} dy="0.32em" textAnchor="end">{t}</text>)}
          {ticks(x, 6).map((t) => <text key={`xl${t}`} x={x(t)} y={ih + 18} textAnchor="middle">{t}</text>)}
          <text className="axis-label" x={iw} y={ih + 34} textAnchor="end">{xLabel} →</text>
          <text className="axis-label" transform={`translate(${-36},0) rotate(-90)`} textAnchor="end">{yLabel} →</text>
          {dots.map((d) => (
            <circle key={d.id} cx={x(d.x)} cy={y(d.y)} r={hover?.id === d.id ? 7 : 4.5}
                    fill={d.color} opacity={d.dim ? 0.16 : hover && hover.id !== d.id ? 0.55 : 0.9}
                    stroke={d.ring ? "var(--ink)" : "var(--surface)"} strokeWidth={d.ring ? 1.5 : 1}
                    style={{ transition: "r .12s, opacity .12s" }} />
          ))}
          {hl && <circle cx={x(hl.x)} cy={y(hl.y)} r={11} fill="none" stroke="var(--ink)" strokeWidth={1.5} />}
          <rect width={iw} height={ih} fill="transparent" style={{ cursor: hover ? "pointer" : "default" }}
                onPointerDown={(e) => { touch.current = e.pointerType !== "mouse"; }}
                onMouseMove={onMove} onMouseLeave={() => { if (!touch.current) setHover(null); }}
                onClick={onClick} />
        </g>
      </svg>
      {hover && (
        <div className="hovercard" style={{
          left: flipX ? hover.px - 248 : hover.px + 16, top: flipY ? hover.py - 220 : hover.py + 12,
          ["--origin" as string]: `${flipX ? "right" : "left"} ${flipY ? "bottom" : "top"}`,
        }}>
          {renderHover(hover.id)}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ line (+ optional bars)
export function LineChart({ points, bars, height = 220, yLabel, refLine, labels }: {
  points: { x: number; y: number }[]; bars?: { x: number; y: number }[]; height?: number; yLabel?: string;
  refLine?: number; labels?: string[];
}) {
  const { attach, w } = useWidth();
  const [hi, setHi] = useState<number | null>(null);
  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  const all = [...points, ...(bars ?? [])];
  if (!all.length) return <div className="empty">No data yet</div>;
  const x = scaleLinear().domain([Math.min(...all.map((p) => p.x)), Math.max(...all.map((p) => p.x))]).range([0, iw]);
  const ys = all.map((p) => p.y).concat(refLine != null ? [refLine] : []);
  const y = scaleLinear().domain([Math.min(0, ...ys), Math.max(...ys) * 1.08 || 1]).range([ih, 0]).nice();
  const path = line<{ x: number; y: number }>().x((p) => x(p.x)).y((p) => y(p.y))(points) ?? "";
  const bw = bars?.length ? Math.max(2, Math.min(14, iw / bars.length - 2)) : 0;
  const near = hi != null ? (bars?.length ? bars : points)[hi] : null;
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={height}
           onMouseMove={(e) => {
             const r = e.currentTarget.getBoundingClientRect();
             const src = bars?.length ? bars : points;
             const mx = x.invert(e.clientX - r.left - M.l);
             let best = 0;
             src.forEach((p, i) => { if (Math.abs(p.x - mx) < Math.abs(src[best].x - mx)) best = i; });
             setHi(best);
           }} onMouseLeave={() => setHi(null)}>
        <g transform={`translate(${M.l},${M.t})`}>
          <g className="grid">{y.ticks(4).map((t) => <line key={t} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}</g>
          {y.ticks(4).map((t) => <text key={`l${t}`} x={-10} y={y(t)} dy="0.32em" textAnchor="end">{t}</text>)}
          {yLabel && <text className="axis-label" transform="translate(-36,0) rotate(-90)" textAnchor="end">{yLabel}</text>}
          {bars?.map((b, i) => (
            <rect key={i} x={x(b.x) - bw / 2} y={y(Math.max(0, b.y))} width={bw} rx={2}
                  height={Math.abs(y(b.y) - y(0))} fill="var(--c1)" opacity={hi === i ? 0.9 : 0.45} />
          ))}
          {refLine != null && <line x1={0} x2={iw} y1={y(refLine)} y2={y(refLine)} stroke="var(--muted)" strokeDasharray="3 4" />}
          <path d={path} fill="none" stroke="var(--ink)" strokeWidth={2} />
          {near && <line x1={x(near.x)} x2={x(near.x)} y1={0} y2={ih} stroke="var(--line)" />}
        </g>
      </svg>
      {near && hi != null && (
        <div className="hovercard" style={{ left: Math.min(x(near.x) + M.l + 12, w - 180), top: 8, width: 170 }}>
          <div className="body small">{(bars?.length ? hoverText(bars[hi], points, labels?.[hi]) : `${near.y.toFixed(1)}`)}</div>
        </div>
      )}
    </div>
  );
}

function hoverText(b: { x: number; y: number }, pts: { x: number; y: number }[], label?: string) {
  const p = pts.find((q) => q.x === b.x);
  return `${label ?? `Game ${b.x + 1}`}: ${b.y}${p ? ` · trend ${p.y.toFixed(1)}` : ""}`;
}

// ------------------------------------------------------------------ CI rows (dot + whisker)
export function CIRows({ rows, height = 28, label = "Δ log loss vs baseline (lower is better)" }: {
  rows: { key: string; label: string; v: number; lo: number; hi: number; color: string }[]; height?: number; label?: string;
}) {
  const { attach, w } = useWidth();
  const narrow = w < 480;
  const vw = 60; // room for the value labels, so long intervals never run under them
  const lw = narrow ? 104 : 150, iw = w - lw - M.r - 10 - vw;
  const ext = Math.max(...rows.flatMap((r) => [Math.abs(r.lo), Math.abs(r.hi)]), 0.01);
  const x = scaleLinear().domain([-ext, ext]).range([0, iw]).nice();
  const H = rows.length * height + 48; // room for tick labels and the axis title
  return (
    <div ref={attach} className="chart-box">
      <svg className="chart" width={w} height={H}>
        <g transform={`translate(${lw},8)`}>
          <line x1={x(0)} x2={x(0)} y1={0} y2={rows.length * height} stroke="var(--muted)" />
          {rows.map((r, i) => (
            <g key={r.key} transform={`translate(0,${i * height + height / 2})`}>
              <text x={-12} dy="0.32em" textAnchor="end" style={{ fill: "var(--ink-2)" }}>{r.label}</text>
              <line x1={x(r.lo)} x2={x(r.hi)} stroke={r.color} strokeWidth={2} strokeLinecap="round" />
              <circle cx={x(r.v)} r={5} fill={r.color} stroke="var(--surface)" strokeWidth={2} />
              <text x={iw + vw} dy="0.32em" textAnchor="end">{r.v > 0 ? "+" : ""}{r.v.toFixed(4)}</text>
            </g>
          ))}
          {x.ticks(narrow ? 3 : 5).map((t) => <text key={t} x={x(t)} y={rows.length * height + 14} textAnchor="middle">{t}</text>)}
          <text className="axis-label" x={iw / 2} y={rows.length * height + 30} textAnchor="middle">{narrow ? label.replace(/ \(.*\)$/, "") : label}</text>
        </g>
      </svg>
    </div>
  );
}

// ------------------------------------------------------------------ PIT histogram
export function PitHistogram({ bins, height = 150 }: { bins: number[]; height?: number }) {
  const { attach, w } = useWidth(300);
  const iw = w - 28, ih = height - 30;
  const y = scaleLinear().domain([0, Math.max(0.2, ...bins)]).range([ih, 0]);
  const bw = iw / bins.length;
  return (
    <div ref={attach} className="chart-box">
      <svg className="chart" width={w} height={height}>
        <g transform="translate(14,6)">
          {bins.map((b, i) => <rect key={i} x={i * bw + 1} width={bw - 2} y={y(b)} height={ih - y(b)} rx={2} fill="var(--c1)" opacity={0.75} />)}
          <line x1={0} x2={iw} y1={y(0.1)} y2={y(0.1)} stroke="var(--ink-2)" strokeDasharray="3 4" />
          <text x={0} y={ih + 16}>0</text><text x={iw} y={ih + 16} textAnchor="end">1</text>
          <text x={iw / 2} y={ih + 16} textAnchor="middle">PIT (flat = calibrated)</text>
        </g>
      </svg>
    </div>
  );
}

// ------------------------------------------------------------------ bankroll area
export function Equity({ points, height = 220 }: { points: { x: number; y: number }[]; height?: number }) {
  const { attach, w } = useWidth();
  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  if (points.length < 2) return <div ref={attach} className="empty chart-box">The bankroll curve appears once paper bets settle.</div>;
  const x = scaleLinear().domain([0, points.length - 1]).range([0, iw]);
  const lo = Math.min(...points.map((p) => p.y)), hi = Math.max(...points.map((p) => p.y));
  const y = scaleLinear().domain([lo - (hi - lo) * 0.1 - 1, hi + (hi - lo) * 0.1 + 1]).range([ih, 0]).nice();
  const a = area<{ x: number; y: number }>().x((_, i) => x(i)).y0(ih).y1((p) => y(p.y))(points) ?? "";
  const l = line<{ x: number; y: number }>().x((_, i) => x(i)).y((p) => y(p.y))(points) ?? "";
  return (
    <div ref={attach} className="chart-box">
      <svg className="chart" width={w} height={height}>
        <g transform={`translate(${M.l},${M.t})`}>
          <g className="grid">{y.ticks(4).map((t) => <line key={t} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}</g>
          {y.ticks(4).map((t) => <text key={`l${t}`} x={-10} y={y(t)} dy="0.32em" textAnchor="end">{t}</text>)}
          <path d={a} fill="var(--c1)" opacity={0.12} />
          <path d={l} fill="none" stroke="var(--c1)" strokeWidth={2} />
        </g>
      </svg>
    </div>
  );
}
