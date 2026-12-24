import { scaleLinear, scaleUtc } from "d3-scale";
import { line } from "d3-shape";
import { useState, type KeyboardEvent, type ReactNode } from "react";
import { M, useWidth } from "./charts";

export const DAY = 86_400_000;
/** Export dates are plain ET game dates; read and print them as UTC so no time zone shifts the day. */
export const utc = (s: string) => Date.parse(s.length === 10 ? `${s}T00:00Z` : /Z$/.test(s) ? s : `${s}Z`);
export const day = (t: number | string) =>
  new Date(typeof t === "string" ? utc(t) : t).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });

export type TimePoint = { t: number; y: number; hollow?: boolean; tip: ReactNode };
export type TimeSeries = { key: string; color: string; dashed?: boolean; dots?: boolean; step?: boolean; points: TimePoint[] };
export type Marker = { t: number; strong: boolean; tip: string };

/** Split where more than two weeks have no games (the off-season), so no line is drawn across a gap. */
function runs(points: TimePoint[]): TimePoint[][] {
  const out: TimePoint[][] = [];
  points.forEach((p, i) => { if (i && p.t - points[i - 1].t <= 15 * DAY) out[out.length - 1].push(p); else out.push([p]); });
  return out;
}

/** Values over calendar time on one axis: lines or bars, an optional named reference line, an optional
 *  shaded band, and model-version markers. Hover, tap or use the arrow keys to read a point. */
export function TimeChart({ label, series, bars, domain, yTicks, yFormat, yLabel, refLine, band, markers = [], minSpan = 0, height = 230,
  note = "The same values are in the table below.", xNote }: {
  label: string; series?: TimeSeries[]; bars?: TimePoint[]; domain: [number, number]; yTicks?: number;
  yFormat: (v: number) => string; yLabel: string; refLine?: { y: number; label: string };
  band?: { t: number; lo: number; hi: number }[]; markers?: Marker[]; minSpan?: number; height?: number;
  note?: string; xNote?: string;
}) {
  const { attach, w } = useWidth(520);
  const [at, setAt] = useState<number | null>(null);
  const lines = series ?? [];
  const pts = [...lines.flatMap((s) => s.points), ...(bars ?? [])];
  const stops = [...new Set(pts.map((p) => p.t))].sort((a, b) => a - b);
  if (!stops.length) return <div className="empty">No data yet</div>;

  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  const x = scaleUtc().domain(domain).range([0, iw]);
  const ys = [...pts.map((p) => p.y), ...(refLine ? [refLine.y] : []), ...(band ?? []).flatMap((b) => [b.lo, b.hi]), ...(bars ? [0] : [])];
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const pad = Math.max((hi - lo) * 0.12, (minSpan - (hi - lo)) / 2, 1e-6);
  if (!bars) lo -= pad;
  hi += pad;
  const y = scaleLinear().domain([lo, hi]).range([ih, 0]).nice(yTicks ?? 4);
  // Monday ticks thinned to what fits, or months once the span passes half a year
  const mondays: number[] = [];
  for (let t = domain[0]; t < domain[1]; t += 7 * DAY) mondays.push(t);
  const long = mondays.length > 26;
  const every = Math.ceil(mondays.length / Math.max(2, Math.floor(iw / 62)));
  const xTicks = long ? x.ticks(Math.max(2, Math.floor(iw / 80))).map(Number) : mondays.filter((_, i) => i % every === 0);
  const tickText = (t: number) => long
    ? new Date(t).toLocaleDateString(undefined, { month: "short", year: "numeric", timeZone: "UTC" }) : day(t);
  const bw = Math.min(24, x(domain[0] + 7 * DAY) - 6);

  const pick = (clientX: number, el: Element) => {
    const mx = clientX - el.getBoundingClientRect().left - M.l;
    setAt(stops.reduce((a, b) => (Math.abs(x(b) - mx) < Math.abs(x(a) - mx) ? b : a)));
  };
  const onKey = (e: KeyboardEvent) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (e.key === "Escape") setAt(null);
    if (!step) return;
    e.preventDefault();
    const i = at == null ? (step > 0 ? -1 : stops.length) : stops.indexOf(at);
    setAt(stops[Math.max(0, Math.min(stops.length - 1, i + step))]);
  };
  const tips = at == null ? [] : pts.filter((p) => p.t === at);
  const near = at == null ? [] : markers.filter((m) => Math.abs(m.t - at) <= 3.5 * DAY);

  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart timechart" width={w} height={height} role="img" aria-label={`${label}. ${note}`} tabIndex={0}
           onKeyDown={onKey} onBlur={() => setAt(null)} onPointerDown={(e) => pick(e.clientX, e.currentTarget)}
           onPointerMove={(e) => pick(e.clientX, e.currentTarget)} onPointerLeave={(e) => { if (e.pointerType === "mouse") setAt(null); }}>
        <g transform={`translate(${M.l},${M.t})`}>
          <g className="grid">{y.ticks(yTicks ?? 4).map((t) => <line key={t} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}</g>
          {y.ticks(yTicks ?? 4).map((t) => <text key={t} x={-8} y={y(t)} dy="0.32em" textAnchor="end">{yFormat(t)}</text>)}
          {xTicks.map((t) => <text key={t} x={x(t)} y={ih + 16} textAnchor={long ? "middle" : "start"}>{tickText(t)}</text>)}
          <text className="axis-label" x={0} y={ih + 34}>{yLabel}</text>
          <text className="axis-label" x={iw} y={ih + 34} textAnchor="end">{xNote ?? (long ? "week by week" : "week starting")}</text>
          {band?.map((b) => <rect key={b.t} x={x(b.t - 3.5 * DAY)} width={x(b.t + 3.5 * DAY) - x(b.t - 3.5 * DAY)}
                                  y={y(b.hi)} height={y(b.lo) - y(b.hi)} fill="var(--muted)" opacity={0.16} />)}
          {markers.map((m) => m.strong
            ? <g key={`${m.t}${m.tip}`}><line x1={x(m.t)} x2={x(m.t)} y1={0} y2={ih} stroke="var(--ink)" strokeWidth={1.5} />
                <path d={`M${x(m.t) - 5},0h10l-5,8z`} fill="var(--ink)" /></g>
            : <line key={`${m.t}${m.tip}`} x1={x(m.t)} x2={x(m.t)} y1={ih - 9} y2={ih} stroke="var(--ink-2)" strokeWidth={1.5} />)}
          {at != null && <line x1={x(at)} x2={x(at)} y1={0} y2={ih} stroke="var(--muted)" />}
          {bars?.map((b) => {
            const top = y(Math.max(0, b.y)), h = Math.abs(y(b.y) - y(0)), r = Math.min(4, h);
            return <path key={b.t} d={`M${x(b.t) - bw / 2},${top + h}v${-(h - r)}q0,${-r} ${r},${-r}h${bw - 2 * r}q${r},0 ${r},${r}v${h - r}z`}
                         fill="var(--c1)" opacity={at == null || at === b.t ? 1 : 0.55} />;
          })}
          {refLine && <>
            <line x1={0} x2={iw} y1={y(refLine.y)} y2={y(refLine.y)} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" />
            {refLine.label && <text x={iw} y={y(refLine.y) - 6} textAnchor="end" className="halo">{refLine.label}</text>}
          </>}
          {lines.map((s) => {
            const path = s.step
              ? s.points.map((p, i) => (i ? `H${x(p.t)}V${y(p.y)}` : `M${x(p.t)},${y(p.y)}`)).join("")
              : runs(s.points).map((r) => line<TimePoint>().x((p) => x(p.t)).y((p) => y(p.y))(r) ?? "").join("");
            const sparse = s.points.length <= 26;
            const dots = s.dots === false ? s.points.slice(-1) : s.points.filter((p) => sparse || p.t === at);
            return (
              <g key={s.key}>
                <path d={path} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeDasharray={s.dashed && sparse ? "5 4" : undefined} />
                {dots.map((p) => (
                  <circle key={p.t} cx={x(p.t)} cy={y(p.y)} r={at === p.t ? 6 : 4.5} fill={p.hollow ? "var(--surface)" : s.color}
                          stroke={p.hollow ? s.color : "var(--surface)"} strokeWidth={2} />
                ))}
              </g>
            );
          })}
        </g>
      </svg>
      {at != null && (
        <div className="hovercard" role="status" style={{ left: Math.max(0, Math.min(x(at) + M.l + 12, w - 214)), top: 4, width: 214 }}>
          <div className="body small">
            {tips.map((p, i) => <div key={i} style={{ marginTop: i ? 8 : 0 }}>{p.tip}</div>)}
            {near.map((m) => <div key={`${m.t}${m.tip}`} className="muted" style={{ marginTop: 6 }}>{m.tip}</div>)}
          </div>
        </div>
      )}
    </div>
  );
}

export type CalPoint = { x: number; y: number; lo: number | null; hi: number | null; n: number };
export type CalSeries = { key: string; label: string; color: string; square?: boolean; points: CalPoint[] };

/** Predicted chance vs how often it happened; the diagonal is perfect calibration. */
export function CalibrationChart({ label, series, height = 340 }: { label: string; series: CalSeries[]; height?: number }) {
  const { attach, w } = useWidth(520);
  const [hi, setHi] = useState<{ s: CalSeries; p: CalPoint } | null>(null);
  const all = series.flatMap((s) => s.points.map((p) => ({ s, p })));
  if (!all.length) return <div className="empty">Not enough settled props yet</div>;
  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  const v = all.flatMap(({ p }) => [p.x, p.y, p.lo ?? p.y, p.hi ?? p.y]);
  const dom = [Math.max(0, Math.min(...v) - 0.03), Math.min(1, Math.max(...v) + 0.03)];
  const x = scaleLinear().domain(dom).range([0, iw]), y = scaleLinear().domain(dom).range([ih, 0]);
  const pct = (t: number) => `${Math.round(t * 100)}%`;
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - r.left - M.l, my = e.clientY - r.top - M.t;
    const d = (a: typeof all[number]) => Math.hypot(x(a.p.x) - mx, y(a.p.y) - my);
    const best = all.reduce((a, b) => (d(b) < d(a) ? b : a));
    setHi(d(best) < 40 ? best : null);
  };
  const onKey = (e: KeyboardEvent) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const i = all.findIndex((a) => a.p === hi?.p);
    setHi(all[(i + step + all.length) % all.length]);
  };
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart timechart" width={w} height={height} role="img" aria-label={`${label}. The same values are in the table below.`} tabIndex={0}
           onPointerMove={pick} onPointerDown={pick} onKeyDown={onKey} onBlur={() => setHi(null)}
           onPointerLeave={(e) => { if (e.pointerType === "mouse") setHi(null); }}>
        <g transform={`translate(${M.l},${M.t})`}>
          <g className="grid">{y.ticks(5).map((t) => <line key={t} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}</g>
          {y.ticks(5).map((t) => <text key={t} x={-8} y={y(t)} dy="0.32em" textAnchor="end">{pct(t)}</text>)}
          {x.ticks(5).map((t) => <text key={t} x={x(t)} y={ih + 16} textAnchor="middle">{pct(t)}</text>)}
          <text className="axis-label" x={iw} y={ih + 34} textAnchor="end">predicted chance of going over →</text>
          <text className="axis-label" transform="translate(-38,0) rotate(-90)" textAnchor="end">went over →</text>
          <line x1={x(dom[0])} y1={y(dom[0])} x2={x(dom[1])} y2={y(dom[1])} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" />
          <text x={x(dom[1]) - 8} y={y(dom[1]) + 26} textAnchor="end" className="halo">perfect</text>
          {series.map((s) => (
            <g key={s.key}>
              {s.points.map((p) => p.lo != null && p.hi != null && (
                <line key={`c${p.x}`} x1={x(p.x)} x2={x(p.x)} y1={y(p.lo)} y2={y(p.hi)} stroke={s.color} strokeWidth={1.5} opacity={0.5} />))}
              <path d={line<CalPoint>().x((p) => x(p.x)).y((p) => y(p.y))(s.points) ?? ""} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
              {s.points.map((p) => {
                const r = hi?.p === p ? 6.5 : 5;
                return s.square
                  ? <rect key={p.x} x={x(p.x) - r} y={y(p.y) - r} width={2 * r} height={2 * r} fill={s.color} stroke="var(--surface)" strokeWidth={2} />
                  : <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r={r} fill={s.color} stroke="var(--surface)" strokeWidth={2} />;
              })}
            </g>
          ))}
        </g>
      </svg>
      {hi && (
        <div className="hovercard" role="status" style={{ left: Math.max(0, Math.min(x(hi.p.x) + M.l + 14, w - 214)), top: Math.max(0, Math.min(y(hi.p.y), height - 120)), width: 214 }}>
          <div className="body small">
            <b>{(hi.p.y * 100).toFixed(1)}% went over</b>
            <div className="muted">{hi.s.label} said {(hi.p.x * 100).toFixed(1)}% · {hi.p.n} props</div>
            {hi.p.lo != null && hi.p.hi != null && <div className="muted">95% interval {pct(hi.p.lo)} to {pct(hi.p.hi)}</div>}
          </div>
        </div>
      )}
    </div>
  );
}
