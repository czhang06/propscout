import { quadtree } from "d3-quadtree";
import { scaleLinear } from "d3-scale";
import { curveCatmullRomClosed, line } from "d3-shape";
import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";

/** One player on the map. `group` is the role tag; `core` marks confident members (they draw the territory). */
export type MapDot = {
  id: number; x: number; y: number; color: string; group: number; core: boolean;
  dim?: boolean; ring?: boolean; similar?: number[];
};
export type Region = { id: number; name: string; color: string; active?: boolean };

const AX = { t: 16, r: 18, b: 40, l: 52 };  // room for ticks and axis titles
const MP = { t: 14, r: 14, b: 10, l: 14 };  // the similarity map has no axes
type P = [number, number];

function useSize() {
  const [w, setW] = useState(800);
  const obs = useRef<ResizeObserver | null>(null);
  const ref = (el: HTMLDivElement | null) => {
    obs.current?.disconnect();
    if (el) {
      obs.current = new ResizeObserver(([e]) => setW(Math.max(300, e.contentRect.width)));
      obs.current.observe(el);
    }
  };
  return { ref, w };
}

/** Convex hull (Andrew's monotone chain). */
function hull(pts: P[]): P[] {
  if (pts.length < 3) return pts;
  const s = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: P, a: P, b: P) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: P[] = [], hi: P[] = [];
  for (const p of s) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of s.reverse()) { while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
  return lo.slice(0, -1).concat(hi.slice(0, -1));
}

/** A soft blob around a role's core members: drop far outliers, take the hull, push it out, round it. */
function territory(pts: P[], pad = 9): { d: string; c: P } | null {
  if (pts.length < 3) return null;
  // Centre on the medoid (the member closest to all others), not the mean: roles that are
  // spread out on the map still get their label where their players actually are.
  let best = 0, bestSum = Infinity;
  pts.forEach((p, i) => {
    const s = pts.reduce((a, q) => a + Math.hypot(p[0] - q[0], p[1] - q[1]), 0);
    if (s < bestSum) { bestSum = s; best = i; }
  });
  const [cx, cy] = pts[best];
  const dist = pts.map((p) => Math.hypot(p[0] - cx, p[1] - cy));
  const med = [...dist].sort((a, b) => a - b)[Math.floor(dist.length / 2)] || 1;
  const kept = pts.filter((_, i) => dist[i] <= med * 1.6);
  const h = hull(kept.length >= 3 ? kept : pts).map(([x, y]): P => {
    const dx = x - cx, dy = y - cy, n = Math.hypot(dx, dy) || 1;
    return [x + (dx / n) * pad, y + (dy / n) * pad];
  });
  const d = line().curve(curveCatmullRomClosed.alpha(0.6))(h);
  return d ? { d, c: [cx, cy] } : null;
}

/** Nudge labels apart vertically so role names don't sit on top of each other. */
function placeLabels(items: { id: number; x: number; y: number; text: string }[]) {
  const out = items.map((l) => ({ ...l, w: l.text.length * 6.4 + 12 })).sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 6; pass++) {
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        const a = out[i], b = out[j];
        if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < 16) {
          const push = (16 - Math.abs(a.y - b.y)) / 2 + 0.5;
          if (a.y <= b.y) { a.y -= push; b.y += push; } else { a.y += push; b.y -= push; }
        }
      }
    }
  }
  return out;
}

export function RoleMap({ dots, regions, mode, xLabel, yLabel, fmtX, fmtY, viewKey, highlight, onPick, renderHover }: {
  dots: MapDot[]; regions: Region[]; mode: "map" | "axes"; xLabel?: string; yLabel?: string;
  fmtX?: (v: number) => string; fmtY?: (v: number) => string; viewKey: string; highlight?: number | null;
  onPick?: (id: number) => void; renderHover: (id: number) => ReactNode;
}) {
  const { ref, w } = useSize();
  const M = mode === "map" ? MP : AX;
  const height = Math.round(Math.min(600, Math.max(380, w * 0.62)));
  const iw = w - M.l - M.r, ih = height - M.t - M.b;
  const [hover, setHover] = useState<number | null>(null);
  const touch = useRef(false);

  const { x, y, pos, tree, clipped } = useMemo(() => {
    const xs = dots.map((d) => d.x), ys = dots.map((d) => d.y);
    // With raw stats on the axes, a few low-minute players with extreme per-36 numbers would squash
    // everyone else into a corner: scale to the 1st-99th percentile and pin the rest to the edge.
    const q = (a: number[], f: number) => { const s = [...a].sort((m, n) => m - n); return s[Math.min(s.length - 1, Math.max(0, Math.round(f * (s.length - 1))))]; };
    const dom = (a: number[]) => {
      const lo = mode === "axes" ? q(a, 0.01) : Math.min(...a), hi = mode === "axes" ? q(a, 0.99) : Math.max(...a);
      const p = (hi - lo) * 0.05 || 1; return [lo - p, hi + p];
    };
    const x = scaleLinear().domain(dom(xs)).range([0, iw]).clamp(true);
    const y = scaleLinear().domain(dom(ys)).range([ih, 0]).clamp(true);
    if (mode === "axes") { x.nice(); y.nice(); }
    const [x0, x1] = x.domain(), [y0, y1] = y.domain();
    const clipped = mode === "axes" ? dots.filter((d) => d.x < x0 || d.x > x1 || d.y < y0 || d.y > y1).length : 0;
    const pos = new Map(dots.map((d) => [d.id, [x(d.x), y(d.y)] as P]));
    const tree = quadtree<MapDot>().x((d) => pos.get(d.id)![0]).y((d) => pos.get(d.id)![1]).addAll(dots);
    return { x, y, pos, tree, clipped };
  }, [dots, iw, ih, mode]);

  // On the similarity map every role gets its territory and label. With two raw stats as axes the
  // roles overlap heavily, so only the role in focus (hovered or picked in the list) is drawn.
  const shown = useMemo(() => (mode === "map" ? regions : regions.filter((r) => r.active)), [regions, mode]);
  const shapes = useMemo(() => shown.map((r) => {
    const pts = dots.filter((d) => d.group === r.id && d.core).map((d) => pos.get(d.id)!);
    const all = dots.filter((d) => d.group === r.id).map((d) => pos.get(d.id)!);
    const t = territory(pts.length >= 3 ? pts : all);
    return { r, t };
  }), [shown, dots, pos]);

  // Narrow screens: ten labels can't fit, so only the role in focus is named (the list below is the legend).
  const compact = w < 560;
  const labels = useMemo(() => placeLabels(shapes.filter((s) => s.t && (!compact || s.r.active)).map((s) => ({
    id: s.r.id, x: s.t!.c[0], y: s.t!.c[1] - 14, text: s.r.name,
  }))).map((l) => ({ ...l, x: Math.min(Math.max(l.x, l.w / 2), iw - l.w / 2), y: Math.min(Math.max(l.y, 8), ih - 8) })),
  [shapes, compact, iw, ih]);

  // Reset hover when the view changes (dots glide to their new places).
  const lastKey = useRef(viewKey);
  useLayoutEffect(() => { if (lastKey.current !== viewKey) { lastKey.current = viewKey; setHover(null); } }, [viewKey]);

  const hovered = hover != null ? dots.find((d) => d.id === hover) : undefined;
  const sim = new Set(hovered?.similar ?? []);
  const anyActive = regions.some((r) => r.active);

  const nearest = (e: React.MouseEvent<SVGRectElement>, radius: number) => {
    const b = e.currentTarget.getBoundingClientRect();
    return tree.find(e.clientX - b.left, e.clientY - b.top, radius)?.id ?? null;
  };
  const onMove = (e: React.MouseEvent<SVGRectElement>) => { if (!touch.current) setHover(nearest(e, 16)); };
  const onClick = (e: React.MouseEvent<SVGRectElement>) => {
    const id = nearest(e, touch.current ? 24 : 16);
    if (id == null) { setHover(null); return; }
    if (touch.current && hover !== id) { setHover(id); return; } // first tap shows the card
    onPick?.(id);
  };

  const hp = hovered ? pos.get(hovered.id)! : null;
  const hl = highlight != null ? pos.get(highlight) : undefined;
  const flipX = hp && hp[0] + M.l > w - 270;
  const flipY = hp && hp[1] + M.t > height - 250;

  return (
    <div ref={ref} className="rolemap" style={{ position: "relative" }}>
      <svg width={w} height={height} className="chart">
        <defs>
          <radialGradient id="mapglow" cx="50%" cy="45%" r="65%">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="0.035" />
            <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
          </radialGradient>
        </defs>
        <rect width={w} height={height} fill="url(#mapglow)" />
        <g transform={`translate(${M.l},${M.t})`}>
          {mode === "axes" && (
            <g className="grid">
              {y.ticks(5).map((t) => <line key={`y${t}`} x1={0} x2={iw} y1={y(t)} y2={y(t)} />)}
              {y.ticks(5).map((t) => <text key={`yl${t}`} x={-10} y={y(t)} dy="0.32em" textAnchor="end">{fmtY ? fmtY(t) : t}</text>)}
              {x.ticks(6).map((t) => <text key={`xl${t}`} x={x(t)} y={ih + 18} textAnchor="middle">{fmtX ? fmtX(t) : t}</text>)}
              <text className="axis-label" x={iw} y={ih + 34} textAnchor="end">{xLabel} →</text>
              <text className="axis-label" transform={`translate(${-40},0) rotate(-90)`} textAnchor="end">{yLabel} →</text>
            </g>
          )}

          <g key={`terr-${viewKey}`} className="territories">
            {shapes.map(({ r, t }) => t && (
              <path key={r.id} d={t.d} fill={r.color} stroke={r.color}
                    className={`terr ${r.active ? "active" : ""} ${anyActive && !r.active ? "muted" : ""}`} />
            ))}
          </g>

          {hovered && hp && (
            <g className="links">
              {[...sim].map((sid) => {
                const q = pos.get(sid);
                return q && <line key={sid} x1={hp[0]} y1={hp[1]} x2={q[0]} y2={q[1]} />;
              })}
            </g>
          )}

          <g className="dots">
            {dots.map((d) => {
              const [px, py] = pos.get(d.id)!;
              const isH = d.id === hover, isS = sim.has(d.id);
              const op = d.dim ? 0.12 : hovered && !isH && !isS ? 0.35 : 0.92;
              return (
                <g key={d.id} className="dot" style={{ transform: `translate(${px}px, ${py}px)` }}>
                  <circle r={isH ? 7.5 : isS ? 5.5 : 4.5} fill={d.color} opacity={op}
                          stroke={d.ring || isS ? "var(--ink)" : "var(--surface)"} strokeWidth={d.ring || isS ? 1.5 : 1} />
                </g>
              );
            })}
          </g>

          <g key={`lab-${viewKey}`} className="maplabels">
            {labels.map((l) => {
              const r = regions.find((g) => g.id === l.id)!;
              return (
                <text key={l.id} x={l.x} y={l.y} textAnchor="middle" dy="0.32em"
                      className={`maplabel ${r.active ? "active" : ""} ${anyActive && !r.active ? "muted" : ""} ${hovered ? "quiet" : ""}`}>
                  {l.text}
                </text>
              );
            })}
          </g>

          {hl && <circle className="locate" cx={hl[0]} cy={hl[1]} r={12} />}
          <rect width={iw} height={ih} fill="transparent" style={{ cursor: hover != null ? "pointer" : "default" }}
                onPointerDown={(e) => { touch.current = e.pointerType !== "mouse"; }}
                onMouseMove={onMove} onMouseLeave={() => { if (!touch.current) setHover(null); }} onClick={onClick} />
        </g>
      </svg>
      {mode === "map" && <div className="mapnote">Nearby dots are players with similar profiles across all 15 stats. The map's directions have no units.</div>}
      {mode === "axes" && clipped > 0 && <div className="mapnote">{clipped} player{clipped === 1 ? "" : "s"} with extreme values (usually very few minutes) pinned to the edge.</div>}
      {hovered && hp && (
        <div className="hovercard" style={{
          left: flipX ? hp[0] + M.l - 262 : hp[0] + M.l + 16, top: flipY ? hp[1] + M.t - 240 : hp[1] + M.t + 12,
          ["--origin" as string]: `${flipX ? "right" : "left"} ${flipY ? "bottom" : "top"}`,
        }}>
          {renderHover(hovered.id)}
        </div>
      )}
    </div>
  );
}
