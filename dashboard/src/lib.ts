import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();

/** Fetch one exported JSON snapshot (public/data/<name>.json), cached per session. */
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    }));
  }
  return cache.get(name) as Promise<T>;
}

export function useData<T>(name: string | null): { data: T | null; error: string | null } {
  const [state, set] = useState<{ data: T | null; error: string | null }>({ data: null, error: null });
  useEffect(() => {
    if (!name) return;
    let live = true;
    set({ data: null, error: null });
    load<T>(name).then((d) => live && set({ data: d, error: null }), (e) => live && set({ data: null, error: String(e) }));
    return () => { live = false; };
  }, [name]);
  return state;
}

/** Minimal hash router: #/players, #/player/123 ... (works on any static host). */
export function useRoute(): string[] {
  const read = () => (window.location.hash.replace(/^#\/?/, "") || "today").split("/");
  const [r, set] = useState(read);
  useEffect(() => {
    const on = () => { set(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}

export const go = (path: string) => { window.location.hash = `#/${path}`; };

/** Warm the cache for every page's data so switching tabs is instant. */
export function prefetchAll() {
  ["meta", "today", "clusters", "bets", "models"].forEach((n) => load(n).catch(() => undefined));
}

export const headshot = (id: number) => `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`;

export const fmt = {
  n: (v: number | null | undefined, d = 1) => (v == null ? "-" : v.toFixed(d)),
  pct: (v: number | null | undefined, d = 1) => (v == null ? "-" : `${(v * 100).toFixed(d)}%`),
  signed: (v: number | null | undefined, d = 1) => (v == null ? "-" : `${v > 0 ? "+" : ""}${v.toFixed(d)}`),
  signedPct: (v: number | null | undefined, d = 1) => (v == null ? "-" : `${v > 0 ? "+" : ""}${(v * 100).toFixed(d)}%`),
  odds: (v: number | null | undefined) => (v == null ? "-" : v > 0 ? `+${v}` : `${v}`),
  date: (s: string | null | undefined) => (s ? new Date(s).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "-"),
  time: (s: string | null | undefined) =>
    s ? new Date(s + (s.endsWith("Z") ? "" : "Z")).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "-",
};

export const STAT_NAME: Record<string, string> = {
  pts: "Points", reb: "Rebounds", ast: "Assists", pra: "Pts+Reb+Ast", fg3m: "Threes", stl: "Steals", blk: "Blocks",
};

/** Colour per tag: 3 nominal tags take the first three validated slots; an ordinal axis
 *  (rebounding, low -> high) takes one blue ramp, brighter = more. */
export const NOMINAL = ["var(--c1)", "var(--c2)", "var(--c3)"];
export const ORDINAL = ["#184f95", "#2a78d6", "#6da7ec", "#b7d3f6"];
export const tagColor = (ordinal: boolean, i: number) => (ordinal ? ORDINAL[i] : NOMINAL[i]) ?? "var(--muted)";
