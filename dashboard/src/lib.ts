import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();
const loaded = new Map<string, unknown>(); // resolved values, so revisiting a page renders at once

/** Fetch one exported JSON snapshot (public/data/<name>.json), cached per session. */
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    }).then((d) => { loaded.set(name, d); return d; },
      (e) => { cache.delete(name); throw e; })); // forget a failure, so the next visit tries again
  }
  return cache.get(name) as Promise<T>;
}

export function useData<T>(name: string | null): { data: T | null; error: string | null } {
  const hit = () => ({ data: (name && (loaded.get(name) as T)) || null, error: null });
  const [state, set] = useState<{ data: T | null; error: string | null }>(hit);
  useEffect(() => {
    if (!name) return;
    let live = true;
    if (!loaded.has(name)) set({ data: null, error: null });
    load<T>(name).then((d) => live && set({ data: d, error: null }), (e) => live && set({ data: null, error: String(e) }));
    return () => { live = false; };
  }, [name]);
  return state;
}

/** Minimal hash router: #/players, #/player/123?stat=reb ... (works on any static host). */
export function useRoute(): string[] {
  const read = () => (window.location.hash.replace(/^#\/?/, "").split("?")[0] || "today").split("/");
  const [r, set] = useState(read);
  useEffect(() => {
    // Remember how far down each page you were, so coming back (Back button or tab) lands there.
    const pageOf = () => window.location.hash.split("?")[0] || "#/today";
    if ("scrollRestoration" in history) history.scrollRestoration = "manual"; // this hook owns scrolling
    const pos = new Map<string, number>();
    let current = pageOf();
    let restoring = false; // the page swap itself fires scroll events; don't let them overwrite saved spots
    const onScroll = () => { if (!restoring) pos.set(current, window.scrollY); };
    const on = () => {
      if (!restoring) pos.set(current, window.scrollY); // save on leave: scroll events can arrive late
      const next = pageOf();
      const y = pos.get(next) ?? 0;
      restoring = true;
      current = next;
      set(read());
      // Timers, not animation frames (throttled in background windows). Retry briefly until the
      // page is tall enough to reach the saved spot (a page can need a moment to fill in).
      let tries = 0;
      const attempt = () => {
        const room = document.documentElement.scrollHeight - window.innerHeight;
        if (room >= y || tries++ >= 20) {
          window.scrollTo(0, y);
          setTimeout(() => { restoring = false; }, 50);
        } else setTimeout(attempt, 50);
      };
      window.scrollTo(0, 0);
      setTimeout(attempt, 0);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("hashchange", on);
    return () => { window.removeEventListener("hashchange", on); window.removeEventListener("scroll", onScroll); };
  }, []);
  return r;
}

export const go = (path: string) => { window.location.hash = `#/${path}`; };

/** Query parameters after "?" in the hash, e.g. #/player/123?stat=reb&from=today. */
export const routeQuery = () => new URLSearchParams(window.location.hash.split("?")[1] ?? "");

/** Fold case and accents so "jokic" finds "Jokić" and "doncic" finds "Dončić". */
export const fold = (s: string) => s.normalize("NFD").replace(/\p{Diacritic}/gu, "").toLowerCase();
export const nameMatches = (name: string, q: string) => fold(name).includes(fold(q.trim()));

/** useState that survives leaving the page and coming back (per browser tab). */
export function useSessionState<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, set] = useState<T>(() => {
    try { const s = sessionStorage.getItem(key); return s != null ? (JSON.parse(s) as T) : initial; } catch { return initial; }
  });
  const save = (x: T) => { set(x); try { sessionStorage.setItem(key, JSON.stringify(x)); } catch { /* private mode */ } };
  return [v, save];
}

/** Warm the cache for every page's data so switching tabs is instant. */
export function prefetchAll() {
  ["meta", "today", "clusters", "bets", "models", "performance"].forEach((n) => load(n).catch(() => undefined));
}

/** One short line on why a prop was passed: every rule it failed (first clause of each), the first one first. */
export const shortReason = (d: { reason: string; reasons?: string[] }) => {
  const all = d.reasons?.length ? d.reasons : [d.reason];
  return all.map((r) => r.split(/[;:]/)[0].replace(/\.$/, "").trim()).join(" · ");
};

export const headshot = (id: number) => `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`;

/** Public demo build (GitHub Pages). NBA.com's terms don't allow showing their headshots on
 *  another public site, and sportsbook prices come from a licensed odds API, so this build
 *  draws team-colour jerseys and leaves the odds out. */
export const PUBLIC_DEMO = import.meta.env.VITE_PUBLIC_DEMO === "1";

/** Team colours [body, trim] for the demo jerseys (plain colours only, no logos). */
export const TEAM_COLORS: Record<string, [string, string]> = {
  ATL: ["#C8102E", "#FDB927"], BOS: ["#007A33", "#FFFFFF"], BKN: ["#1A1A1A", "#FFFFFF"], CHA: ["#1D1160", "#00788C"],
  CHI: ["#CE1141", "#1A1A1A"], CLE: ["#860038", "#FDBB30"], DAL: ["#00538C", "#B8C4CA"], DEN: ["#0E2240", "#FEC524"],
  DET: ["#C8102E", "#1D42BA"], GSW: ["#1D428A", "#FFC72C"], HOU: ["#CE1141", "#C4CED4"], IND: ["#002D62", "#FDBB30"],
  LAC: ["#C8102E", "#1D428A"], LAL: ["#552583", "#FDB927"], MEM: ["#5D76A9", "#12173F"], MIA: ["#98002E", "#F9A01B"],
  MIL: ["#00471B", "#EEE1C6"], MIN: ["#0C2340", "#78BE20"], NOP: ["#0C2340", "#C8102E"], NYK: ["#006BB6", "#F58426"],
  OKC: ["#007AC1", "#EF3B24"], ORL: ["#0077C0", "#C4CED4"], PHI: ["#006BB6", "#ED174C"], PHX: ["#1D1160", "#E56020"],
  POR: ["#E03A3E", "#1A1A1A"], SAC: ["#5A2D81", "#63727A"], SAS: ["#1A1A1A", "#C4CED4"], TOR: ["#CE1141", "#1A1A1A"],
  UTA: ["#002B5C", "#F9A01B"], WAS: ["#002B5C", "#E31837"],
};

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
export const ORDINAL = ["var(--o1)", "var(--o2)", "var(--o3)", "var(--o4)"]; // stepped per theme in styles.css
export const tagColor = (ordinal: boolean, i: number) => (ordinal ? ORDINAL[i] : NOMINAL[i]) ?? "var(--muted)";
