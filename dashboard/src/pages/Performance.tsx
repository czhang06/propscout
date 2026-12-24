import { useState, type ReactNode } from "react";
import { Loading, Page } from "../components";
import { STAT_NAME, fmt, useData } from "../lib";
import { CalibrationChart, DAY, TimeChart, day, utc, type Marker, type TimePoint, type TimeSeries } from "../timecharts";
import type { Performance as P, Version, WeekRow } from "../types";

const STATS = ["pts", "pra", "reb", "ast"];
const SOURCE: Record<WeekRow["source"], { label: string; color: string }> = {
  live: { label: "Live", color: "var(--c1)" }, backfill: { label: "Backfill", color: "var(--c2)" },
};
const KIND: Record<Version["kind"], string> = {
  promotion: "New model promoted", refit: "Routine refit", manual: "Changed by hand", initial: "First model",
};
const long = (d: string) => new Date(utc(d)).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const MIN_WEEK = 100; // weeks with fewer player-games (season edges, playoffs) are listed but not drawn: mostly noise
const mid = (week: string) => utc(week) + 3.5 * DAY;

function DataTable({ name, head, rows }: { name: string; head: string[]; rows: ReactNode[][] }) {
  return (
    <details className="datatable">
      <summary>Show the numbers</summary>
      <div className="tablewrap" tabIndex={0} role="region" aria-label={`${name} (scrolls sideways on small screens)`}><table className="t">
        <thead><tr>{head.map((h, i) => <th key={h} scope="col" className={i ? "num" : undefined}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={j ? "num" : undefined}>{c}</td>)}</tr>)}</tbody>
      </table></div>
    </details>
  );
}

/** Versions as markers; several stats refitted on one night become one marker. */
function toMarkers(versions: Version[], domain: [number, number]): Marker[] {
  const by = new Map<string, Version[]>();
  versions.forEach((v) => { const k = `${v.ts.slice(0, 10)}|${v.kind}`; by.set(k, [...(by.get(k) ?? []), v]); });
  return [...by.values()].map((g) => ({
    t: utc(g[0].ts), strong: g[0].kind === "promotion",
    tip: `${day(g[0].ts)}: ${KIND[g[0].kind].toLowerCase()}${g.length > 1 || versions.some((v) => v.stat !== g[0].stat) ? ` (${g.map((v) => STAT_NAME[v.stat]).join(", ")})` : ""}`,
  })).filter((m) => m.t >= domain[0] && m.t <= domain[1]);
}

export default function Performance() {
  const { data, error } = useData<P>("performance");
  const [stat, setStat] = useState("pts");
  const [past, setPast] = useState(false);
  // Right after a release the site can be newer than its data by up to a day.
  if (error?.includes("404")) return <Page title="Performance over time"><div className="empty">This page's data hasn't been published yet. It arrives with the next update.</div></Page>;
  if (!data) return <Loading error={error} />;

  const all = [...data.weekly.map((w) => w.week_start), ...data.bets.weeks.map((w) => w.week_start)].map(utc);
  const span = (ts: number[]): [number, number] => [Math.min(...ts), Math.max(...ts) + 7 * DAY];
  // Seasons start in October. Past seasons appear only as backfill, and only when asked for.
  const newest = new Date(Math.max(...all, 0));
  const seasonStart = Date.UTC(newest.getUTCFullYear() - (newest.getUTCMonth() < 8 ? 1 : 0), 8, 1);
  const hasPast = data.weekly.some((w) => utc(w.week_start) < seasonStart);
  const weeks = data.weekly.filter((w) => w.stat === stat && (past || utc(w.week_start) >= seasonStart))
    .sort((a, b) => utc(a.week_start) - utc(b.week_start));
  const sources = (["backfill", "live"] as const).filter((s) => weeks.some((w) => w.source === s));
  const domain = all.length ? span(weeks.length ? weeks.map((w) => utc(w.week_start)) : all) : ([0, 7 * DAY] as [number, number]);
  const betDomain = data.bets.weeks.length ? span(data.bets.weeks.map((w) => utc(w.week_start))) : domain;
  const versions = data.versions.filter((v) => v.stat === stat);
  const markers = toMarkers(versions, domain);
  const promoted = data.versions.filter((v) => v.kind === "promotion").length;
  const nLive = new Set(data.weekly.filter((w) => w.source === "live").map((w) => w.week_start)).size;

  const weekly = (m: "nll" | "coverage80", f: (v: number) => string): TimeSeries[] => sources.map((s) => ({
    key: s, color: SOURCE[s].color, dashed: s === "backfill",
    points: weeks.filter((w) => w.source === s && w[m] != null && w[`n_${m}`]! >= MIN_WEEK).map((w): TimePoint => ({
      t: mid(w.week_start), y: w[m]!, hollow: w.partial || s === "backfill",
      tip: <><b>{f(w[m]!)}</b> <span className="muted">{SOURCE[s].label.toLowerCase()}</span>
        <div className="muted">week of {long(w.week_start)}{w.partial ? " (still in progress)" : ""} · {w[`n_${m}`]} player-games</div></>,
    })),
  }));
  const liveWeeks = new Set(weeks.filter((w) => w.source === "live").map((w) => w.week_start));
  const band = weeks.filter((w) => (w.n_coverage80 ?? 0) >= MIN_WEEK && (w.source === "live" || !liveWeeks.has(w.week_start))).map((w) => {
    const half = 1.96 * Math.sqrt((data.target_coverage * (1 - data.target_coverage)) / w.n_coverage80!);
    return { t: mid(w.week_start), lo: data.target_coverage - half, hi: data.target_coverage + half };
  });
  const thin = weeks.some((w) => (w.n_coverage80 ?? 0) < MIN_WEEK);
  const cal = data.calibration.find((c) => c.stat === stat);
  const calSeries = cal ? (["model", "market"] as const).map((k) => ({
    key: k, label: k === "model" ? "Model" : "Market", color: k === "model" ? "var(--c1)" : "var(--c2)", square: k === "market",
    points: cal.bins[k].filter((b) => b.drawn).map((b) => ({ x: b.mean_pred, y: b.observed, lo: b.lo, hi: b.hi, n: b.n })),
  })) : [];
  const verdict = cal && (cal.delta_lo == null || cal.delta_hi == null ? "Too few game days to compare them yet."
    : cal.delta_lo > 0 ? "The market's probabilities are better, and the gap is larger than chance would explain."
    : cal.delta_hi < 0 ? "The model's probabilities scored better over this period." : "The difference is within chance.");
  // Pooled over the live weeks shown, weighted by player-games.
  const live = weeks.filter((w) => w.source === "live" && w.n_coverage80);
  const nCov = live.reduce((a, w) => a + w.n_coverage80!, 0);
  const cov = nCov ? live.reduce((a, w) => a + w.coverage80! * w.n_coverage80!, 0) / nCov : null;
  const { bets } = data;
  const nBets = bets.days.reduce((a, d) => a + d.bets, 0), units = bets.days.at(-1)?.units;
  const partialBets = (week: string) => data.last_game != null && utc(week) + 6 * DAY > utc(data.last_game);

  const Key = (
    <div className="legend small">
      {sources.map((s) => <span key={s}><svg width="22" height="10" aria-hidden="true"><line x1="0" x2="22" y1="5" y2="5" stroke={SOURCE[s].color} strokeWidth="2" strokeDasharray={s === "backfill" && !past ? "5 4" : undefined} /></svg>{" "}
        {s === "live" ? "Live: forecasts made before the games" : "Backfill: the same setup re-run on past weeks, trained only on earlier games"}</span>)}
      <span><svg width="10" height="12" aria-hidden="true"><line x1="5" x2="5" y1="2" y2="12" stroke="var(--ink-2)" strokeWidth="1.5" /></svg> Routine refit or a manual change</span>
      <span><svg width="12" height="12" aria-hidden="true"><path d="M1,0h10l-5,8z" fill="var(--ink)" /><line x1="6" x2="6" y1="0" y2="12" stroke="var(--ink)" strokeWidth="1.5" /></svg> New model promoted{promoted ? "" : " (none so far)"}</span>
    </div>
  );

  return (
    <Page title="Performance over time"
          lede={<>How the forecasts and the paper bets have held up, week by week, through {data.last_game ? day(data.last_game) : "today"}. The page
            is rebuilt after each agent run and each nightly update.</>}>
      {nLive > 0 && nLive < 10 && (
        <div className="notice"><b>Short history.</b> There {nLive === 1 ? "is 1 week" : `are ${nLive} weeks`} of live results so far, so week-to-week moves say little about a trend.</div>
      )}
      <div className="chips" style={{ marginBottom: 16 }} role="group" aria-label="Stat">
        {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} aria-pressed={stat === s} onClick={() => setStat(s)}>{STAT_NAME[s]}</button>)}
        {hasPast && <button className={`chip ${past ? "on" : ""}`} aria-pressed={past} onClick={() => setPast(!past)}>Include past seasons</button>}
      </div>
      {Key}
      <div className="grid g2">
        <div className="card">
          <h2>Forecast error (NLL)</h2>
          <p className="takeaway">How surprised the forecast was by each result, on average.</p>
          <TimeChart label={`${STAT_NAME[stat]} forecast error by week`} series={weekly("nll", (v) => v.toFixed(3))} domain={domain} markers={markers}
                     yFormat={(v) => v.toFixed(2)} yLabel="NLL, lower is better" minSpan={0.3} />
          <div className="muted small">Negative log-likelihood. It also depends on who played that week, and levels can't be compared between stats. Scored on players projected for 20+ minutes who played.</div>
        </div>
        <div className="card">
          <h2>80% range hit rate</h2>
          <p className="takeaway">{cov != null ? <>{STAT_NAME[stat]} landed inside the model's 80% range <b>{fmt.pct(cov)}</b> of the time over the live weeks.</> : "No live weeks yet."}</p>
          <TimeChart label={`${STAT_NAME[stat]} 80% interval coverage by week`} series={weekly("coverage80", (v) => fmt.pct(v))} domain={domain} markers={markers}
                     yFormat={(v) => `${Math.round(v * 100)}%`} yLabel="results inside the range" band={band}
                     refLine={{ y: data.target_coverage, label: "80% target" }} minSpan={0.16} />
          <div className="muted small">Shaded: where about 19 in 20 weeks would land by luck alone if the ranges were right.{thin && ` Weeks with under ${MIN_WEEK} player-games are only in the table.`}</div>
        </div>
      </div>
      <DataTable name="Weekly forecast metrics" head={["Week of", "Source", "NLL", "In 80% range", "Average miss", "Player-games"]}
        rows={[...weeks].reverse().map((w) => [`${long(w.week_start)}${w.partial ? " (in progress)" : ""}`, SOURCE[w.source].label, fmt.n(w.nll, 3), fmt.pct(w.coverage80), fmt.n(w.mae, 2), w.n_nll ?? w.n_mae ?? "-"])} />

      <div className="card section">
        <h2>When it says 60%, does it happen 60% of the time?</h2>
        {cal ? <>
          <p className="takeaway">{verdict}</p>
          <div className="legend small">
            <span><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill="var(--c1)" /></svg> Model</span>
            <span><svg width="12" height="12" aria-hidden="true"><rect x="1" y="1" width="10" height="10" fill="var(--c2)" /></svg> Betting market, margin removed</span>
          </div>
          <CalibrationChart label={`${STAT_NAME[stat]} calibration of the chance of going over`} series={calSeries} />
          <div className="muted small">
            {cal.n.toLocaleString()} settled {STAT_NAME[stat].toLowerCase()} props at real lines, {day(cal.first)} to {day(cal.last)}. Bars are 95% intervals. Groups with fewer than {data.min_bin} props are only in the table.
            {" "}Log loss (lower is better): model {cal.logloss_model.toFixed(4)}, market {cal.logloss_market.toFixed(4)}.
          </div>
          <DataTable name="Calibration" head={["Forecast", "Average predicted", "Went over", "95% interval", "Props"]}
            rows={(["model", "market"] as const).flatMap((k) => cal.bins[k].map((b) => [
              `${k === "model" ? "Model" : "Market"} ${Math.round(b.bin_lo * 100)}–${Math.round(b.bin_lo * 100) + 5}%`, fmt.pct(b.mean_pred), fmt.pct(b.observed),
              b.lo != null && b.hi != null ? `${fmt.pct(b.lo, 0)} to ${fmt.pct(b.hi, 0)}` : "-", b.n]))} />
        </> : <div className="empty">No settled {STAT_NAME[stat].toLowerCase()} props yet.</div>}
      </div>

      <div className="card section">
        <h2>Model changes ({STAT_NAME[stat].toLowerCase()})</h2>
        <p className="muted small" style={{ marginTop: 0 }}>Each week, challengers are compared with the current model. One is promoted only if it is clearly better; otherwise the same model is refitted on newer games.
          {" "}{promoted ? `${promoted} promoted so far, across all stats.` : "No challenger has been promoted so far, for any stat."}</p>
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Model changes (scrolls sideways on small screens)"><table className="t">
          <thead><tr><th scope="col">Date</th><th scope="col">What happened</th><th scope="col">Trained on games through</th></tr></thead>
          <tbody>{[...versions].reverse().map((v) => <tr key={v.version} title={v.version}><td>{day(v.ts)}</td><td>{KIND[v.kind]}</td><td>{day(v.trained_through)}</td></tr>)}</tbody>
        </table></div>
      </div>

      <div className="card section">
        <h2>Paper bets: running total (all stats)</h2>
        {bets.days.length ? <>
          <p className="takeaway"><b>{fmt.signed(units)} units</b> after {nBets} settled bets. That is too few to judge returns.</p>
          <TimeChart label="Cumulative paper-bet units" domain={betDomain} markers={toMarkers(data.versions, betDomain)} yFormat={(v) => `${v}`} yLabel="units won or lost"
            refLine={{ y: 0, label: "" }}
            series={[{ key: "units", color: "var(--c1)", dots: false, step: true, points: [
              { t: utc(bets.days[0].game_date), y: 0, tip: <b>Start</b> },
              ...bets.days.map((d): TimePoint => ({ t: utc(d.game_date) + DAY, y: d.units,
                tip: <><b>{fmt.signed(d.units)} units</b><div className="muted">after {day(d.game_date)} · {fmt.signed(d.pnl)} on {d.bets} {d.bets === 1 ? "bet" : "bets"}</div></> })),
            ] }]} />
          <div className="muted small">Virtual units (the bankroll began at 1,000), all policies together. {bets.open} open. No real money.</div>
        </> : <div className="empty">No settled paper bets yet.</div>}
      </div>
      {bets.weeks.length > 0 && <>
        <div className="grid g2" style={{ marginTop: 16 }}>
          <div className="card">
            <h2>Bets settled per week</h2>
            <TimeChart label="Paper bets settled per week" domain={betDomain} yFormat={(v) => `${v}`} yLabel="bets"
              bars={bets.weeks.map((w) => ({ t: mid(w.week_start), y: w.bets,
                tip: <><b>{w.bets} bets</b><div className="muted">week of {day(w.week_start)}{partialBets(w.week_start) ? " (in progress)" : ""} · {w.won} won, {w.lost} lost</div></> }))} />
          </div>
          <div className="card">
            <h2>Closing-line value (CLV)</h2>
            <TimeChart label="Average closing-line value by week" domain={betDomain} yFormat={(v) => `${(v * 100).toFixed(0)}%`} yLabel="percentage points" refLine={{ y: 0, label: "" }}
              series={[{ key: "clv", color: "var(--c1)", points: bets.weeks.filter((w) => w.clv != null).map((w) => ({ t: mid(w.week_start), y: w.clv!, hollow: partialBets(w.week_start),
                tip: <><b>{fmt.signedPct(w.clv)}</b><div className="muted">week of {day(w.week_start)} · {w.n_clv} of {w.bets} bets</div></> })) }]} />
            <div className="muted small">Above zero: the market moved toward our side before tip-off. {bets.clv?.mean != null && <>Overall {fmt.signedPct(bets.clv.mean)}
              {bets.clv.lo != null && <> (95% interval {fmt.signedPct(bets.clv.lo)} to {fmt.signedPct(bets.clv.hi)})</>}, measured on {bets.clv.n} of {bets.clv.n_settled} settled bets. The rest have no comparable closing price, so the average may not speak for them.</>}</div>
          </div>
        </div>
        <DataTable name="Paper bets by week" head={["Week of", "Bets", "Won–lost", "Units", "Running total", "CLV", "Bets with CLV"]}
          rows={bets.weeks.map((w) => [`${day(w.week_start)}${partialBets(w.week_start) ? " (in progress)" : ""}`, w.bets, `${w.won}–${w.lost}`, fmt.signed(w.pnl), fmt.signed(w.units), fmt.signedPct(w.clv), w.n_clv])} />
      </>}
    </Page>
  );
}
