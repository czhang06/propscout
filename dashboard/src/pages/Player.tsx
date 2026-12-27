import { useState } from "react";
import { LineChart } from "../charts";
import { Headshot, Loading, Status, Tile } from "../components";
import { PUBLIC_DEMO, STAT_NAME, fmt, go, routeQuery, tagColor, useData } from "../lib";
import type { Player as P } from "../types";

const STATS = ["pts", "reb", "ast", "pra"] as const;
const AXIS_ORDINAL: Record<string, boolean> = { scoring: false, playmaking: false, rebounding: true };
const FAMILY = ["var(--c1)", "var(--c2)", "var(--c3)"];
const BACK_TO: Record<string, string> = { today: "today's decisions", overview: "overview", bets: "paper bets" };
const AXIS_NAME: Record<string, string> = { archetype: "Archetype", scoring: "Scoring", playmaking: "Playmaking", rebounding: "Rebounding" };

export default function Player({ id }: { id: string }) {
  const { data: p, error } = useData<P>(`players/${id}`);
  // Opened from a prop: start on that prop's stat.
  const [stat, setStat] = useState<(typeof STATS)[number]>(() => {
    const s = routeQuery().get("stat");
    return (STATS as readonly string[]).includes(s ?? "") ? (s as (typeof STATS)[number]) : "pts";
  });
  const from = routeQuery().get("from");
  if (error?.includes("404")) return (
    <div>
      <a className="muted small" href={from ? `#/${from}` : "#/players"}>← Back to {BACK_TO[from ?? ""] ?? "player roles"}</a>
      <div className="empty">No page for this player yet. Pages need 150 minutes played this season.</div>
    </div>
  );
  if (!p) return <Loading error={error} />;
  const games = p.games;
  const bars = games.map((g, i) => ({ x: i, y: g[stat] }));
  const trend = games.map((g, i) => ({ x: i, y: (g[`${stat}_ewm12` as keyof typeof g] as number) ?? NaN })).filter((d) => Number.isFinite(d.y));
  const latestLine = p.predictions.filter((r) => r.stat === stat).slice(-1)[0];

  return (
    <div>
      <a className="muted small" href={from ? `#/${from}` : "#/players"}
         onClick={(e) => { if (window.history.length > 1) { e.preventDefault(); window.history.back(); } }}>
        ← Back to {BACK_TO[from ?? ""] ?? "player roles"}
      </a>
      <div className="phead">
        <Headshot id={p.id} name={p.name} team={p.team} w={190} h={138} />
        <div className="pname">
          <h1 style={{ marginBottom: 4 }}>{p.name}</h1>
          <div className="muted">{p.team} · {p.season} · {p.gp} games</div>
        </div>
          <div className="chips rolechips">
            {Object.entries(p.roles).sort(([a], [b]) => (a === "archetype" ? -1 : b === "archetype" ? 1 : 0)).map(([axis, r]) => (
              <span key={axis} className={`chip ${axis === "archetype" ? "on" : ""}`} style={{ cursor: "default" }}
                    title={`${AXIS_NAME[axis] ?? axis}: ${fmt.pct(r.conf, 0)} confidence`}>
                <span className="chipcap">{AXIS_NAME[axis] ?? axis}</span>
                <span><span className="swatch" style={{ background: r.family_id != null ? FAMILY[r.family_id] : tagColor(AXIS_ORDINAL[axis], r.tag) }} />
                {r.name}</span>
              </span>
            ))}
          </div>
      </div>

      <div className="grid g4">
        {STATS.map((s) => (
          <Tile key={s} label={STAT_NAME[s]} value={fmt.n(p.season_avg[s])}
                sub={<>last 10: {fmt.n(p.last10_avg[s])} ({fmt.signed((p.last10_avg[s] ?? 0) - (p.season_avg[s] ?? 0))})</>} />
        ))}
      </div>

      <div className="card section">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <h2 style={{ margin: 0 }}>Game by game</h2>
          <div className="chips">
            {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} aria-pressed={stat === s} onClick={() => setStat(s)}>{STAT_NAME[s]}</button>)}
          </div>
        </div>
        <LineChart bars={bars} points={trend} refLine={latestLine?.line} height={240}
                   name={`${STAT_NAME[stat]} by game`} xTicks={games.map((g) => fmt.date(g.game_date))}
                   labels={games.map((g) => `${fmt.date(g.game_date)} ${g.is_home ? "vs" : "@"} ${g.opp_abbr}`)} />
        <div className="muted small">Bars: each game. Line: the weighted recent average the model starts from.
          {latestLine && <> Dashed: latest prop line ({latestLine.line}).</>}</div>
      </div>

      <div className="grid g2 section">
        <div className="card">
          <h2>Most similar players</h2>
          {p.roles.archetype?.similar?.length ? (
            <div className="members">
              {p.roles.archetype.similar.map((c) => (
                <button key={c.id} className="member" onClick={() => go(`player/${c.id}`)}>
                  <span className="av"><Headshot id={c.id} name={c.name} team={c.team} w={34} h={34} /></span>
                  <span className="mn">{c.name} <span className="muted small">{c.team}</span></span>
                  <span className="muted tiny">{fmt.n(c.pts)} / {fmt.n(c.reb)} / {fmt.n(c.ast)}</span>
                </button>
              ))}
            </div>
          ) : <div className="muted">Not enough minutes yet.</div>}
          <div className="muted small" style={{ marginTop: 8 }}>Closest this season across all 15 archetype stats. Per game: pts / reb / ast.</div>
        </div>
        <div className="card">
          <h2>Model vs the line</h2>
          {p.predictions.length ? (
            <div className="tablewrap" tabIndex={0} role="region" aria-label="Table (scrolls sideways on small screens)"><table className="t">
              <thead><tr><th>Date</th><th>Stat</th><th className="num">Line</th><th className="num">Model</th><th className="num">P(over)</th><th className="num">Market</th></tr></thead>
              <tbody>{p.predictions.slice(-8).reverse().map((r, i) => (
                <tr key={i}><td>{fmt.date(r.slate_date)}</td><td>{STAT_NAME[r.stat]}</td><td className="num">{r.line}</td>
                  <td className="num">{fmt.n(r.model_mean)}</td><td className="num">{fmt.pct(r.p_over_model, 0)}</td>
                  <td className="num">{fmt.pct(r.p_over_fair, 0)}</td></tr>
              ))}</tbody>
            </table></div>
          ) : <div className="muted">No logged prop lines for this player yet.</div>}
        </div>
      </div>

      {p.bets.length > 0 && (
        <div className="card section">
          <h2>Paper bets</h2>
          {p.bets.map((b, i) => (
            <div key={i} style={{ padding: "10px 0", borderTop: i ? "1px solid var(--line)" : undefined }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>{b.side} {b.line} {STAT_NAME[b.stat]} {!PUBLIC_DEMO && <span className="muted">({fmt.odds(b.odds_american)})</span>}{b.dry_run && <span className="pill" style={{ marginLeft: 8 }}>dry run</span>}</span>
                <Status s={b.status} />
              </div>
              {b.explanation && <div className="explain">{b.explanation}</div>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
