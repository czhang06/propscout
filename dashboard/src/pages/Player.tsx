import { useState } from "react";
import { LineChart } from "../charts";
import { Headshot, Loading, Status, Tile } from "../components";
import { STAT_NAME, fmt, go, tagColor, useData } from "../lib";
import type { Player as P } from "../types";

const STATS = ["pts", "reb", "ast", "pra"] as const;
const AXIS_ORDINAL: Record<string, boolean> = { scoring: false, playmaking: false, rebounding: true };

export default function Player({ id }: { id: string }) {
  const { data: p, error } = useData<P>(`players/${id}`);
  const [stat, setStat] = useState<(typeof STATS)[number]>("pts");
  if (!p) return <Loading error={error} />;
  const games = p.games;
  const bars = games.map((g, i) => ({ x: i, y: g[stat] }));
  const trend = games.map((g, i) => ({ x: i, y: (g[`${stat}_ewm12` as keyof typeof g] as number) ?? NaN })).filter((d) => Number.isFinite(d.y));
  const latestLine = p.predictions.filter((r) => r.stat === stat).slice(-1)[0];

  return (
    <div>
      <a className="muted small" href="#/players">← Player roles</a>
      <div style={{ display: "flex", gap: 24, alignItems: "flex-end", margin: "14px 0 28px" }}>
        <Headshot id={p.id} name={p.name} w={190} h={138} />
        <div>
          <h1 style={{ marginBottom: 4 }}>{p.name}</h1>
          <div className="muted">{p.team} · {p.season} · {p.gp} games</div>
          <div className="chips" style={{ marginTop: 14 }}>
            {Object.entries(p.roles).map(([axis, r]) => (
              <span key={axis} className="chip" style={{ cursor: "default" }} title={`${axis}: ${fmt.pct(r.conf, 0)} confidence`}>
                <span className="swatch" style={{ background: tagColor(AXIS_ORDINAL[axis], r.tag) }} />{r.name}
              </span>
            ))}
          </div>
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
            {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} onClick={() => setStat(s)}>{STAT_NAME[s]}</button>)}
          </div>
        </div>
        <LineChart bars={bars} points={trend} refLine={latestLine?.line} height={240} />
        <div className="muted small">Bars: each game. Line: the weighted recent average the model starts from.
          {latestLine && <> Dashed: latest prop line ({latestLine.line}).</>}</div>
      </div>

      <div className="grid g2 section">
        <div className="card">
          <h2>Similar players</h2>
          {p.comparables.length ? (
            <table className="t"><tbody>
              {p.comparables.map((c) => (
                <tr key={c.comp_id} className="link" onClick={() => go(`player/${c.comp_id}`)}>
                  <td>{c.name}</td><td className="num muted">{fmt.n(c.dist, 2)}</td>
                </tr>
              ))}
            </tbody></table>
          ) : <div className="muted">Not enough minutes yet.</div>}
          <div className="muted small" style={{ marginTop: 8 }}>Nearest by role profile; distance in standard deviations.</div>
        </div>
        <div className="card">
          <h2>Model vs the line</h2>
          {p.predictions.length ? (
            <table className="t">
              <thead><tr><th>Date</th><th>Stat</th><th className="num">Line</th><th className="num">Model</th><th className="num">P(over)</th><th className="num">Market</th></tr></thead>
              <tbody>{p.predictions.slice(-8).reverse().map((r, i) => (
                <tr key={i}><td>{fmt.date(r.slate_date)}</td><td>{STAT_NAME[r.stat]}</td><td className="num">{r.line}</td>
                  <td className="num">{fmt.n(r.model_mean)}</td><td className="num">{fmt.pct(r.p_over_model, 0)}</td>
                  <td className="num">{fmt.pct(r.p_over_fair, 0)}</td></tr>
              ))}</tbody>
            </table>
          ) : <div className="muted">No logged prop lines for this player yet.</div>}
        </div>
      </div>

      {p.bets.length > 0 && (
        <div className="card section">
          <h2>Paper bets</h2>
          {p.bets.map((b, i) => (
            <div key={i} style={{ padding: "10px 0", borderTop: i ? "1px solid var(--line)" : undefined }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>{b.side} {b.line} {STAT_NAME[b.stat]} <span className="muted">({fmt.odds(b.odds_american)})</span>{b.dry_run && <span className="pill" style={{ marginLeft: 8 }}>dry run</span>}</span>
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
