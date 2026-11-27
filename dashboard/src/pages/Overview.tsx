import { Loading, Page, Tile } from "../components";
import { STAT_NAME, fmt, useData } from "../lib";
import type { Bets, Meta, Models, Today } from "../types";

const RUN_KIND: Record<string, string> = {
  pick: "Pick run", dry: "Practice run", manual: "Manual run",
};
const RUN_NOTE: Record<string, string> = {
  pick: "Runs automatically about an hour before each game, once the injury report is out. Bets placed here count.",
  dry: "A test run: it goes through every step but its bets don't touch the bankroll.",
  manual: "Started by hand.",
};
/** One short line on why a prop was passed: every rule it failed (first clause of each), the first one first. */
const shortReason = (d: { reason: string; reasons?: string[] }) => {
  const all = d.reasons?.length ? d.reasons : [d.reason];
  return all.map((r) => r.split(/[;:]/)[0].replace(/\.$/, "").trim()).join(" · ");
};
const slateDay = (s: string) => new Date(s.slice(0, 10) + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });

/** The agent's most recent check of the slate, in plain words. */
function LatestRun({ today }: { today: Today | null | undefined }) {
  const run = today?.run;
  if (!run) return <><h2>Agent's latest check</h2><div className="muted">The agent hasn't run yet.</div></>;
  const ds = today?.decisions ?? [];
  // Why it passed: the most common reason among the props it didn't bet.
  const reasons = new Map<string, number>();
  ds.filter((d) => d.decision === "pass").forEach((d) => reasons.set(d.reason, (reasons.get(d.reason) ?? 0) + 1));
  const top = [...reasons.entries()].sort((a, b) => b[1] - a[1])[0];
  const biggest = [...ds].sort((a, b) => b.edge - a.edge).slice(0, 5);
  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 12 }}>
        <h2 style={{ margin: 0 }}>Agent's latest check</h2>
        <a className="muted small" href="#/today">All decisions →</a>
      </div>
      <div className="explain" style={{ marginTop: 6 }}>
        <strong>{RUN_KIND[run.run_type] ?? "Run"}</strong> for games on {slateDay(run.slate_date)}, checked {fmt.time(run.started_at).replace(/\.$/, "")}.{" "}
        <span className="muted">{RUN_NOTE[run.run_type] ?? ""}</span>
      </div>
      <div className="grid g3 runstats" style={{ marginTop: 14 }}>
        <div><div style={{ fontSize: 20 }}>{run.n_games}</div><div className="muted small">games on the slate</div></div>
        <div><div style={{ fontSize: 20 }}>{ds.length || run.n_predictions}</div><div className="muted small">props the model priced</div></div>
        <div><div style={{ fontSize: 20 }}>{run.n_bets}</div><div className="muted small">paper bets placed</div></div>
      </div>
      {run.n_bets === 0 && top && (
        <div className="notice" style={{ marginTop: 14 }}>
          <strong>Why no bets:</strong> {top[1]} of {ds.length} props were passed because: {top[0].replace(/\.$/, "").toLowerCase()}.
        </div>
      )}
      {biggest.length > 0 && (
        <>
          <div className="explain" style={{ marginTop: 16 }}>Where the model disagrees most with the market:</div>
          <ul className="disagree-list">
            {biggest.map((d, i) => (
              <li key={i} onClick={() => (window.location.hash = `#/player/${d.player_id}?stat=${d.stat}&from=overview`)}>
                <div><b>{d.player_name}</b> <span className="muted">· {d.side === "over" ? "Over" : "Under"} {d.line} {STAT_NAME[d.stat]?.toLowerCase()}</span></div>
                <div className="small">Model expects {fmt.n(d.model_mean)} · chance {fmt.pct(d.market_p, 0)} market → {fmt.pct(d.model_p, 0)} model</div>
                <div className="small muted">{d.decision === "bet" ? "Bet" : `Pass: ${shortReason(d)}`}</div>
              </li>
            ))}
          </ul>
          <div className="tablewrap disagree-table" tabIndex={0} role="region" aria-label="Biggest disagreements table"><table className="t" style={{ marginTop: 6 }}>
            <thead><tr><th>Player</th><th>Prop</th><th className="num">Model expects</th><th className="num">Chance: market → model</th><th>Decision</th></tr></thead>
            <tbody>
              {biggest.map((d, i) => (
                <tr key={i} className="link" onClick={() => (window.location.hash = `#/player/${d.player_id}?stat=${d.stat}&from=overview`)}>
                  <td>{d.player_name}</td>
                  <td>{d.side === "over" ? "Over" : "Under"} {d.line} {STAT_NAME[d.stat]?.toLowerCase()}</td>
                  <td className="num">{fmt.n(d.model_mean)}</td>
                  <td className="num">{fmt.pct(d.market_p, 0)} → {fmt.pct(d.model_p, 0)}</td>
                  <td className={d.decision === "bet" ? "" : "muted"}>{d.decision === "bet" ? "Bet" : "Pass"}
                    <span className="reason-sub">{shortReason(d)}</span></td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <div className="muted small" style={{ marginTop: 8 }}>
            Very large gaps usually mean the model is missing news (often injuries), which is why bets need an injury report and an edge under 15%.
          </div>
        </>
      )}
    </>
  );
}

export default function Overview() {
  const meta = useData<Meta>("meta").data;
  const bets = useData<Bets>("bets").data;
  const models = useData<Models>("models").data;
  const today = useData<Today>("today").data;
  if (!meta) return <Loading />;
  const s = bets?.summary;
  const rows = models?.main?.results ?? [];
  const lgbm = (stat: string) => rows.find((r) => r.model === "lgbm_nb" && r.stat === stat && r.metric === "delta_nll");
  const wins = ["pts", "pra", "reb", "ast", "fg3m", "stl", "blk"].filter((st) => (lgbm(st)?.ci_hi ?? 1) < 0).length;

  return (
    <Page title="PropScout"
          lede={<>An NBA player-prop model that predicts full stat distributions, compares them with the no-vig market line, and
            tests itself with paper bets: simulated stakes on a virtual bankroll, scored against real closing lines.</>}>
      <div className="grid g4">
        <Tile label="Virtual bankroll" value={`${Math.round(meta.bankroll).toLocaleString()} u`}
              sub={meta.open_exposure ? `${fmt.n(meta.open_exposure)} u in open bets` : "start: 1,000 units"} />
        <Tile label="Settled paper bets" value={s?.bets ?? 0}
              sub={<>
                {/* Goal-gradient: how close the record is to telling anything about returns */}
                <div className="goal" role="progressbar" aria-label="Settled bets toward the 300 needed to judge returns" aria-valuemin={0} aria-valuemax={300} aria-valuenow={s?.bets ?? 0}>
                  <span style={{ width: `${Math.min(100, ((s?.bets ?? 0) / 300) * 100)}%` }} />
                </div>
                {s?.roi != null ? `ROI ${fmt.signedPct(s.roi)} · ` : ""}{Math.max(0, 300 - (s?.bets ?? 0))} more until returns mean much
              </>} />
        <Tile label="Beat the closing line" value={s?.avg_clv_p != null ? fmt.signedPct(s.avg_clv_p) : "-"}
              sub="how far the market moved toward our side after we bet (the best early sign of a real edge)" />
        <Tile label="Beats a simple average" value={`${wins} of 7`} sub="stats where the model clearly predicts better than each player's recent average" />
      </div>

      <div className="card section">
        <LatestRun today={today} />
      </div>

      <div className="section">
        <div className="card">
          <h2>How it works</h2>
          <ol className="explain" style={{ paddingLeft: 18, margin: 0, lineHeight: 1.8 }}>
            <li>Ingest box scores, schedules, official injury reports and prop lines every 10 minutes.</li>
            <li>Build 240 features as of 60 minutes before tip-off; leakage tests rebuild past dates to prove it.</li>
            <li>Predict each stat as a full distribution (LightGBM mean + variance → negative binomial).</li>
            <li>Bet on paper only when the model beats the no-vig market by 4–15% with an injury report in force.</li>
            <li>Claude explains each bet using only numbers the code computed; a checker rejects anything else.</li>
            <li>Nightly: settle bets and measure closing-line value. Weekly: retrain; a challenger replaces the champion only if clearly better.</li>
          </ol>
        </div>
      </div>
      <div className="muted small section">
        Data: {meta.player_games.toLocaleString()} player-games · {meta.games_in_db.toLocaleString()} games · season {meta.season} ·
        exported {fmt.time(meta.generated_at).replace(/\.$/, "")}. Paper bets only; nothing here is a wager or advice.
      </div>
    </Page>
  );
}
