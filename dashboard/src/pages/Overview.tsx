import { Loading, Page, Tile } from "../components";
import { STAT_NAME, fmt, useData } from "../lib";
import type { Bets, Meta, Models, Today } from "../types";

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
        <Tile label="Virtual bankroll" value={`${fmt.n(meta.bankroll, 0)} u`}
              sub={meta.open_exposure ? `${fmt.n(meta.open_exposure)} u in open bets` : "start: 1,000 units"} />
        <Tile label="Settled paper bets" value={s?.bets ?? 0}
              sub={s?.roi != null ? `ROI ${fmt.signedPct(s.roi)}` : "first results after the next slate"} />
        <Tile label="Closing-line value" value={s?.avg_clv_p != null ? fmt.signedPct(s.avg_clv_p) : "-"}
              sub="avg move of the market toward our side" />
        <Tile label="Beats the baseline" value={`${wins} / 7`} sub="stats where LightGBM is clearly better (95% CI)" />
      </div>

      <div className="grid g2 section">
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
        <div className="card">
          <h2>Latest run</h2>
          {today?.run ? (
            <>
              <div className="muted small">{today.run.run_id} · {fmt.time(today.run.started_at)}</div>
              <div className="grid g3" style={{ marginTop: 14 }}>
                <div><div className="muted small">Games</div><div style={{ fontSize: 20 }}>{today.run.n_games}</div></div>
                <div><div className="muted small">Lines priced</div><div style={{ fontSize: 20 }}>{today.run.n_predictions}</div></div>
                <div><div className="muted small">Paper bets</div><div style={{ fontSize: 20 }}>{today.run.n_bets}</div></div>
              </div>
              <div className="explain">Biggest disagreements with the market:</div>
              <table className="t" style={{ marginTop: 6 }}><tbody>
                {today.leans.slice(0, 5).map((l, i) => (
                  <tr key={i} className="link" onClick={() => (window.location.hash = `#/player/${l.player_id}`)}>
                    <td>{l.player_name}</td><td className="muted">{STAT_NAME[l.stat]} {l.line}</td>
                    <td className="num">{fmt.n(l.model_mean)}</td><td className="num">{fmt.signedPct(l.edge_over, 0)}</td>
                  </tr>
                ))}
              </tbody></table>
            </>
          ) : <div className="muted">No agent run yet.</div>}
        </div>
      </div>
      <div className="muted small section">
        Data: {meta.player_games.toLocaleString()} player-games · {meta.games_in_db.toLocaleString()} games · season {meta.season} ·
        exported {fmt.time(meta.generated_at)}. Paper bets only; nothing here is a wager or advice.
      </div>
    </Page>
  );
}
