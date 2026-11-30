import { useState } from "react";
import { Equity } from "../charts";
import { Loading, Page, Status, Tile } from "../components";
import { PUBLIC_DEMO, STAT_NAME, fmt, go, useData } from "../lib";
import type { Bets as B } from "../types";

export default function Bets() {
  const { data, error } = useData<B>("bets");
  const [dry, setDry] = useState(false);
  if (!data) return <Loading error={error} />;
  const s = dry ? data.summary_dry : data.summary;
  const rows = data.bets.filter((b) => b.dry_run === dry);
  return (
    <Page title="Paper bets"
          lede="Simulated stakes on a virtual bankroll, placed at real logged prices and settled from box scores. Closing-line value
            (did the market move toward our side before tip-off?) is the most reliable early sign of a real edge.">
      <div className="chips" style={{ marginBottom: 16 }}>
        <button className={`chip ${!dry ? "on" : ""}`} onClick={() => setDry(false)}>Bankroll bets</button>
        <button className={`chip ${dry ? "on" : ""}`} onClick={() => setDry(true)}>Practice runs</button>
      </div>
      <div className="grid g4">
        <Tile label="Settled" value={s.bets ?? 0} sub={s.won != null ? `${s.won} won · ${s.lost} lost` : "none yet"} />
        <Tile label="Profit" value={s.pnl != null ? `${fmt.signed(s.pnl)} u` : "-"} sub={s.roi != null ? `ROI ${fmt.signedPct(s.roi)}` : undefined} />
        <Tile label="Avg CLV" value={s.avg_clv_p != null ? fmt.signedPct(s.avg_clv_p) : "-"} sub="no-vig prob. at close minus at bet" />
        <Tile label="Beat the close" value={s.beat_close_rate != null ? fmt.pct(s.beat_close_rate, 0) : "-"} sub="share of bets whose line moved our way" />
      </div>
      {!dry && (
        <div className="card section">
          <h2>Bankroll</h2>
          <Equity points={data.ledger.map((l, i) => ({ x: i, y: l.balance }))} />
        </div>
      )}
      <div className="card section">
        <h2>{dry ? "Practice-run bets" : "All bets"}</h2>
        {rows.some((b) => b.policy_version && b.policy_version !== data.current_policy) && (
          <div className="muted small" style={{ margin: "-6px 0 10px" }}>
            Greyed rows were placed under an older betting policy (before the injury-report fix and the 15% edge cap).
            The agent would not place them today.
          </div>
        )}
        {rows.length ? (
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Table (scrolls sideways on small screens)"><table className="t">
            <thead><tr><th>Placed</th><th>Player</th><th>Bet</th>{!PUBLIC_DEMO && <th className="num">Odds</th>}<th className="num">Edge</th>
              <th className="num">Stake</th><th>Policy</th><th>Status</th><th className="num">Result</th><th className="num">P&amp;L</th></tr></thead>
            <tbody>{rows.map((b) => (
              <tr key={b.bet_id} className={`link ${b.policy_version && b.policy_version !== data.current_policy ? "old" : ""}`}
                  onClick={() => go(`player/${b.player_id}?stat=${b.stat}&from=bets`)} title={b.explanation ?? ""}>
                <td>{fmt.time(b.placed_at)}</td><td>{b.player_name}</td><td>{b.side} {b.line} {STAT_NAME[b.stat]}</td>
                {!PUBLIC_DEMO && <td className="num">{fmt.odds(b.odds_american)}</td>}<td className="num">{fmt.signedPct(b.edge)}</td>
                <td className="num">{fmt.n(b.stake, 2)}</td><td className="muted">{b.policy_version ?? "-"}</td><td><Status s={b.status} /></td>
                <td className="num">{b.actual ?? "-"}</td><td className="num">{b.pnl != null ? fmt.signed(b.pnl, 2) : "-"}</td>
              </tr>
            ))}</tbody>
          </table></div>
        ) : <div className="empty">No {dry ? "practice-run" : "bankroll"} bets yet.</div>}
      </div>
    </Page>
  );
}
