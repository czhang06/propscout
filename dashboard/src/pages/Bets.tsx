import { Fragment, useState } from "react";
import { Loading, Page, PlayerLink, Status, Tile } from "../components";
import { PUBLIC_DEMO, STAT_NAME, fmt, useData } from "../lib";
import { DAY, TimeChart, day, utc } from "../timecharts";
import type { Bets as B } from "../types";

const PREVIEW = 20; // bets shown before "Show all"

const POLICY_LABEL: Record<string, string> = {
  v1: "v1 · first rules", v2: "v2 · model edge 4–15%",
  "v2.1": "v2.1 · one bet per player per game", "v3-shadow": "v3 · market-anchored, proven groups only",
};
const ci = (v: number | null, lo: number | null, hi: number | null) =>
  v == null ? "-" : <>{fmt.signedPct(v)} <span className="muted small">[{fmt.signedPct(lo ?? 0)}, {fmt.signedPct(hi ?? 0)}]</span></>;

/** Balance at the end of each day (Eastern) that had an entry. */
function BankrollChart({ ledger }: { ledger: B["ledger"] }) {
  const days = new Map<string, { balance: number; change: number; settled: number }>();
  ledger.forEach((l) => { // the public demo has one row a day, with `settled` bets in it
    const d = new Date(utc(l.ts)).toLocaleDateString("en-CA", { timeZone: "America/New_York" });
    const cur = days.get(d) ?? { balance: 0, change: 0, settled: 0 };
    const settle = l.event === "settle";
    days.set(d, { balance: l.balance, change: cur.change + (settle ? l.amount : 0), settled: cur.settled + (settle ? l.settled ?? 1 : 0) });
  });
  if (days.size < 2) return <div className="empty">The bankroll curve appears once paper bets settle.</div>;
  const points = [...days].map(([d, v]) => ({
    t: utc(d), y: v.balance,
    tip: <><b>{v.balance.toFixed(1)} u</b><div className="muted">{day(d)}{v.settled
      ? ` · ${v.settled} ${v.settled === 1 ? "bet" : "bets"} settled, ${fmt.signed(v.change)} u` : " · start"}</div></>,
  }));
  const first = points[0].t, monday = first - ((new Date(first).getUTCDay() + 6) % 7) * DAY; // the chart's ticks are Mondays
  return <TimeChart label="Virtual bankroll by day" note="Use the left and right arrow keys to read each day." xNote="date"
                    series={[{ key: "bank", color: "var(--c1)", points }]} domain={[monday, points[points.length - 1].t + DAY]}
                    yFormat={(v) => `${v}`} yLabel="units" refLine={{ y: points[0].y, label: "start" }} />;
}

export default function Bets() {
  const { data, error } = useData<B>("bets");
  const [dry, setDry] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  if (!data) return <Loading error={error} />;
  const s = dry ? data.summary_dry : data.summary;
  const rows = data.bets.filter((b) => b.dry_run === dry);
  const shown = all ? rows : rows.slice(0, PREVIEW);
  const toggle = (id?: string) => setOpen(open === id ? null : id ?? null);
  const isOld = (b: { policy_version?: string }) => b.policy_version === "v1";
  return (
    <Page title="Paper bets"
          lede="Simulated stakes on a virtual bankroll, placed at real logged prices and settled from box scores. Closing-line value
            (did the market move toward our side before tip-off?) is the most reliable early sign of a real edge.">
      <div className="chips" style={{ marginBottom: 16 }}>
        <button className={`chip ${!dry ? "on" : ""}`} aria-pressed={!dry} onClick={() => setDry(false)}>Bankroll bets</button>
        <button className={`chip ${dry ? "on" : ""}`} aria-pressed={dry} onClick={() => setDry(true)}>Practice runs</button>
      </div>
      <div className="grid g4">
        <Tile label="Settled" value={s.bets ?? 0} sub={s.won != null ? `${s.won} won · ${s.lost} lost` : "none yet"} />
        <Tile label="Profit" value={s.pnl != null ? `${fmt.signed(s.pnl)} u` : "-"} sub={s.roi != null ? `ROI ${fmt.signedPct(s.roi)}` : undefined} />
        <Tile label="Average closing-line value" value={s.avg_clv_p != null ? fmt.signedPct(s.avg_clv_p) : "-"} sub="how far the market moved toward our side after we bet" />
        <Tile label="Bets that beat the close" value={s.beat_close_rate != null ? fmt.pct(s.beat_close_rate, 0) : "-"} sub="share with a positive closing-line value, of the bets with a closing price" />
      </div>
      {!dry && (
        <div className="card section">
          <h2>By betting policy</h2>
          <p className="muted small" style={{ marginTop: 0 }}>
            One bankroll, never reset: each policy is scored only on its own bets. Brackets are 95% intervals (resampling game days).
            ROI needs hundreds of bets to settle; CLV shows sooner whether bets beat the closing market.
          </p>
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Table (scrolls sideways on small screens)"><table className="t">
            <thead><tr><th>Policy</th><th>Dates</th><th className="num">Settled</th><th className="num">Profit</th>
              <th className="num">ROI</th><th className="num">Avg CLV</th></tr></thead>
            <tbody>
              {(data.by_policy ?? []).map((p) => (
                <tr key={p.policy_version}>
                  <td><b>{POLICY_LABEL[p.policy_version] ?? p.policy_version}</b>{p.policy_version === data.current_policy && <span className="muted small"> · current</span>}</td>
                  <td className="muted small">{fmt.date(p.first_bet)} – {fmt.date(p.last_bet)}</td>
                  <td className="num">{p.bets} <span className="muted small">({p.won}–{p.lost}{p.open ? `, ${p.open} open` : ""})</span></td>
                  <td className="num">{p.pnl != null ? `${fmt.signed(p.pnl)} u` : "-"}</td>
                  <td className="num">{ci(p.roi, p.roi_lo, p.roi_hi)}</td>
                  <td className="num">{ci(p.clv, p.clv_lo, p.clv_hi)}</td>
                </tr>
              ))}
              {!(data.by_policy ?? []).some((p) => p.policy_version.startsWith("v3")) && (
                <tr className="old"><td><b>{POLICY_LABEL["v3-shadow"]}</b></td>
                  <td className="muted small" colSpan={5}>No bets yet: it bets only in a player group × stat that has beaten the market on earlier weeks, and none has so far.</td></tr>
              )}
            </tbody>
          </table></div>
        </div>
      )}
      {!dry && (
        <div className="card section">
          <h2>Bankroll</h2>
          <BankrollChart ledger={data.ledger} />
        </div>
      )}
      <div className="card section">
        <h2>{dry ? "Practice-run bets" : "All bets"}</h2>
        {rows.some(isOld) && (
          <div className="muted small" style={{ margin: "-6px 0 10px" }}>
            Greyed rows were placed under an older betting policy (before the injury-report fix and the 15% edge cap).
            The agent would not place them today.
          </div>
        )}
        {rows.length ? (<>
          <ul className="betlist">
            {shown.map((b) => (
              <li key={b.bet_id} className={isOld(b) ? "old" : ""}>
                <div className="betrow"><b><PlayerLink id={b.player_id} stat={b.stat} from="bets">{b.player_name}</PlayerLink></b><Status s={b.status} /></div>
                <div className="betrow"><span>{b.side} {b.line} {STAT_NAME[b.stat]}{b.actual != null && <span className="muted"> · got {b.actual}</span>}</span>
                  {!PUBLIC_DEMO && <b>{b.pnl != null ? `${fmt.signed(b.pnl, 2)} u` : "-"}</b>}</div>
                <div className="muted small">{fmt.time(b.placed_at)}{!PUBLIC_DEMO && ` · ${fmt.odds(b.odds_american)}`}{!PUBLIC_DEMO && ` · stake ${fmt.n(b.stake, 2)}`} · edge {fmt.signedPct(b.edge)} · {b.policy_version ?? "-"}</div>
                {b.explanation && <details className="why"><summary>Why this bet</summary><div className="explain">{b.explanation}</div></details>}
              </li>
            ))}
          </ul>
          <div className="tablewrap bettable" tabIndex={0} role="region" aria-label="Table (scrolls sideways on small screens)"><table className="t">
            <thead><tr><th>Placed</th><th>Player</th><th>Bet</th>{!PUBLIC_DEMO && <th className="num">Odds</th>}<th className="num">Edge</th>
              {!PUBLIC_DEMO && <th className="num">Stake</th>}<th>Policy</th><th>Status</th><th className="num">Result</th>{!PUBLIC_DEMO && <th className="num">P&amp;L</th>}<th><span className="sr">Why</span></th></tr></thead>
            <tbody>{shown.map((b) => (<Fragment key={b.bet_id}>
              <tr className={`${b.explanation ? "link" : ""} ${isOld(b) ? "old" : ""}`} onClick={() => b.explanation && toggle(b.bet_id)}>
                <td>{fmt.time(b.placed_at)}</td><td><PlayerLink id={b.player_id} stat={b.stat} from="bets">{b.player_name}</PlayerLink></td><td>{b.side} {b.line} {STAT_NAME[b.stat]}</td>
                {!PUBLIC_DEMO && <td className="num">{fmt.odds(b.odds_american)}</td>}<td className="num">{fmt.signedPct(b.edge)}</td>
                {!PUBLIC_DEMO && <td className="num">{fmt.n(b.stake, 2)}</td>}<td className="muted">{b.policy_version ?? "-"}</td><td><Status s={b.status} /></td>
                <td className="num">{b.actual ?? "-"}</td>{!PUBLIC_DEMO && <td className="num">{b.pnl != null ? fmt.signed(b.pnl, 2) : "-"}</td>}
                <td>{b.explanation && <button className="whybtn" aria-expanded={open === b.bet_id} aria-label={`Why this bet: ${b.player_name}`}
                                              onClick={(e) => { e.stopPropagation(); toggle(b.bet_id); }}>Why</button>}</td>
              </tr>
              {open === b.bet_id && <tr><td colSpan={PUBLIC_DEMO ? 8 : 11} className="explain">{b.explanation}</td></tr>}
            </Fragment>))}</tbody>
          </table></div>
          {rows.length > PREVIEW && !all && <button className="more" onClick={() => setAll(true)}>Show all {rows.length} bets</button>}
        </>) : <div className="empty">No {dry ? "practice-run" : "bankroll"} bets yet.</div>}
      </div>
    </Page>
  );
}
