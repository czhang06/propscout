import { useMemo } from "react";
import { Loading, Skeleton, Status } from "../components";
import { PUBLIC_DEMO, STAT_NAME, fmt, nameMatches, shortReason, useData, useSessionState } from "../lib";
import type { Decision, Today as T } from "../types";

type Filter = "all" | "bets" | "leans" | "passes";
const STATS = ["all", "pts", "reb", "ast", "pra"];
const LEAN = 0.04, MAX_EDGE = 0.15;
const PREVIEW = 4; // props shown per game before "Show more" (progressive disclosure)
/** A lean = an edge the policy would bet (4-15%) that another rule blocked. Bigger "edges" aren't leans:
 *  the agent distrusts them (the market usually knows something). */
const isLean = (d: Decision) => d.decision === "pass" && d.edge >= LEAN && d.edge <= MAX_EDGE;

/** Model vs market probability for the side the agent considered, on one 0-100% track. */
function ProbBar({ model, market, side }: { model: number; market: number; side: string }) {
  const lo = Math.min(model, market), hi = Math.max(model, market);
  return (
    <div className="prob" aria-label={`chance the ${side} hits: model ${fmt.pct(model, 0)}, market ${fmt.pct(market, 0)}`}>
      <div className="prob-track">
        <div className="prob-gap" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
        <div className="prob-market" style={{ left: `${market * 100}%` }} />
        <div className="prob-model" style={{ left: `${model * 100}%` }} />
      </div>
      <div className="prob-labels">
        <span>Chance the {side} hits: <span className="dot-model" /> model <b>{fmt.pct(model, 0)}</b>
          <span className="tick-market" /> market {fmt.pct(market, 0)}</span>
      </div>
    </div>
  );
}

function Row({ d, open, onToggle }: { d: Decision; open: boolean; onToggle: () => void }) {
  const lean = isLean(d);
  return (
    <div className={`drow ${open ? "open" : ""} ${d.decision}`}>
      <button className="drow-main" onClick={onToggle} aria-expanded={open}>
        <div className="drow-who">
          <div className="drow-name">{d.player_name}</div>
          <div className="drow-prop">
            <span className={`side ${d.side}`}>{d.side}</span> {d.line} {STAT_NAME[d.stat]}
            {!PUBLIC_DEMO && <span className="muted"> · {fmt.odds(d.odds)}</span>}
          </div>
        </div>
        <ProbBar model={d.model_p} market={d.market_p} side={d.side} />
        <div className="drow-verdict">
          {d.decision === "bet"
            ? <span className="badge bet">Bet{d.stake != null && ` ${fmt.n(d.stake, 1)}u`}</span>
            : <span className={`badge ${lean ? "lean" : ""}`}>{lean ? `Lean ${fmt.signedPct(d.edge, 0)}` : "Pass"}</span>}
          <span className="chev" aria-hidden>›</span>
        </div>
        {d.decision !== "bet" && <div className="drow-why">{shortReason({ reason: d.reason })}</div>}
      </button>
      <div className="drow-detail" hidden={!open}>
        <div className="drow-reason">{d.decision === "bet" ? "Why: " : "Passed: "}{d.reason}</div>
        {(d.reasons?.length ?? 0) > 1 && (
          <div className="also">Also: {d.reasons!.slice(1).map((r) => r.replace(/\.$/, "")).join("; ")}. So it would still be passed once that's resolved.</div>
        )}
        {d.explanation && <div className="explain">{d.explanation}</div>}
        <div className="facts">
          <div><span>Model expects</span><b>{fmt.n(d.model_mean)}</b></div>
          <div><span>Line</span><b>{d.line}</b></div>
          <div><span>Recent avg</span><b>{fmt.n(d.recent_avg)}</b></div>
          <div><span>Proj. minutes</span><b>{fmt.n(d.minutes, 0)}</b></div>
          <div><span>Edge</span><b>{fmt.signedPct(d.edge)}</b></div>
          <div><span>Book</span><b>{d.book}</b></div>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12 }}>
          {d.status ? <Status s={d.status} /> : <span />}
          <a className="link-quiet" href={`#/player/${d.player_id}?stat=${d.stat}&from=today`}>Player page →</a>
        </div>
      </div>
    </div>
  );
}

/** "6:00 PM" today, otherwise "Thu 6:00 PM", in the viewer's time zone. */
function nextRunLabel(ms: number): string {
  const d = new Date(ms);
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString() ? time
    : `${d.toLocaleDateString([], { weekday: "short" })} ${time}`;
}

export default function Today() {
  const { data, error } = useData<T>("today");
  // Kept for the browser tab, so opening a player and coming back doesn't reset the view.
  const [filter, setFilter] = useSessionState<Filter>("today.filter", "all");
  const [stat, setStat] = useSessionState("today.stat", "all");
  const [q, setQ] = useSessionState("today.q", "");
  const [open, setOpen] = useSessionState<string | null>("today.open", null);
  const clear = () => { setFilter("all"); setStat("all"); setQ(""); };
  const [expanded, setExpanded] = useSessionState<string[]>("today.expanded", []);
  const narrowed = filter !== "all" || stat !== "all" || !!q; // a filtered view is short: show it whole

  const all = data?.decisions ?? [];
  const counts = useMemo(() => ({
    bets: all.filter((d) => d.decision === "bet").length,
    leans: all.filter(isLean).length,
    passes: all.filter((d) => d.decision === "pass").length,
  }), [all]);
  const shown = all.filter((d) =>
    (filter === "all" || (filter === "bets" ? d.decision === "bet" : filter === "passes" ? d.decision === "pass"
      : isLean(d)))
    && (stat === "all" || d.stat === stat)
    && (!q || nameMatches(d.player_name, q)));
  const games = useMemo(() => {
    const m = new Map<string, Decision[]>();
    shown.forEach((d) => m.set(d.game_id, [...(m.get(d.game_id) ?? []), d]));
    return [...m.entries()];
  }, [shown]);

  if (error) return <Loading error={error} />;
  if (!data) return <div><Skeleton h={34} w="40%" /><Skeleton h={18} w="70%" /><Skeleton h={64} /><Skeleton h={64} /><Skeleton h={64} /></div>;
  const run = data.run;
  const reasons = all.filter((d) => d.decision === "pass").reduce<Record<string, number>>((m, d) => {
    m[d.reason] = (m[d.reason] ?? 0) + 1; return m;
  }, {});
  const topReason = Object.entries(reasons).sort((a, b) => b[1] - a[1])[0];
  // Zeigarnik: say when the next decision happens. Pick runs fire about an hour before each tip.
  const now = Date.now();
  // Scheduled tips come from the export (so a later slate counts too); the run's own tips are a fallback.
  const tips = [...(data.upcoming ?? []).map((u) => u.tip_utc), ...all.map((d) => d.tip_utc)];
  const nextRun = tips.map((t) => Date.parse(t + (t.endsWith("Z") ? "" : "Z")) - 60 * 60 * 1000)
    .filter((t) => t > now).sort((a, b) => a - b)[0];
  const nGames = new Set(all.map((d) => d.game_id)).size;

  return (
    <div className="page">
      <h1>Today's decisions</h1>
      {run ? (
        <>
          <div className="summary">
            <div className={counts.bets ? "hot" : ""}><b>{counts.bets}</b><span>paper {counts.bets === 1 ? "bet" : "bets"}</span></div>
            <div><b>{counts.leans}</b><span>leans</span></div>
            <div><b>{all.length}</b><span>props priced in {nGames} {nGames === 1 ? "game" : "games"}</span></div>
            <div><b>{nextRun ? nextRunLabel(nextRun) : "-"}</b><span>{nextRun ? "next pick run" : "no games scheduled"}</span></div>
          </div>
          <p className="muted small" style={{ margin: "-18px 0 24px" }}>
            Last run {fmt.time(run.started_at)}{run.run_type === "dry" ? " (practice run: its bets don't count)" : ""}.
          </p>
        </>
      ) : <p className="lede">The agent hasn't run yet.</p>}

      {counts.bets === 0 && topReason && (
        <div className="notice">
          <b>No paper bets yet.</b> Most props passed because: <i>{topReason[0].replace(/\.$/, "")}</i> ({topReason[1]} of {counts.passes}).
          {" "}Bets are placed in the runs 60 minutes before each tip-off, once the injury report is in.
          {counts.leans > 0 && <> Meanwhile, <button className="link-quiet" onClick={() => setFilter("leans")}>{counts.leans} props show a lean</button>.</>}
        </div>
      )}

      <div className="toolbar">
        <div className="chips">
          {([["all", `All ${all.length}`], ["bets", `Bets ${counts.bets}`], ["leans", `Leans ${counts.leans}`], ["passes", `All passes ${counts.passes}`]] as [Filter, string][])
            .map(([k, label]) => <button key={k} className={`chip ${filter === k ? "on" : ""}`} aria-pressed={filter === k} onClick={() => setFilter(k)}>{label}</button>)}
        </div>
        <div className="chips">
          {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} aria-pressed={stat === s} onClick={() => setStat(s)}>{s === "all" ? "Any stat" : STAT_NAME[s]}</button>)}
        </div>
        <input className="search" type="search" aria-label="Search player" placeholder="Search player" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>

      <div className="legend small muted">
        <span><i className="dot-model" /> model probability</span><span><i className="tick-market" /> market (no-vig)</span>
        <span>Lean = a 4–15% edge the agent would bet, blocked by another rule. Tap a row for details.</span>
      </div>

      {games.length === 0 && (
        <div className="empty">{all.length ? "Nothing matches these filters." : "No props priced yet."}
          {all.length > 0 && <div className="clear"><button className="chip on" onClick={clear}>Clear filters</button></div>}
        </div>
      )}
      {games.map(([gid, rows]) => {
        const nb = rows.filter((d) => d.decision === "bet").length, nl = rows.filter(isLean).length;
        const keyOf = (d: Decision) => `${d.game_id}-${d.player_id}-${d.stat}`;
        const openHidden = rows.slice(PREVIEW).some((d) => keyOf(d) === open);
        const whole = narrowed || expanded.includes(gid) || openHidden || rows.length <= PREVIEW + 1;
        const visible = whole ? rows : rows.slice(0, PREVIEW);
        return (
          <section key={gid} className="game">
            <div className="game-head">
              <b>{rows[0].away} @ {rows[0].home}</b>
              <span className="muted">
                {nb > 0 && <span className="count bet">{nb} {nb === 1 ? "bet" : "bets"}</span>}
                {nl > 0 && <span className="count">{nl} {nl === 1 ? "lean" : "leans"}</span>}
                {fmt.time(rows[0].tip_utc)} · {rows.length} props
              </span>
            </div>
            <div className="card flush">
              {visible.map((d) => (
                <Row key={keyOf(d)} d={d} open={open === keyOf(d)} onToggle={() => setOpen(open === keyOf(d) ? null : keyOf(d))} />
              ))}
              {!whole && (
                <button className="more" onClick={() => setExpanded([...expanded, gid])}>
                  Show {rows.length - PREVIEW} more props
                </button>
              )}
            </div>
          </section>
        );
      })}
      <p className="muted small section">Paper bets only: simulated stakes used to measure the model. Nothing here is a wager or advice.</p>
    </div>
  );
}
