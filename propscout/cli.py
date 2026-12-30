"""propscout command line.

  propscout backfill [--seasons 2023-24 2024-25] [--starters] [--injuries]
  propscout lines [--label manual]
  propscout injuries-now
  propscout tick
  propscout status
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config, db


def _setup_logging(verbose: bool) -> None:
    log_dir = config.DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    handlers: list[logging.Handler] = [logging.FileHandler(log_dir / "propscout.log", encoding="utf-8")]
    if sys.stderr is not None:  # None under pythonw (scheduled task, no console)
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=fmt, handlers=handlers)
    for noisy in ("urllib3", "pdfminer", "pdfplumber"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_backfill(args) -> None:
    from .ingest import injuries, nba
    con = db.connect()
    for season in args.seasons or config.all_seasons():
        n = nba.ingest_schedule(con, season)
        counts = nba.ingest_season_logs(con, season)
        print(f"{season}: {n} games scheduled, {counts}")
        if args.starters:
            print(f"{season}: {nba.ingest_starters(con, season)} starter rows")
        if args.injuries:
            print(f"{season}: {injuries.ingest_history(con, season)} cutoffs with an injury report")


def cmd_lines(args) -> None:
    from .ingest import lines
    con = db.connect()
    print(f"{lines.log_lines(con, run_label=args.label)} prop lines logged")


def cmd_injuries_now(args) -> None:
    from .ingest import injuries
    con = db.connect()
    url = injuries.ingest_for_cutoff(con, datetime.now(timezone.utc))
    print(url or "no report found")


def cmd_tick(args) -> None:
    import duckdb
    from .tick import run_tick
    try:
        con = db.connect()
    except duckdb.IOException as e:
        # Skip only when another process (e.g. a backfill) holds the write lock. A damaged or
        # unreadable file raises the same class and must fail loudly.
        if not any(s in str(e).lower() for s in ("set lock", "being used by another process")):
            raise
        logging.getLogger("propscout.tick").warning("database busy, skipping this tick: %s", e)
        return
    due = run_tick(con)
    logging.getLogger("propscout.tick").info("tick ran: %s", due or "nothing due")
    print("ran:", due or "nothing due")


def cmd_status(args) -> None:
    con = db.connect()
    for t in ("games", "player_games", "team_games", "player_starts", "injury_reports",
              "injury_status", "prop_lines", "api_usage", "tick_log"):
        print(f"{t:16s} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>9,}")
    print("seasons:", con.execute(
        "SELECT season, count(DISTINCT game_id) FROM player_games GROUP BY 1 ORDER BY 1").fetchall())
    print("last snapshots:", con.execute(
        "SELECT run_label, max(seen_at), count(*) FROM prop_lines GROUP BY 1 ORDER BY 2 DESC LIMIT 5").fetchall())


def cmd_features(args) -> None:
    import time
    from datetime import date as _date
    from .features.pipeline import build_features, save_features
    con = db.connect()
    t = time.time()
    if args.as_of:
        df, groups = build_features(con, as_of=_date.fromisoformat(args.as_of))
        print(f"{len(df)} expected player rows for {args.as_of} ({time.time() - t:.0f}s)")
        print(df[["player_name", "team_abbr", "opp_abbr", "pts_ewm12", "min_ewm4", "own_status_code",
                  "tm_out_min"]].sort_values("min_ewm4", ascending=False).head(20).to_string(index=False))
        return
    df, groups = build_features(con, refit_roles=args.refit_roles)
    save_features(con, df, groups)
    print(f"features: {len(df):,} rows, {sum(map(len, groups.values()))} features "
          f"in {len(groups)} groups ({time.time() - t:.0f}s)")
    for g, cols in groups.items():
        print(f"  {g:12s} {len(cols):4d}")


def cmd_roles(args) -> None:
    from .features.roles import llm_label, review
    con = db.connect()
    if args.action == "label":
        print(llm_label.label_roles(con, season=args.season, force=args.force))
        print(review.show(con))
    elif args.action == "show":
        print(review.show(con))
    elif args.action == "rename":
        review.rename(con, args.axis, int(args.tag), args.name)
        print(f"{args.axis}/{args.tag} renamed to '{args.name}'")
    elif args.action == "accept":
        n = review.accept(con, args.axis, None if args.tag in (None, "all") else int(args.tag))
        print(f"accepted {n} tag name(s) on {args.axis}")
    elif args.action == "move":
        name = review.move(con, args.player, args.axis, int(args.tag), note=args.note)
        print(f"{name} -> {args.axis}/{args.tag} from today (re-run `propscout features` to apply)")


MODEL_NAMES = ["baseline_recent_avg", "baseline_recent_avg_nb", "glm", "lgbm"]


def _load_for_eval():
    """Read features + groups, then release the DB so the scheduled tick isn't blocked."""
    con = db.connect(retry_seconds=120)
    feats = con.execute("SELECT * FROM features").df()
    groups: dict[str, list[str]] = {}
    for g, f in con.execute("SELECT grp, feature FROM feature_groups").fetchall():
        groups.setdefault(g, []).append(f)
    con.close()
    return feats, groups


def make_model(name: str, groups: dict[str, list[str]], exclude: tuple[str, ...] = ()):
    from .models.baselines import BASELINES
    from .models.lgbm import LGBMDistribution
    from .models.regression import CountRegression
    if name in BASELINES:
        return BASELINES[name]()
    if name == "glm":
        return CountRegression(exclude_groups=exclude)
    if name == "lgbm":
        return LGBMDistribution(groups, exclude_groups=exclude)
    if name == "mlp":  # experimental; needs the [torch] extra
        from .models.torch_mlp import TorchMLP
        return TorchMLP(groups, exclude_groups=exclude)
    if name == "lgbm+mlp":  # experimental: equal-weight average of the two distributions
        from .models.ensemble import PmfAverage
        return PmfAverage([make_model("lgbm", groups, exclude), make_model("mlp", groups, exclude)])
    raise SystemExit(f"unknown model {name}; choose from {MODEL_NAMES + ['mlp', 'lgbm+mlp']}")


def cmd_anchored_eval(args) -> None:
    """Walk-forward backtest of the market-anchored layer on settled pick-time lines."""
    import pandas as pd
    from .learn import settled
    from .models import anchored as A
    pd.set_option("display.width", 160)
    import duckdb
    con = duckdb.connect(args.db, read_only=True) if args.db else db.connect()
    d = settled.build(con, Path(args.data_dir) if args.data_dir else None)
    if d.empty:
        raise SystemExit("no settled pick-time lines yet")
    print(f"{len(d)} settled props, {d['game_date'].min():%Y-%m-%d} .. {d['game_date'].max():%Y-%m-%d}")
    print("\n== raw model vs no-vig market (log loss; negative delta = better than market)")
    print(A.compare(d, "p_over_model").round(4).to_string(index=False))
    ctx = tuple(settled.CONTEXT) if args.context else ()
    wf = A.walk_forward(d, ctx)
    if wf.empty:
        raise SystemExit("not enough history for a walk-forward test yet")
    print(f"\n== anchored, walk-forward ({len(wf)} test rows; context: {', '.join(ctx) or 'none'})")
    print(A.compare(wf).round(4).to_string(index=False))
    print("\n== segments (eligible = CI below zero on out-of-sample rows)")
    print(A.eligible_segments(wf).round(4).to_string(index=False))
    print("\n== policy replay, flat 1-unit stakes, each week using only segments eligible before it")
    from .agent.policy import POLICY_V3, Policy, candidates
    from .eval import harness
    for label, pol, col, seg in ((f"{Policy().version} (raw model)", Policy(), "p_over_model", False),
                                 ("v3 (anchored + segment filter)", POLICY_V3, "p_anchored", True)):
        parts = []
        for wk, g in wf.groupby("week"):
            ok = set(A.eligible_segments(wf, before=wk).query("eligible")["segment"]) if seg else set()
            g = g.assign(segment_eligible=g["segment"].isin(ok))
            c = candidates(g, pol, p_col=col, require_segment=seg)
            if not c.empty:
                parts.append(c.sort_values("ev", ascending=False).drop_duplicates(["game_id", "player_id"]))
        b = pd.concat(parts) if parts else pd.DataFrame()
        if b.empty:
            print(f"  {label:32s} 0 bets")
            continue
        won = (b["went_over"] == 1) == (b["side"] == "over")
        pnl = (won * (b["odds_decimal"] - 1) - ~won).astype(float)
        m, lo, hi = harness.bootstrap_mean(pnl.to_numpy(), b["game_date"].to_numpy())
        print(f"  {label:32s} {len(b):4d} bets, hit {won.mean():.3f}, ROI {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if args.context:
        print("\n== context ablation: add one feature to the anchored base (delta vs base)")
        base = A.walk_forward(d, ()).set_index(["game_id", "player_id", "stat", "book"])["p_anchored"]
        for c in settled.CONTEXT:
            w1 = A.walk_forward(d, (c,)).set_index(["game_id", "player_id", "stat", "book"])
            w1 = w1.assign(p_base=base.reindex(w1.index).to_numpy()).reset_index()
            r = A.compare(w1, against="p_base").iloc[0]
            print(f"  {c:15s} delta {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")


def cmd_eval(args) -> None:
    import time
    import warnings
    from datetime import date as _date
    from .eval import harness
    warnings.filterwarnings("ignore", category=UserWarning)
    t = time.time()
    feats, groups = _load_for_eval()
    names = args.models or MODEL_NAMES
    models = [make_model(n, groups) for n in names]
    res = harness.run(feats, models, args.stats, start=_date.fromisoformat(args.start),
                      reference=models[0].name)
    con = db.connect(retry_seconds=300)
    harness.save(con, res, args.description, args.stats)
    s = res.summary
    show = ["nll", "delta_nll", "crps", "ae", "coverage80", "pit_ks", "bias", "syn_over_logloss", "syn_over_ece"]
    for pop in ("all", "rotation"):
        t_ = s[(s.population == pop) & s.metric.isin(show)].pivot_table(
            index=["stat", "model"], columns="metric", values="value").reindex(columns=show)
        print(f"\n== {pop} players ({'every eval row' if pop == 'all' else 'projected 20+ min'}) ==")
        print(t_.round(4).to_string())
    rot = s[s.population == "rotation"]
    d = rot[rot.metric == "delta_nll"].merge(
        rot[rot.metric == "delta_nll_by_player"][["model", "stat", "ci_lo", "ci_hi"]], on=["model", "stat"],
        suffixes=("", "_p"))
    for r in d.itertuples():
        lo, hi = min(r.ci_lo, r.ci_lo_p), max(r.ci_hi, r.ci_hi_p)
        verdict = "better" if hi < 0 else "worse" if lo > 0 else "no clear difference"
        print(f"{r.stat} {r.model} vs {r.reference}: delta NLL {r.value:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] (wider of date/player CIs) -> {verdict}")
    print("\n== training time (all refits, seconds) ==")
    for (model, stat), sec in sorted(res.fit_seconds.items()):
        print(f"{stat} {model}: {sec:.0f}")
    m = harness.market_eval(con, feats, models)
    print("\n== vs market (settled logged lines) ==")
    print(m.round(4).to_string(index=False) if not m.empty else "no settled lines yet")
    print(f"\nrun {res.run_id} saved ({len(res.rows):,} scored rows, {time.time() - t:.0f}s)")


def cmd_ablate(args) -> None:
    import time
    import warnings
    from datetime import date as _date
    from .eval import ablation, harness
    warnings.filterwarnings("ignore", category=UserWarning)
    t = time.time()
    feats, groups = _load_for_eval()
    if args.groups:
        names = args.groups
    elif args.model == "glm":  # only the groups the GLM design actually uses
        from .models.regression import design_columns
        names = [g for g, cols in design_columns("pts").items() if cols]
    else:
        names = [g for g in groups if g != "roles"] + ["roles+opp_by_role"]

    def make(exclude):
        ex = tuple(x for e in exclude for x in e.split("+"))
        m = make_model(args.model, groups, ex)
        if args.model == "lgbm" and args.fast:
            m.refit_months = 6
        if exclude:  # keep the readable combined name for the table
            m.name = f"{make_model(args.model, groups).name}-no_{exclude[0]}"
        return m

    res = ablation.run(feats, make, names, args.stats, start=_date.fromisoformat(args.start))
    con = db.connect(retry_seconds=300)
    harness.save(con, res, f"ablation {args.model}", args.stats)
    tab = ablation.table(res)
    con.register("_abl", tab.assign(run_id=res.run_id, model=args.model))
    con.execute("CREATE TABLE IF NOT EXISTS eval_ablations AS SELECT * FROM _abl WHERE false")
    con.execute("INSERT INTO eval_ablations BY NAME SELECT * FROM _abl")
    print(tab.round(4).to_string(index=False))
    print(f"\nrun {res.run_id} saved ({time.time() - t:.0f}s)")


def cmd_agent(args) -> None:
    import warnings
    from datetime import date as _date
    warnings.filterwarnings("ignore", category=UserWarning)
    con = db.connect(retry_seconds=120)
    if args.action == "run":
        from .agent.graph import run_agent
        from .agent.nodes import AgentContext
        ctx = AgentContext(con=con, fetch=not args.no_fetch, dry_run=args.dry_run)
        out = run_agent(ctx, slate_date=_date.fromisoformat(args.date) if args.date else None,
                        run_type="dry" if args.dry_run else "manual", resume=args.resume)
        print(f"run {out['run_id']}: {len(out.get('game_ids', []))} games, {out.get('n_lines', 0)} lines, "
              f"{out.get('n_predictions', 0)} predictions, {len(out.get('bet_ids', []))} paper bets")
        print(f"report: {out.get('report_path')}")
    elif args.action == "score":
        from .agent import scorer
        res = scorer.settle(con)
        print(f"settled {len(res)} bets" + (f": {res['status'].value_counts().to_dict()}" if len(res) else ""))
    elif args.action == "record":
        import json
        from .agent import record
        rec = record.record(con)
        v = record.verdict(rec)
        print(json.dumps(record.as_json(rec, v), indent=2) if args.json else record.format_record(rec, v))
    elif args.action == "clv-recompute":
        from .agent import clv
        ch = clv.recompute(con, apply=args.apply)
        print(f"{len(ch)} settled bets, {int(ch['changed'].sum())} with a different closing line or CLV")
        real = ch[~ch["dry_run"].astype(bool)]
        for name, col in (("old", "clv_p_old"), ("new", "clv_p")):
            x = real[col].astype(float)
            print(f"  {name} avg CLV (bankroll bets): {x.mean():+.2%} on {x.notna().sum()} of {len(x)}")
        print("saved; old values kept in bet_clv" if args.apply else "nothing written; add --apply to save")
    elif args.action == "clv-check":
        from .agent import clv, record
        print("dispersion fit on past box scores:", {k: round(v, 3) for k, v in clv.fit_dispersion(con).items()})
        print("in use (config.LINE_DISPERSION):  ", config.LINE_DISPERSION)
        print("\nmean absolute error predicting DraftKings' no-vig price from FanDuel's at a different line:")
        print(clv.check_conversion(con).round(4).to_string(index=False))
        print("\naverage CLV if the dispersion were different:")
        for k in (0.5, 1, 2, 4):
            r = record.record(con, {s: d * k for s, d in config.LINE_DISPERSION.items()})
            print(f"  x{k:<4} vs offer {r['clv'].mean:+.2%} [{r['clv'].lo:+.2%}, {r['clv'].hi:+.2%}]   "
                  f"vs recorded {r['clv_recorded'].mean:+.2%} [{r['clv_recorded'].lo:+.2%}, {r['clv_recorded'].hi:+.2%}]")
    elif args.action == "nightly":
        from .learn import loop
        print(loop.nightly(con, force_weekly=args.force_weekly))
    elif args.action == "train":
        from .learn import registry
        feats = con.execute("SELECT * FROM features").df()
        print(registry.bootstrap_champions(con, feats))
    elif args.action == "status":
        from .agent import bankroll, scorer
        print(f"bankroll {bankroll.balance(con):.2f} units, open exposure {bankroll.open_exposure(con):.2f}")
        print("results:", scorer.summary(con))
        print(con.execute("SELECT stat, version, trained_through FROM model_registry WHERE status = 'champion' "
                          "ORDER BY stat").df().to_string(index=False))
        print(con.execute("SELECT status, dry_run, count(*) n FROM paper_bets GROUP BY ALL ORDER BY ALL").df()
              .to_string(index=False))


def cmd_monitor(args) -> None:
    from .monitor import commands
    commands.main(args)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="propscout")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill", help="schedule + game logs (+ starters, injuries) per season")
    b.add_argument("--seasons", nargs="*")
    b.add_argument("--starters", action="store_true", help="per-game box scores (slow: ~1 call/game)")
    b.add_argument("--injuries", action="store_true", help="injury report at each historical cutoff")
    b.set_defaults(fn=cmd_backfill)
    l = sub.add_parser("lines", help="log one prop line snapshot now")
    l.add_argument("--label", default="manual")
    l.set_defaults(fn=cmd_lines)
    sub.add_parser("injuries-now", help="store the latest injury report").set_defaults(fn=cmd_injuries_now)
    sub.add_parser("tick", help="scheduled job: run whatever is due").set_defaults(fn=cmd_tick)
    sub.add_parser("status", help="row counts").set_defaults(fn=cmd_status)
    f = sub.add_parser("features", help="build the feature table (or one slate with --as-of)")
    f.add_argument("--as-of", help="YYYY-MM-DD: features for that date's scheduled games only")
    f.add_argument("--refit-roles", action="store_true")
    f.set_defaults(fn=cmd_features)
    r = sub.add_parser("roles", help="name tags with Claude and review them")
    rs = r.add_subparsers(dest="action", required=True)
    lab = rs.add_parser("label", help="ask Claude to name tags and flag misplaced players (cached)")
    lab.add_argument("--season")
    lab.add_argument("--force", action="store_true")
    rs.add_parser("show", help="tags, names, flags and your overrides")
    rn = rs.add_parser("rename")
    rn.add_argument("axis"); rn.add_argument("tag"); rn.add_argument("name")
    ac = rs.add_parser("accept", help="accept LLM names (tag id or 'all')")
    ac.add_argument("axis"); ac.add_argument("tag", nargs="?", default="all")
    mv = rs.add_parser("move", help="move a player to another tag from today on")
    mv.add_argument("player"); mv.add_argument("axis"); mv.add_argument("tag")
    mv.add_argument("--note")
    r.set_defaults(fn=cmd_roles)
    e = sub.add_parser("eval", help="rolling evaluation of models on the harness")
    e.add_argument("--stats", nargs="+", default=["pts", "pra", "reb", "ast", "fg3m", "stl", "blk"])
    e.add_argument("--models", nargs="*")
    e.add_argument("--start", default="2022-10-01")
    e.add_argument("--description", default="baselines")
    e.set_defaults(fn=cmd_eval)
    ae = sub.add_parser("anchored-eval", help="walk-forward test of the market-anchored layer on settled lines")
    ae.add_argument("--context", action="store_true", help="also test the context features, one at a time")
    ae.add_argument("--db", help="database file (default: the configured one)")
    ae.add_argument("--data-dir", help="folder holding agent/<run>/predictions.parquet (default: DATA_DIR)")
    ae.set_defaults(fn=cmd_anchored_eval)
    a = sub.add_parser("ablate", help="drop one feature group at a time and measure the change")
    a.add_argument("--model", default="glm", choices=["glm", "lgbm"])
    a.add_argument("--stats", nargs="+", default=["pts", "pra", "reb", "ast"])
    a.add_argument("--start", default="2024-10-01")
    a.add_argument("--groups", nargs="*", help="groups to drop (default: every group; a+b drops both)")
    a.add_argument("--fast", action="store_true", help="lgbm: refit every 6 months")
    a.set_defaults(fn=cmd_ablate)
    ag = sub.add_parser("agent", help="daily paper-betting agent, scorer and learning loop")
    ags = ag.add_subparsers(dest="action", required=True)
    run = ags.add_parser("run", help="run the agent for a slate now")
    run.add_argument("--date", help="slate date YYYY-MM-DD (default: today ET)")
    run.add_argument("--dry-run", action="store_true", help="record bets as dry (never on the bankroll)")
    run.add_argument("--no-fetch", action="store_true", help="use stored schedule/lines/injuries only")
    run.add_argument("--resume", help="resume a failed run by run_id")
    ags.add_parser("score", help="settle finished paper bets").set_defaults()
    rc = ags.add_parser("record", help="betting record with CIs, and the verdict against the pre-set bar")
    rc.add_argument("--json", action="store_true")
    cr = ags.add_parser("clv-recompute", help="re-measure CLV on settled bets (shows changes; --apply saves)")
    cr.add_argument("--apply", action="store_true")
    ags.add_parser("clv-check", help="how well prices at different lines are compared, and does it matter")
    nt = ags.add_parser("nightly", help="settle, then the weekly learning loop if due")
    nt.add_argument("--force-weekly", action="store_true")
    ags.add_parser("train", help="train champion models for the lined stats (first-time setup)")
    ags.add_parser("status", help="bankroll, open bets, results, champions")
    ag.set_defaults(fn=cmd_agent)
    mo = sub.add_parser("monitor", help="weekly model scores, input drift and alerts")
    mos = mo.add_subparsers(dest="action", required=True)
    mr = mos.add_parser("run", help="score finished weeks of production predictions now")
    mr.add_argument("--since", help="YYYY-MM-DD: rescore every week from this one on")
    mos.add_parser("status", help="latest week; exits 1 on alerts, errors or a stale check")
    mb = mos.add_parser("backfill", help="walk-forward history over past seasons (trains models, slow)")
    mb.add_argument("--refit-months", type=int, default=1)
    mos.add_parser("load-backfill", help="load the backfill results shipped with the code")
    mos.add_parser("report", help="alerts per season in the stored backfill, and the live weeks")
    mc = mos.add_parser("check-run", help="input drift for one agent run")
    mc.add_argument("run_id")
    mo.set_defaults(fn=cmd_monitor)
    dsh = sub.add_parser("dashboard", help="open the dashboard in its own window (local server)")
    dsh.add_argument("--no-open", action="store_true")
    dsh.add_argument("--port", type=int, default=5180)
    dsh.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    dsh.set_defaults(fn=lambda a: __import__("propscout.serve", fromlist=["main"]).main(a.port, not a.no_open, a.host))
    sub.add_parser("export", help="refresh the dashboard's JSON snapshots").set_defaults(
        fn=lambda a: print(__import__("propscout.export", fromlist=["export_all"]).export_all(db.connect(retry_seconds=120))))
    sub.add_parser("export-performance", help="refresh only the Performance page's JSON").set_defaults(
        fn=lambda a: __import__("propscout.performance", fromlist=["export"]).export(db.connect(retry_seconds=120)))
    pd_ = sub.add_parser("publish-demo", help="copy the export without sportsbook odds, for the public demo")
    pd_.add_argument("--out", required=True, help="folder to write the public JSON into")
    pd_.set_defaults(fn=lambda a: print("published", __import__("propscout.public_demo", fromlist=["publish"])
                                        .publish(Path(a.out)), "files to", a.out))
    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    args.fn(args)


if __name__ == "__main__":
    main()
