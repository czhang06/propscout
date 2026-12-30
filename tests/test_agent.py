"""Phase 5: policy, explanations, scorer, learning loop, and the agent graph end to end."""
import json
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from propscout import db
from propscout.agent import bankroll, explain, graph, nodes, reporting, scorer
from propscout.agent.policy import Policy, candidates, select
from propscout.eval import dist as D
from propscout.learn import recalibrate, registry, retrain, retrospective

TIP = datetime(2026, 11, 28, 0, 30)
NOW = datetime(2026, 11, 27, 23, 25)  # 65 minutes before tip


# ------------------------------------------------------------------ policy
def _preds(n=3, p=0.62, fair=0.5, mins=32.0):
    return pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "player_id": range(n), "stat": "pts",
                         "p_over_model": p, "p_over_fair": fair, "over_american": -110, "under_american": -110,
                         "min_ewm4": mins, "own_status_code": 0, "overround": 0.045, "report_ok": 1})


def test_policy_requires_edge_and_ev_and_sane_situation():
    pol = Policy()
    c = candidates(_preds(), pol)
    assert set(c["side"]) == {"over"} and (c["edge"] > 0.1).all()
    assert candidates(_preds(p=0.52), pol).empty                 # 2% edge: below threshold
    assert candidates(_preds(mins=12), pol).empty                # not a rotation player
    assert candidates(_preds().assign(own_status_code=3), pol).empty  # questionable
    assert candidates(_preds().assign(report_ok=0), pol).empty        # no injury report in force
    assert candidates(_preds(p=0.80), pol).empty                      # 30% "edge": market knows something


def test_number_guard_ignores_label_numbers():
    f = {"x": 9.0}
    assert explain.numbers_ok("his last-5 average is 9.0, in a 3-in-4 stretch", f)
    assert not explain.numbers_ok("he averages 5 assists", f)


def test_select_caps_stakes_and_skips_existing_bets():
    pol = Policy()
    c = candidates(_preds(n=20, p=0.64), pol)
    bets = select(c, 1000.0, 0.0, pol, already_bet={("g0", 0)})
    assert (bets["stake"] <= 0.02 * 1000 + 1e-9).all()
    assert bets["stake"].sum() <= 0.10 * 1000 + 1e-9
    assert ("g0", 0) not in set(zip(bets["game_id"], bets["player_id"]))
    assert select(c, 1000.0, 100.0, pol).empty                   # daily cap already used


# ------------------------------------------------------------------ explanations
FACTS = {"bet_id": "b1", "player": "A B", "side": "over", "line": 24.5, "model_expected": 27.3,
         "model_prob_pct": 61.2, "market_prob_pct": 51.0, "stat": "points", "recent_avg_weighted": 25.8,
         "teammates_out": ["C D"], "largest_adjustments": [{"factor": "rotation minutes out", "value": 34.0,
                                                           "effect_pct": 6.5, "supports_bet": True}],
         "bet_wins_if": "25 or more points"}


def test_number_guard():
    assert explain.numbers_ok("Over 24.5: expects 27.3, 61.2% vs 51%; 34 minutes out (+6.5%).", FACTS)
    assert not explain.numbers_ok("Over 24.5 because he averages 31 points.", FACTS)
    assert explain.numbers_ok(explain.template(FACTS), FACTS)


def test_winning_results_in_words():
    assert explain.wins_if("under", 1.5, "assists") == "0 or 1 assists"
    assert explain.wins_if("under", 0.5, "assists") == "0 assists"
    assert explain.wins_if("under", 24.5, "points") == "24 or fewer points"
    assert explain.wins_if("over", 24.5, "points") == "25 or more points"
    assert explain.wins_if("over", 5, "assists") == "6 or more assists (exactly 5 is refunded)"
    assert explain.wins_if("under", 5, "assists") == "4 or fewer assists (exactly 5 is refunded)"


def test_note_when_the_average_is_on_the_other_side_of_the_line():
    note = explain.average_note
    assert note("under", 1.5, 1.2, 0.6, 0.6) is None and note("over", 1.5, 1.8, 0.6, 0.6) is None
    assert "big games pull it up" in note("under", 1.5, 1.77, 0.537, 0.537)
    assert "corrected" in note("under", 24.5, 25.0, 0.54, 0.48)          # only the recalibration makes it an under
    assert "more likely to lose" in note("under", 1.5, 1.9, 0.48, 0.48)
    unknown = note("under", 1.5, 1.8, 0.54, None)                        # no raw probability: claim no cause
    assert "big games" not in unknown and "corrected" not in unknown


def test_factor_against_the_bet_is_marked_and_not_sold_as_a_reason():
    glm = SimpleNamespace(_transform=lambda row: np.array([[1.0, 1.0]]), terms_=["min_ewm4", "tm_out_min"],
                          params_=np.array([0.35, -0.06]))
    row = pd.DataFrame({"min_ewm4": [35.6], "tm_out_min": [20.0]})
    adj = explain.glm_adjustments(glm, row, "ast", "under")
    assert [(a["effect_pct"] > 0, a["supports_bet"]) for a in adj] == [(True, False), (False, True)]
    nobody_out = explain.glm_adjustments(glm, row.assign(tm_out_min=0.0), "ast", "under")
    assert nobody_out[1]["factor"] == "no rotation teammates listed out"
    text = explain.template({**FACTS, "side": "under", "largest_adjustments": adj})
    assert "Against it: projected minutes" in text and "For the bet: rotation minutes" in text


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        assert kw["model"] == "claude-sonnet-5-5"
        body = json.dumps({"explanations": [{"bet_id": "b1", "text": self.text}]})
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=body)])


def test_llm_text_used_only_when_numbers_check_out():
    good = explain.explain_all([FACTS], client=FakeLLM("Over 24.5: model 61.2% vs market 51.0%."))
    assert good["b1"][1] == "llm"
    bad = explain.explain_all([FACTS], client=FakeLLM("Over 24.5: he scored 40 last night."))
    assert bad["b1"][1] == "template"


def test_bets_the_llm_skips_get_a_template_and_a_warning(caplog):
    out = explain.explain_all([FACTS, {**FACTS, "bet_id": "b2"}], client=FakeLLM("Over 24.5: model 61.2%."))
    assert (out["b1"][1], out["b2"][1]) == ("llm", "template")
    assert "1 of 2 bets" in caplog.text


# ------------------------------------------------------------------ scorer
def _bet(con, bet_id, side, line, odds, stake, dry=False, market_p=0.5):
    row = {c: None for c in con.execute("SELECT * FROM paper_bets LIMIT 0").df().columns}
    row.update(bet_id=bet_id, run_id="r", dry_run=dry, placed_at=NOW, game_id="0022600001", tip_utc=TIP,
               player_id=7, player_name="P", stat="pts", market="player_points", source="s", book="fd",
               event_id="e", source_player_id=f"p-{bet_id}", line=line, side=side, odds_american=odds,
               odds_decimal=1 + 100 / 110, stake=stake, market_p=market_p, status="open")
    db.upsert(con, "paper_bets", pd.DataFrame([row]))


def _game(con, status=3):
    con.execute("INSERT OR REPLACE INTO games VALUES ('0022600001','2026-27','2026-11-27',?,'NYK','MIA',?, now()::TIMESTAMP)",
                [TIP, status])


def test_settle_won_lost_push_void_ledger_and_clv(con):
    _game(con)
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, pts, reb, ast) "
                "VALUES ('0022600001', 7, '2026-11-27', 25, 5, 5)")
    bankroll.ensure_started(con, 1000.0)
    _bet(con, "won", "over", 24.5, -110, 10)
    _bet(con, "lost", "under", 24.5, -110, 10)
    _bet(con, "push", "over", 25.0, -110, 10)
    _bet(con, "dry", "over", 24.5, -110, 10, dry=True)
    # closing line for the 'won' bet moved to 25.5 (in the over's favour)
    db.upsert(con, "prop_lines", pd.DataFrame([dict(
        source="s", book="fd", event_id="e", start_utc=TIP, home_team="h", away_team="a", home_abbr="NYK",
        away_abbr="MIA", source_player_id="p-won", player_name="P", player_key="p", market="player_points",
        line=25.5, is_main_line=True, over_american=-110, under_american=-110, over_decimal=1.9, under_decimal=1.9,
        price_updated_at=TIP, seen_at=datetime(2026, 11, 28, 0, 20), run_label="close")]))
    res = scorer.settle(con, datetime(2026, 11, 28, 6, 0)).set_index("bet_id")
    assert res.loc["won", "status"] == "won" and np.isclose(res.loc["won", "pnl"], 9.09)
    assert res.loc["lost", "status"] == "lost" and res.loc["lost", "pnl"] == -10
    assert res.loc["push", "status"] == "push" and res.loc["push", "pnl"] == 0
    assert res.loc["won", "line_move"] == 1.0
    assert np.isclose(bankroll.balance(con), 1000 + 9.09 - 10)      # dry bet never touches the ledger
    assert scorer.settle(con, datetime(2026, 11, 28, 6, 0)).empty     # idempotent


def test_dnp_is_void_but_only_once_box_score_exists(con):
    _game(con)
    _bet(con, "x", "over", 24.5, -110, 10)
    assert scorer.settle(con, datetime(2026, 11, 28, 6, 0)).empty    # no box score yet: wait
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, pts) VALUES ('0022600001', 99, '2026-11-27', 3)")
    assert scorer.settle(con, datetime(2026, 11, 28, 6, 0)).iloc[0]["status"] == "void"


# ------------------------------------------------------------------ learning loop
class ConstModel:
    def __init__(self, mu):
        self.mu = mu

    def fit(self, train, stat):
        pass

    def predict(self, df, stat):
        return D.poisson(np.full(len(df), self.mu), D.STAT_MAX[stat])


def _learn_feats(n=4000):
    rng = np.random.default_rng(0)
    d = pd.date_range("2025-10-20", periods=n, freq="h")
    return pd.DataFrame({"game_date": d, "game_id": [f"g{i}" for i in range(n)], "player_id": rng.integers(0, 50, n),
                         "pts": rng.poisson(20, n), "pts_l15": 20.0, "min_ewm4": 30.0, "games_szn": 10, "is_warmup": 0})


@pytest.fixture
def fake_registry(monkeypatch, tmp_path, con):
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(registry, "load_groups", lambda con: {})
    models = {"lgbm": 20.0, "glm": 20.0}
    monkeypatch.setattr(registry, "build", lambda t, g, cfg=None: ConstModel(models[t] if not cfg else models["glm"]))
    return models


def test_worse_challenger_is_never_promoted(con, fake_registry):
    feats = _learn_feats()
    v = registry.train_and_register(con, feats, "pts", "lgbm")
    registry.set_champion(con, v, "init")
    fake_registry["glm"] = 14.0  # much worse than the true mean of 20
    out = retrain.challenge(con, feats, "pts", challengers=[("glm", {})])
    assert out["decision"] == "refreshed"
    champ = con.execute("SELECT model_type FROM model_registry WHERE stat='pts' AND status='champion'").fetchone()
    assert champ == ("lgbm",)


def test_clearly_better_challenger_is_promoted(con, fake_registry):
    feats = _learn_feats()
    fake_registry["lgbm"] = 14.0  # bad champion
    v = registry.train_and_register(con, feats, "pts", "lgbm")
    registry.set_champion(con, v, "init")
    fake_registry["glm"] = 20.0
    out = retrain.challenge(con, feats, "pts", challengers=[("glm", {})])
    assert out["decision"] == "promoted"
    assert con.execute("SELECT count(*) FROM changelog WHERE detail LIKE 'promoted%'").fetchone()[0] == 1


def test_recalibration_needs_data_and_must_help(con, monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path)
    assert recalibrate.fit(con, "pts")["decision"] == "skipped"
    rng = np.random.default_rng(0)
    n = 5000
    p_model = rng.uniform(0.2, 0.8, n)
    true_p = 0.5 + (p_model - 0.5) * 0.3  # model is badly over-confident
    went = rng.uniform(size=n) < true_p
    df = pd.DataFrame({"p_raw": p_model, "went_over": went.astype(float),
                       "game_date": pd.date_range("2026-01-01", periods=n, freq="h")})
    monkeypatch.setattr(recalibrate, "settled_predictions", lambda con, stat: df)
    out = recalibrate.fit(con, "pts")
    assert out["decision"] == "activated" and out["ci"][1] < 0
    assert recalibrate.active(con, "pts") is not None


def test_retrospective_waits_for_enough_bets(con):
    assert retrospective.run(con, client=object())["decision"] == "skipped"


# ------------------------------------------------------------------ graph end to end
@pytest.fixture
def slate(con, monkeypatch, tmp_path):
    monkeypatch.setattr(graph, "CHECKPOINTS", tmp_path / "ck.sqlite")
    monkeypatch.setattr(nodes, "RUN_DIR", tmp_path / "agent")
    monkeypatch.setattr(reporting, "REPORT_DIR", tmp_path / "reports")
    _game(con, status=1)
    con.execute("INSERT INTO player_games (game_id, player_id, game_date, player_name, player_key, team_abbr, min) "
                "VALUES ('0022500999', 7, '2026-11-20', 'Jalen Brunson', 'jalenbrunson', 'NYK', 34)")
    db.upsert(con, "prop_lines", pd.DataFrame([dict(
        source="sharpapi", book="fanduel", event_id="e", start_utc=TIP, home_team="h", away_team="a",
        home_abbr="NYK", away_abbr="MIA", source_player_id="jb", player_name="Jalen Brunson",
        player_key="jalenbrunson", market="player_points", line=24.5, is_main_line=True, over_american=-110,
        under_american=-110, over_decimal=1.91, under_decimal=1.91, price_updated_at=NOW,
        seen_at=datetime(2026, 11, 27, 23, 20), run_label="pick")]))
    feats = pd.DataFrame([{"game_id": "0022600001", "player_id": 7, "player_name": "Jalen Brunson",
                           "player_key": "jalenbrunson", "team_abbr": "NYK", "opp_abbr": "MIA", "tip_utc": TIP,
                           "min_ewm4": 34.0, "own_status_code": 0, "pts_ewm12": 27.0, "pts_l5": 28.0,
                           "pts_szn": 26.5, "tag_scoring": 2, "report_ok": 1}])

    def fake_build(state, runtime):
        p = nodes._dir(state) / "features.parquet"
        feats.to_parquet(p)
        return {"features_path": str(p)}

    monkeypatch.setattr(nodes, "build_features", fake_build)
    monkeypatch.setattr(registry, "champion", lambda con, stat: ("pts-test", ConstModel(26.5)))
    monkeypatch.setattr(registry, "explainer", lambda con, stat: None)
    return con


def test_agent_graph_places_explained_paper_bet(slate):
    ctx = nodes.AgentContext(con=slate, fetch=False, explain_client=FakeLLM("unused"))
    out = graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="manual", now_utc=NOW)
    assert out["n_lines"] == 1 and out["n_predictions"] == 1 and len(out["bet_ids"]) == 1
    b = slate.execute("SELECT side, stake, status, explanation, model_version FROM paper_bets").fetchone()
    assert b[0] == "over" and 0 < b[1] <= 20 and b[2] == "open" and b[3] and b[4] == "pts-test"
    assert open(out["report_path"], encoding="utf-8").read().count("Jalen Brunson") >= 2


def test_second_run_on_the_same_slate_places_no_duplicate_bets(slate):
    ctx = nodes.AgentContext(con=slate, fetch=False, explain_client=FakeLLM("unused"))
    first, second = (graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="manual", now_utc=NOW) for _ in range(2))
    assert first["run_id"] != second["run_id"] and len(first["bet_ids"]) == 1 and second["bet_ids"] == []
    assert slate.execute("SELECT count(*) FROM paper_bets").fetchone()[0] == 1


def test_a_player_gets_one_bet_per_game_across_stats_and_runs(slate, monkeypatch):
    """Two stats of one player have an edge: one is bet, the other says why not, and a later run doesn't bet it either."""
    from propscout import export
    slate.execute("INSERT INTO prop_lines SELECT * REPLACE ('player_assists' AS market) FROM prop_lines")
    ctx = nodes.AgentContext(con=slate, fetch=False, explain_client=FakeLLM("unused"))
    first, second = (graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="manual", now_utc=NOW) for _ in range(2))
    assert first["n_predictions"] == 2 and len(first["bet_ids"]) == 1 and second["bet_ids"] == []
    monkeypatch.setattr(export.config, "DATA_DIR", nodes.RUN_DIR.parent)
    d = export.decisions(slate, first["run_id"])
    assert [r["decision"] for r in d] == ["bet", "pass"]
    assert d[1]["reason"].startswith("Another bet on this player in this game")
    assert {r["reason"] for r in export.decisions(slate, second["run_id"])} == {d[1]["reason"]}


def test_a_practice_bet_does_not_block_a_real_one(slate):
    for dry in (True, False):
        ctx = nodes.AgentContext(con=slate, fetch=False, dry_run=dry, explain_client=FakeLLM("unused"))
        out = graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="dry" if dry else "manual", now_utc=NOW)
        assert len(out["bet_ids"]) == 1


def test_failed_run_resumes_without_duplicate_bets(slate, monkeypatch):
    calls = {"n": 0}
    real = nodes.explain_bets

    def flaky(state, runtime):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("explain service down")
        return real(state, runtime)

    monkeypatch.setattr(nodes, "explain_bets", flaky)
    ctx = nodes.AgentContext(con=slate, fetch=False, explain_client=FakeLLM("unused"))
    with pytest.raises(RuntimeError):
        graph.run_agent(ctx, slate_date=date(2026, 11, 27), run_type="manual", now_utc=NOW)
    run_id = slate.execute("SELECT run_id FROM paper_bets").fetchone()[0]
    out = graph.run_agent(ctx, resume=run_id)
    assert out["report_path"]
    assert slate.execute("SELECT count(*) FROM paper_bets").fetchone()[0] == 1
    assert slate.execute("SELECT explanation IS NOT NULL FROM paper_bets").fetchone()[0]


def test_model_file_finds_models_by_name_after_moving_machines():
    from propscout.learn import registry
    win = r"C:\Users\someone\proj\propscout\data\models\pts-lgbm-1.joblib"
    assert registry.model_file(win) == registry.MODEL_DIR / "pts-lgbm-1.joblib"
    assert registry.model_file("/var/lib/old/models/pts-lgbm-1.joblib") == registry.MODEL_DIR / "pts-lgbm-1.joblib"
    assert registry.model_file("pts-lgbm-1.joblib") == registry.MODEL_DIR / "pts-lgbm-1.joblib"


def test_public_demo_drops_sportsbook_prices(tmp_path):
    import json
    from propscout import public_demo
    src = tmp_path / "export"; (src / "players").mkdir(parents=True)
    (src / "meta.json").write_text(json.dumps({"bankroll": 1000}))
    (src / "players" / "1.json").write_text(json.dumps(
        {"bets": [{"line": 12.5, "odds_american": -108, "close_odds_american": -115, "market_p": 0.486}],
         "predictions": [{"over_american": -110, "under_american": -110, "line": 24.5}]}))
    (src / "today.json").write_text(json.dumps({"run": {"report_path": "/srv/x.md"}, "decisions": [{"odds": -120, "edge": 0.1}]}))
    out = tmp_path / "public" / "data"
    assert public_demo.publish(out, src) == 3
    text = "".join(f.read_text() for f in out.rglob("*.json"))
    for k in ("odds", "american", "report_path"):
        assert k not in text
    assert json.loads((out / "players" / "1.json").read_text())["bets"][0] == {"line": 12.5, "market_p": 0.49}  # rounded: the exact chance gives the price away
