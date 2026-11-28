"""LLM tag labelling (with a fake client) and the human review/override flow."""
import json
from datetime import date
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from propscout.features.roles import cluster, llm_label, review


@pytest.fixture
def roles_model(tmp_path, monkeypatch):
    """A tiny fitted model for one axis, saved where the code looks for it."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0.5, 3.0], 0.2, (40, 2)), rng.normal([3.5, 8.5], 0.3, (40, 2)),
                   rng.normal([1.5, 5.5], 0.2, (40, 2))])
    m = cluster._fit_axis(X, ["oreb36", "dreb36"])
    models = {"version": "vtest", "axes": {"rebounding": m}}
    path = tmp_path / "roles.joblib"
    joblib.dump(models, path)
    monkeypatch.setattr(cluster, "MODEL_PATH", path)
    monkeypatch.setattr(cluster, "VERSION", "vtest")
    return models


@pytest.fixture
def players(con):
    rows = [(i, f"Player {i}", f"player{i}") for i in range(3)]
    df = pd.DataFrame([{"game_id": f"g{i}", "player_id": pid, "player_name": n, "player_key": k,
                        "game_date": date(2025, 1, 1)} for i, (pid, n, k) in enumerate(rows)])
    con.register("_p", df)
    con.execute("INSERT INTO player_games (game_id, player_id, player_name, player_key, game_date) "
                "SELECT game_id, player_id, player_name, player_key, game_date FROM _p")
    return rows


class FakeClient:
    def __init__(self, k):
        self.calls = 0
        self.k = k
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        assert kw["model"] == "claude-sonnet-5-5" and kw["output_config"]["format"]["type"] == "json_schema"
        tags = [{"tag_id": t, "name": f"name {t}", "description": "d", "prop_implications": "p",
                 "misplaced": [{"player": "Player 1", "suggested_tag_id": 2, "reason": "r"}] if t == 0 else []}
                for t in range(self.k)]
        return SimpleNamespace(stop_reason="end_turn", stop_details=None,
                               content=[SimpleNamespace(type="text", text=json.dumps({"tags": tags}))])


def test_schema_is_strict():
    s = llm_label._schema()
    assert s["additionalProperties"] is False
    tag = s["properties"]["tags"]["items"]
    assert tag["additionalProperties"] is False and set(tag["required"]) == set(tag["properties"])


def test_label_caches_and_stores_flags(con, roles_model, players, monkeypatch):
    prof = pd.DataFrame({"player_id": [0, 1, 2], "player_name": [p[1] for p in players],
                         "oreb36": [0.5, 3.6, 1.5], "dreb36": [3.0, 8.4, 5.5],
                         **{c: 1.0 for c in ["min_pg", "pts_pg", "reb_pg", "ast_pg", "fg3m_pg", "pts_cv"]}})
    monkeypatch.setattr(llm_label, "season_profiles", lambda con, season: prof)
    monkeypatch.setattr(llm_label, "AXIS_PURPOSE", {"rebounding": "rebounds"})
    fake = FakeClient(roles_model["axes"]["rebounding"]["k"])
    assert llm_label.label_roles(con, season="x", client=fake) == {"rebounding": "labelled"}
    assert llm_label.label_roles(con, season="x", client=fake) == {"rebounding": "cached"}
    assert fake.calls == 1
    flags = con.execute("SELECT player_name, suggested_tag FROM role_flags").fetchall()
    assert flags == [("Player 1", 2)]
    assert llm_label.tag_names(con, "vtest")[("rebounding", 0)] == "name 0"


def test_rename_wins_and_override_applies_from_date(con, roles_model, players):
    con.execute("INSERT INTO role_labels VALUES ('vtest','rebounding',0,'llm name','d','p','m','h', now()::TIMESTAMP)")
    review.rename(con, "rebounding", 0, "my name")
    assert llm_label.tag_names(con, "vtest")[("rebounding", 0)] == "my name"
    with pytest.raises(ValueError):
        review.rename(con, "rebounding", 9, "x")
    review.move(con, "Player 2", "rebounding", 1, effective_from=date(2025, 3, 1))
    df = pd.DataFrame({"player_id": [2, 2, 1], "game_date": pd.to_datetime(["2025-02-01", "2025-03-02", "2025-03-02"])})
    tags = review.apply_overrides(con, df, pd.DataFrame({"tag_rebounding": [0, 0, 0]}))
    assert tags["tag_rebounding"].tolist() == [0, 1, 0]  # only player 2, only from the override date


def test_soft_tags_sum_to_one_and_match_hard_tag(roles_model):
    m = roles_model["axes"]["rebounding"]
    prof = pd.DataFrame({"oreb36": [0.5, 3.5, 1.5, 2.5, np.nan], "dreb36": [3.0, 8.5, 5.5, 7.0, 4.0],
                         "prof_min": [500, 500, 500, 500, 500]})
    t = cluster.assign(prof, {"axes": {"rebounding": m}})
    p = t[cluster.soft_cols(t, "rebounding")]
    assert np.allclose(p.iloc[:4].sum(axis=1), 1.0)
    assert (p.iloc[:4].to_numpy().argmax(axis=1) == t["tag_rebounding"].iloc[:4]).all()
    assert t["tag_rebounding"].iloc[4] == -1 and p.iloc[4].isna().all()  # missing profile -> unknown
    # ids are ordered by the first feature's centre, so the lowest-oreb player gets tag 0
    assert t["tag_rebounding"].iloc[0] == 0 and t["tag_rebounding"].iloc[1] == m["k"] - 1


def test_override_sets_soft_tags_one_hot(con, roles_model, players):
    review.move(con, "Player 2", "rebounding", 1, effective_from=date(2025, 1, 1))
    df = pd.DataFrame({"player_id": [2], "game_date": pd.to_datetime(["2025-02-01"])})
    tags = pd.DataFrame({"tag_rebounding": [0], "p_rebounding_0": [0.9], "p_rebounding_1": [0.1], "p_rebounding_2": [0.0]})
    out = review.apply_overrides(con, df, tags)
    assert out.iloc[0].tolist() == [1, 0.0, 1.0, 0.0]


def test_comparables_exclude_self_and_rank_by_distance():
    from propscout.features.roles import comparables
    rng = np.random.default_rng(1)
    prof = pd.DataFrame(rng.normal(size=(30, len(comparables.FEATURES))), columns=comparables.FEATURES)
    prof["player_id"] = range(30)
    nb = comparables.neighbours(prof, k=5)
    assert (nb["player_id"] != nb["comp_id"]).all()
    assert nb.groupby("player_id").size().eq(5).all()
    assert nb.groupby("player_id")["dist"].apply(lambda d: d.is_monotonic_increasing).all()
