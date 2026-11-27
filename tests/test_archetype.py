"""Archetype axis: leakage-safe profiles, families, and a stable dashboard layout."""
import numpy as np
import pandas as pd

from propscout.features.roles import cluster


def _games(n=6):
    return pd.DataFrame({
        "player_id": 1, "min": [30.0] * n, "fga": 10.0, "fg3a": 4.0, "fta": 2.0, "pts": [10.0 * (i + 1) for i in range(n)],
        "ast": 3.0, "tov": 1.0, "oreb": 1.0, "dreb": 4.0, "stl": 1.0, "blk": 0.5, "pf": 2.0,
        "usg_num": 12.0, "usg_min": 6.0, "starter_f": [1.0, 0.0] * (n // 2),
    })


def test_profiles_never_see_the_current_game():
    df = _games()
    p = cluster.profiles(df)
    assert np.isnan(p.loc[0, "ts"])                     # no history before the first game
    assert p.loc[1, "ts"] == 10.0 / (2 * (10 + 0.44 * 2))  # only game 0
    assert p.loc[1, "mpg"] == 30.0 and p.loc[2, "start_rate"] == 0.5
    df2 = df.copy()
    df2.loc[3, "pts"] = 999.0                           # changing game 3 changes nothing at or before it
    assert cluster.profiles(df2).loc[:3, "ts"].equals(p.loc[:3, "ts"])


def test_families_cover_every_tag_and_are_deterministic():
    rng = np.random.default_rng(0)
    means = np.vstack([rng.normal(c, 0.1, size=(3, 4)) for c in (0, 5, 10)])  # 9 tags in 3 obvious groups
    f1, f2 = cluster.families(means, 3), cluster.families(means, 3)
    assert f1 == f2 and len(f1) == 9 and sorted(set(f1)) == [0, 1, 2]
    assert f1[:3] == [0, 0, 0] and len(set(f1[3:6])) == 1 and len(set(f1[6:])) == 1
    assert cluster.axis_families("scoring", {}) is None  # only the archetype axis has families


def test_similarity_map_is_aligned_to_the_previous_layout():
    from propscout import export
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(60, 5))
    ids = np.arange(60)
    first = export._similarity_map(Z, ids)
    prev = {int(i): (float(x), float(y)) for i, (x, y) in zip(ids, first)}
    # the same input again, aligned onto the first layout, lands where it was
    again = export._similarity_map(Z, ids, prev)
    assert np.allclose(again, first, atol=1e-6)
    # a rotated, mirrored previous layout pulls the new one into that orientation
    R = np.array([[0.0, -1.0], [-1.0, 0.0]])
    turned = {k: tuple(np.array(v) @ R) for k, v in prev.items()}
    aligned = export._similarity_map(Z, ids, turned)
    assert np.allclose(aligned, first @ R, atol=1e-6)
