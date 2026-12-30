"""Paper-betting policy: which model leans become (simulated) bets, and how big.

PAPER BETS ONLY. Nothing here places a real wager; stakes are units of a virtual
bankroll so the model's edge can be measured honestly (ROI, CLV) at real logged
prices. A bet needs a clear edge over the no-vig market, positive expected value
at the offered odds, and a sane situation (rotation player, not listed
questionable or worse).
Stakes are fractional Kelly with per-bet and per-day caps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..eval.market import american_to_decimal


@dataclass(frozen=True)
class Policy:
    version: str = "v2.1"  # v2: injury report required, edge capped; v2.1: one bet per player per game
    min_edge: float = 0.04          # model P(side) - no-vig market P(side)
    max_edge: float = 0.15          # bigger "edges" mostly mean the market knows something we don't
    require_report: bool = True     # the team's injury report must be in force at the cutoff
    min_ev: float = 0.02            # expected profit per unit staked at the offered price
    kelly_frac: float = 0.25        # quarter Kelly
    max_bet_frac: float = 0.02      # of bankroll, per bet
    max_day_frac: float = 0.10      # of bankroll, all bets on one slate
    p_min: float = 0.08
    p_max: float = 0.92
    min_proj_minutes: float = 20.0
    max_own_status: int = 2         # 0 none, 1 available, 2 probable; questionable+ is skipped
    max_overround: float = 0.12
    min_stake: float = 1.0
    start_bankroll: float = 1000.0

    def as_dict(self) -> dict:
        return asdict(self)


# v3 (shadow): edges are measured from the market-anchored probability, so they are
# small; a bet also needs its segment (archetype family x stat) to have beaten the
# market out of sample (learn/anchor.py). With no eligible segment it bets nothing.
POLICY_V3 = Policy(version="v3-shadow", min_edge=0.02, max_edge=0.10, min_ev=0.0)


def candidates(preds: pd.DataFrame, policy: Policy, p_col: str = "p_over_model",
               require_segment: bool = False) -> pd.DataFrame:
    """Both sides of every prediction, with edge, EV and Kelly fraction; filters applied.
    p_col picks the probability to trust; require_segment keeps only eligible segments (v3)."""
    if preds.empty:
        return preds
    if require_segment:
        preds = preds[preds.get("segment_eligible", pd.Series(False, index=preds.index)).fillna(False).astype(bool)]
        if preds.empty:
            return preds
    rows = []
    for side in ("over", "under"):
        s = preds.copy()
        s["side"] = side
        s["model_p"] = s[p_col] if side == "over" else 1 - s[p_col]
        s["market_p"] = s["p_over_fair"] if side == "over" else 1 - s["p_over_fair"]
        s["odds_american"] = s["over_american"] if side == "over" else s["under_american"]
        rows.append(s)
    c = pd.concat(rows, ignore_index=True)
    c["odds_decimal"] = american_to_decimal(c["odds_american"])
    b = c["odds_decimal"] - 1
    c["edge"] = c["model_p"] - c["market_p"]
    c["ev"] = c["model_p"] * b - (1 - c["model_p"])
    c["kelly_f"] = np.clip((b * c["model_p"] - (1 - c["model_p"])) / b, 0, None)
    report = c["report_ok"].fillna(0).astype(bool) if "report_ok" in c else pd.Series(False, index=c.index)
    ok = ((c["edge"] >= policy.min_edge) & (c["edge"] <= policy.max_edge) & (c["ev"] >= policy.min_ev)
          & (report | (not policy.require_report))
          & c["model_p"].between(policy.p_min, policy.p_max)
          & (c["min_ewm4"].fillna(0) >= policy.min_proj_minutes)
          & (c["own_status_code"].fillna(0) <= policy.max_own_status)
          & (c["overround"] <= policy.max_overround))
    return c[ok].copy()


def select(cands: pd.DataFrame, bankroll: float, already_staked_today: float, policy: Policy,
           already_bet: set[tuple] = frozenset()) -> pd.DataFrame:
    """One bet per player per game: the best-EV stat, side and book whose stake reaches the minimum.
    A player's stats are related (PRA contains points), so a second bet often overlaps with the first.
    already_bet holds the (game_id, player_id) pairs that have a bet. Size by fractional Kelly, cap
    per bet, then trim lowest-EV bets so the slate stays within the daily cap."""
    if cands.empty or bankroll <= 0:
        return cands.iloc[0:0]
    c = cands.sort_values("ev", ascending=False)
    c["stake"] = np.minimum(policy.kelly_frac * c["kelly_f"], policy.max_bet_frac) * bankroll
    c["stake"] = c["stake"].round(2)
    c = c[c["stake"] >= policy.min_stake].drop_duplicates(["game_id", "player_id"])
    c = c[np.array([(g, p) not in already_bet for g, p in zip(c["game_id"], c["player_id"])], dtype=bool)]
    room = max(0.0, policy.max_day_frac * bankroll - already_staked_today)
    keep = c["stake"].cumsum() <= room + 1e-9
    return c[keep].copy()
