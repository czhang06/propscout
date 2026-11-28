"""Explanations for each paper bet.

Facts come from code: the bet's numbers, the player's recent averages, which
rotation teammates are listed out, the role matchup, and the GLM's largest
adjustments for this game (coefficient x standardised value, shown as % change in
the expected stat vs an average game). Claude only turns those facts into one or
two plain sentences. Every number in its text must appear in the facts; if not,
the bet gets a template explanation instead. The LLM never invents numbers.
"""
from __future__ import annotations

import json
import logging
import re

import anthropic
import numpy as np
import pandas as pd

from ..models.regression import design_columns

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5-5"
ADJUSTMENT_GROUPS = ("minutes", "context", "pace", "opponent", "opp_by_role", "injuries", "comparables")
LABELS = {
    "tm_out_min": "rotation minutes of teammates listed out", "exp_usg_boost": "his usage response to absences",
    "exp_min_boost": "his minutes response to absences", "own_status_code": "his own injury-report status",
    "proj_pace": "projected game pace", "min_ewm4": "projected minutes", "min_szn": "season minutes",
    "min_std10": "minutes volatility", "starter_rate10": "recent starter rate", "days_since_last": "days since last game",
    "rest_days": "rest days", "b2b": "back-to-back", "three_in_four": "3 games in 4 nights", "is_home_i": "home game",
    "travel_km": "travel distance", "altitude": "playing at altitude", "is_playoffs": "playoffs",
    "opp_allowed_pts100_ewm": "opponent points allowed per 100", "opp_allowed_reb100_ewm": "opponent rebounds allowed per 100",
    "opp_own_reb100_ewm": "opponent's own rebounding", "opp_allowed_ast100_ewm": "opponent assists allowed per 100",
    "opp_scoring_pts_r36_soft": "how this opponent defends his scoring role",
    "opp_rebounding_reb_r36_soft": "how this opponent defends his rebounding role",
    "opp_playmaking_ast_r36_soft": "how this opponent defends his playmaking role",
    "comp_opp_pts_r36": "similar players' scoring vs this opponent", "comp_opp_reb_r36": "similar players' rebounding vs this opponent",
    "comp_opp_ast_r36": "similar players' assists vs this opponent",
}
STAT_NAME = {"pts": "points", "reb": "rebounds", "ast": "assists", "pra": "points+rebounds+assists"}
ROLE_AXIS = {"pts": "scoring", "reb": "rebounding", "ast": "playmaking", "pra": "scoring"}
SYSTEM = """You write one- or two-sentence explanations for PropScout's paper bets on NBA player props \
(simulated stakes used to measure a model; nobody is wagering). For each bet you get facts computed by code.

Rules:
- Use only numbers that appear in the facts, written exactly as given. Never compute or invent a number.
- Lead with the side and the main reason, then the confidence (model probability vs market).
- Mention at most three factors, the ones with the largest adjustments.
- Plain, neutral language. No hype, no advice to bet, no guarantees."""


def glm_adjustments(glm, row: pd.DataFrame, stat: str, top: int = 3) -> list[dict]:
    """Largest non-form GLM terms for one row: (label, raw value, % effect on the expectation)."""
    if glm is None:
        return []
    z = glm._transform(row)[0]
    contrib = dict(zip(glm.terms_, glm.params_ * z))
    groups = design_columns(stat)
    allowed = {c for g in ADJUSTMENT_GROUPS for c in groups.get(g, [])}
    items = [(t, v) for t, v in contrib.items() if t in allowed and t in row.columns and pd.notna(row[t].iloc[0])]
    items.sort(key=lambda kv: -abs(kv[1]))
    out = []
    for t, c in items[:top]:
        raw = float(row[t].iloc[0])
        out.append({"factor": LABELS.get(t, t), "value": round(raw, 1),
                    "effect_pct": round(100 * (np.exp(c) - 1), 1)})
    return out


def facts_for(bet: pd.Series, feat_row: pd.DataFrame, glm, out_teammates: list[str],
              tag_names: dict[tuple[str, int], str]) -> dict:
    stat = bet["stat"]
    axis = ROLE_AXIS[stat]
    tag = feat_row.get(f"tag_{axis}")
    tag_id = int(tag.iloc[0]) if tag is not None and pd.notna(tag.iloc[0]) else -1
    f = {
        "bet_id": bet["bet_id"], "player": bet["player_name"], "team": bet["team_abbr"], "opponent": bet["opp_abbr"],
        "stat": STAT_NAME.get(stat, stat), "side": bet["side"], "line": float(bet["line"]),
        "odds": int(bet["odds_american"]), "model_expected": round(float(bet["model_mean"]), 1),
        "model_prob_pct": round(100 * float(bet["model_p"]), 1), "market_prob_pct": round(100 * float(bet["market_p"]), 1),
        "edge_pct": round(100 * float(bet["edge"]), 1),
        "recent_avg_weighted": round(float(feat_row[f"{stat}_ewm12"].iloc[0]), 1),
        "last5_avg": round(float(feat_row[f"{stat}_l5"].iloc[0]), 1),
        "season_avg": round(float(feat_row[f"{stat}_szn"].iloc[0]), 1) if pd.notna(feat_row[f"{stat}_szn"].iloc[0]) else None,
        "projected_minutes": round(float(feat_row["min_ewm4"].iloc[0]), 1),
        "teammates_out": out_teammates,
        "role": tag_names.get((axis, tag_id)),
        "largest_adjustments": glm_adjustments(glm, feat_row, stat),
    }
    return f


# ------------------------------------------------------------------ number guard
def _allowed_numbers(facts: dict) -> set[str]:
    nums: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            for v in (x, abs(x)):
                nums.add(f"{v:g}")
                nums.add(f"{v:.1f}")
                nums.add(str(int(round(v))))
        elif isinstance(x, str):
            nums.update(re.findall(r"\d+(?:\.\d+)?", x))
    walk(facts)
    return nums


# Numbers that are part of a label, not a statistic ("last-5 average", "per-36", "3-in-4").
_LABELS = re.compile(r"\blast[- ](?:3|5|10|15)\b|\bper[- ](?:36|100)\b|\b3[- ]in[- ]4\b|\b(?:3|5|10|15)-game\b", re.I)


def numbers_ok(text: str, facts: dict) -> bool:
    allowed = _allowed_numbers(facts)
    return all(n in allowed for n in re.findall(r"\d+(?:\.\d+)?", _LABELS.sub(" ", text)))


def template(f: dict) -> str:
    adj = ", ".join(f"{a['factor']} ({a['effect_pct']:+g}%)" for a in f["largest_adjustments"][:2])
    out = f" Teammates out: {', '.join(f['teammates_out'])}." if f["teammates_out"] else ""
    return (f"{f['side'].title()} {f['line']:g} {f['stat']}: the model expects {f['model_expected']:g} "
            f"(recent weighted average {f['recent_avg_weighted']:g}) and gives {f['model_prob_pct']:g}% vs the "
            f"market's {f['market_prob_pct']:g}%.{(' Main adjustments: ' + adj + '.') if adj else ''}{out}")


# ------------------------------------------------------------------ LLM
def _schema() -> dict:
    item = {"type": "object", "properties": {"bet_id": {"type": "string"}, "text": {"type": "string"}},
            "required": ["bet_id", "text"], "additionalProperties": False}
    return {"type": "object", "properties": {"explanations": {"type": "array", "items": item}},
            "required": ["explanations"], "additionalProperties": False}


def explain_all(facts: list[dict], client: anthropic.Anthropic | None = None) -> dict[str, tuple[str, str]]:
    """{bet_id: (text, source)} with source 'llm' or 'template'."""
    out = {f["bet_id"]: (template(f), "template") for f in facts}
    if not facts:
        return out
    try:
        client = client or anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": _schema()}},
            messages=[{"role": "user", "content": "Facts for each bet (JSON):\n" + json.dumps(facts, indent=1)}],
        )
        if resp.stop_reason in ("refusal", "max_tokens"):
            log.warning("explanations not usable (stop_reason=%s); using templates", resp.stop_reason)
            return out
        data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    except (anthropic.APIError, StopIteration, json.JSONDecodeError) as e:
        log.warning("explanation call failed (%s); using templates", e)
        return out
    by_id = {f["bet_id"]: f for f in facts}
    for e in data.get("explanations", []):
        f = by_id.get(e.get("bet_id"))
        if f is None:
            continue
        if numbers_ok(e["text"], f):
            out[f["bet_id"]] = (e["text"].strip(), "llm")
        else:
            log.warning("explanation for %s used a number not in its facts; using template", f["bet_id"])
    return out
