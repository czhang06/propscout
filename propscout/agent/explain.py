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
import math
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..models.regression import design_columns

if TYPE_CHECKING:  # slow to import, so loaded only when a call is made
    import anthropic

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5-5"
TIMEOUT_S = 90.0  # per try; the tick is waiting, and a template is always available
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
- Lead with the side and what makes it win (bet_wins_if), with the model's chance of that against the market's.
- If average_note is present, include its point: the average alone would suggest the other side.
- Mention at most two factors from largest_adjustments. Factors with supports_bet false are reasons against the bet: \
never present them as reasons for it. Leave them out, or say plainly that they point the other way.
- Plain, neutral language. No hype, no advice to bet, no guarantees."""


def wins_if(side: str, line: float, stat_name: str) -> str:
    """The results that win the bet, in words: under 1.5 -> '0 or 1 assists'."""
    push = f" (exactly {line:g} is refunded)" if line == int(line) else ""
    if side == "over":
        return f"{math.floor(line) + 1} or more {stat_name}{push}"
    top = math.ceil(line) - 1
    return f"{ {0: '0', 1: '0 or 1'}.get(top, f'{top} or fewer') } {stat_name}{push}"


def average_note(side: str, line: float, mean: float, p: float, p_raw: float | None) -> str | None:
    """Why the bet goes against the model's average, or None if the average is on the bet's side."""
    if (mean > line) == (side == "over"):
        return None
    where = "above" if mean > line else "below"
    if p <= 0.5:
        return (f"The average is {where} the line and the model thinks this bet is more likely to lose than win; "
                "it is a bet only because the market rates its chance even lower.")
    if side == "under" and p_raw is not None and p_raw > 0.5:
        return "The average is above the line only because a few big games pull it up; most results land under."
    if p_raw is not None and p_raw <= 0.5:
        return (f"The average is {where} the line, but the model's chances are corrected using how past props settled, "
                f"and that correction favours the {side}.")
    return f"The average is {where} the line, but the model still rates the {side} as the more likely result."


def glm_adjustments(glm, row: pd.DataFrame, stat: str, side: str, top: int = 3) -> list[dict]:
    """Largest non-form GLM terms for one row: label, raw value, % effect on the expectation, and
    whether that effect is a reason for the bet (raising the expectation supports an over)."""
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
        name = "no rotation teammates listed out" if t == "tm_out_min" and raw == 0 else LABELS.get(t, t)
        out.append({"factor": name, "value": round(raw, 1),
                    "effect_pct": round(100 * (np.exp(c) - 1), 1), "supports_bet": bool((c > 0) == (side == "over"))})
    return out


def facts_for(bet: pd.Series, feat_row: pd.DataFrame, glm, out_teammates: list[str],
              tag_names: dict[tuple[str, int], str], p_raw: float | None = None) -> dict:
    """p_raw: the model's probability for the bet's side before recalibration."""
    stat = bet["stat"]
    name, line, side = STAT_NAME.get(stat, stat), float(bet["line"]), bet["side"]
    axis = ROLE_AXIS[stat]
    tag = feat_row.get(f"tag_{axis}")
    tag_id = int(tag.iloc[0]) if tag is not None and pd.notna(tag.iloc[0]) else -1
    f = {
        "bet_id": bet["bet_id"], "player": bet["player_name"], "team": bet["team_abbr"], "opponent": bet["opp_abbr"],
        "stat": name, "side": side, "line": line, "bet_wins_if": wins_if(side, line, name),
        "model_expected": round(float(bet["model_mean"]), 1),
        "model_prob_pct": round(100 * float(bet["model_p"]), 1), "market_prob_pct": round(100 * float(bet["market_p"]), 1),
        "edge_pct": round(100 * float(bet["edge"]), 1),
        "recent_avg_weighted": round(float(feat_row[f"{stat}_ewm12"].iloc[0]), 1),
        "last5_avg": round(float(feat_row[f"{stat}_l5"].iloc[0]), 1),
        "season_avg": round(float(feat_row[f"{stat}_szn"].iloc[0]), 1) if pd.notna(feat_row[f"{stat}_szn"].iloc[0]) else None,
        "projected_minutes": round(float(feat_row["min_ewm4"].iloc[0]), 1),
        "teammates_out": out_teammates,
        "role": tag_names.get((axis, tag_id)),
        "largest_adjustments": glm_adjustments(glm, feat_row, stat, side),
    }
    note = average_note(side, line, float(bet["model_mean"]), float(bet["model_p"]), p_raw)
    if note:
        f["average_note"] = note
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
    text = (f"{f['side'].title()} {f['line']:g} {f['stat']}: the model gives {f['model_prob_pct']:g}% to "
            f"{f['bet_wins_if']}, vs the market's {f['market_prob_pct']:g}%. It expects {f['model_expected']:g} on average "
            f"(recent weighted average {f['recent_avg_weighted']:g}).")
    if f.get("average_note"):
        text += f" {f['average_note']}"
    for label, supports in (("For the bet", True), ("Against it", False)):
        adj = [f"{a['factor']} ({a['effect_pct']:+g}%)" for a in f["largest_adjustments"][:2] if a["supports_bet"] == supports]
        if adj:
            text += f" {label}: {', '.join(adj)}."
    if f["teammates_out"]:
        text += f" Teammates out: {', '.join(f['teammates_out'])}."
    return text


# ------------------------------------------------------------------ LLM
def _schema() -> dict:
    item = {"type": "object", "properties": {"bet_id": {"type": "string"}, "text": {"type": "string"}},
            "required": ["bet_id", "text"], "additionalProperties": False}
    return {"type": "object", "properties": {"explanations": {"type": "array", "items": item}},
            "required": ["explanations"], "additionalProperties": False}


def explain_all(facts: list[dict], client: anthropic.Anthropic | None = None) -> dict[str, tuple[str, str]]:
    """{bet_id: (text, source)} with source 'llm' or 'template'. An LLM failure
    never raises: the bets are already placed."""
    out = {f["bet_id"]: (template(f), "template") for f in facts}
    if not facts:
        return out
    try:
        if client is None:
            import anthropic
            client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)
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
        texts = {e["bet_id"]: e["text"].strip() for e in data["explanations"]}
    except Exception as e:  # no API key, a broken install, an outage, a malformed reply
        log.warning("explanation call failed (%s: %s); using templates", type(e).__name__, e)
        return out
    by_id = {f["bet_id"]: f for f in facts}
    missing = {b for b in by_id if not texts.get(b)}
    if missing:
        log.warning("no explanation returned for %d of %d bets; using templates", len(missing), len(facts))
    for bet_id, text in texts.items():
        f = by_id.get(bet_id)
        if f is None or not text:
            continue
        if numbers_ok(text, f):
            out[f["bet_id"]] = (text, "llm")
        else:
            log.warning("explanation for %s used a number not in its facts; using template", f["bet_id"])
    return out
