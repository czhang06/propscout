# PropScout

PropScout predicts the full distribution of an NBA player's box-score stats for one game (points, rebounds, assists, PRA and more), compares it with sportsbook prop lines, and runs an agent that places **paper bets** every day against a virtual bankroll. The agent re-checks its own models every week and only replaces one when a challenger is clearly better on recent games.

**Paper bets only.** No real money is wagered, and nothing in this repo can place a real bet. Paper bets at the logged market odds measure the same thing a real bettor cares about (return and beating the closing line), without the risk.

**Status (2026-12-23):** the model side is built and evaluated on past games. Paper bets have been settling since 2026-11-27, but **there is no evidence so far that the bets beat the market**, and too few of them to settle the question. See [Betting results](#betting-results).

## What it does

1. **Ingest.** Six seasons of box scores (2021-22 on) and schedules via `nba_api`, plus the official NBA injury report PDFs. A line logger snapshots player-prop lines (SharpAPI free tier) several times a day: a morning open, a pick-time line and a close about 20 minutes before tip. `propscout tick` runs every 10 minutes (a systemd timer on a VM, or a Windows scheduled task) and does whatever is due.
2. **Features.** 259 features in 13 groups, all computed **as of 60 minutes before tip** (the cutoff), so a feature can never use information from after the bet would have been placed.
3. **Models.** Each model returns a probability for every possible stat value (0, 1, 2, ...), not just a point estimate. P(over the line) comes from that distribution.
4. **Agent.** A LangGraph workflow runs at each pick window: load the slate, fetch injuries and lines, build features, predict, apply the betting policy, write explanations, and save a report.
5. **Learning loop.** Nightly settlement, then a weekly check: champion vs challenger models, probability recalibration, and an LLM retrospective that may only *propose* hypotheses.
6. **Dashboard.** A local React app: today's decisions, player clusters, bets and model history.

## Features

| Group | Examples |
|---|---|
| form | last 3/5/10/15 averages, EWMAs at several half-lives, rolling median and spread, trend |
| rates | the player's per-36 rates and usage, shot profile (3PA rate, FT rate) |
| minutes | projected minutes, starter rate, minutes spread, days since the last game |
| variance | each player's own dispersion for each stat |
| context | rest days, back-to-backs, 3-in-4, travel distance, altitude, home/away |
| pace | team and opponent pace |
| team | the player's own team's per-100 rates |
| opponent | opponent defence and rebounding rates |
| opp_by_role | how this opponent does against players with the same role tag |
| injuries | rotation minutes and usage of teammates listed out, plus each player's learned sensitivity to missing teammates |
| roles | role tags (below) |
| archetype | whole-player archetype (below), and how tonight's opponent does against that archetype |
| comparables | how similar players did against tonight's opponent |

**Role tags.** Instead of positions, each player gets one tag per axis of how a prop line is produced: scoring, playmaking, rebounding, consistency and minutes security. The first three each have their own Gaussian mixture, fit only on the 2021-22 warm-up season (which is then excluded from evaluation, so later tags can't leak); consistency and minutes use simple cutoffs. Claude names each mixture tag and flags players who look misplaced; a human override table sits on top.

**Archetypes.** On top of the per-axis tags, one clustering looks at the whole player: 15 stats covering role size (minutes, start rate, usage), shot diet and efficiency, creation, rebounding, steals, blocks and fouls. The stats are reduced with PCA (8 dimensions, 90% of the variance) and clustered with a Gaussian mixture, again fit only on 2021-22. It finds **10 archetypes** (for example "starting rim-runner center", "bench 3pt gunner", "high-usage primary creator"), grouped into three families: bigs, lead guards and shooting wings. Why 10 and not more: on ~400 players, BIC is best at 8, and bootstrap stability (how much a refit on a resample agrees) falls from 0.57 at 8 clusters to about 0.5 at 10-12 and 0.4 beyond. NBA roles are a continuum, so past about 10 the extra clusters are mostly noise. Each player also gets soft membership probabilities, so a player between two archetypes isn't forced into one.

**Leakage tests.** `pytest -m slow` rebuilds features with future games poisoned and checks nothing changes at or before the cutoff. A unit test does the same for the injury fallback (below).

## How it's evaluated

- **Rolling monthly splits** from 2022-10: train only on games before a month, test on that month, move forward. LightGBM is refit every third month, the other models in the table every month. Splits are by date only.
- **Population:** rotation players (recent minutes of 20 or more), since books only post props for them.
- **Main metric:** negative log likelihood (NLL) of the actual stat under the predicted distribution. Lower is better. Also CRPS, PIT calibration and 80% interval coverage.
- **Confidence intervals:** every model-vs-baseline difference has a bootstrap CI, resampled both by date and by player; the wider of the two is reported. A difference only counts if the CI excludes zero.
- **Baseline:** `baseline_recent_avg`, centred on the player's recent weighted average: a normal distribution for points and PRA, Poisson for the rest. `baseline_recent_avg_nb` is the same with a negative binomial.

## Results: predicting the stat

| Stat | Baseline NLL | GLM vs baseline | LightGBM vs baseline | LightGBM 80% coverage | Synthetic-line log loss (baseline → LightGBM) |
|---|---|---|---|---|---|
| Points | 3.286 | -0.001 [-0.007, +0.006] | -0.024 [-0.030, -0.018] | 78.8% | 0.692 → 0.676 |
| Rebounds | 2.325 | -0.033 [-0.038, -0.028] | -0.037 [-0.043, -0.033] | 80.2% | 0.686 → 0.678 |
| Assists | 1.998 | -0.031 [-0.036, -0.027] | -0.034 [-0.038, -0.029] | 80.1% | 0.683 → 0.670 |
| PRA | 3.557 | -0.012 [-0.019, -0.005] | -0.037 [-0.043, -0.031] | 79.9% | 0.693 → 0.671 |
| 3PM | 1.514 | -0.011 [-0.015, -0.008] | -0.018 [-0.021, -0.015] | 80.0% | 0.627 → 0.618 |
| Steals | 1.262 | -0.011 [-0.013, -0.009] | -0.009 [-0.011, -0.007] | 80.4% | 0.669 → 0.663 |
| Blocks | 0.927 | -0.012 [-0.014, -0.009] | -0.009 [-0.012, -0.006] | 80.3% | 0.606 → 0.598 |

NLL per game on rotation players, 850 game dates from 2022-10, in rolling monthly splits. Negative differences are better than the baseline; brackets are 95% bootstrap CIs (the wider of the by-date and by-player intervals). "Synthetic-line log loss" scores P(over) on a made-up half-point line at each player's recent weighted average (rounded down, plus 0.5); 0.693 is a coin flip.

LightGBM beats the baseline on all seven stats, with every CI excluding zero. Its 80% intervals contain the actual value 79-80% of the time, so the width of its ranges is about right; the shape is too right-skewed for points and PRA. The GLM beats the baseline on six of seven.

These gains are real but small. An NLL improvement of 0.01-0.04 per game is what a few percent better probability looks like. On those synthetic lines, log loss for points goes from 0.692 (a coin flip) to 0.676. That is a model that knows something, not one that will obviously beat a sportsbook, which has the same information and more.

### Ablations: which feature groups matter

Each group was dropped in turn and the model re-evaluated. A positive number means the model got worse without the group, so the group helps.

| Group dropped | LightGBM pts | pra | reb | ast | GLM pts | pra | reb | ast |
|---|---|---|---|---|---|---|---|---|
| injuries | +10.3 ✓ | +11.6 ✓ | +3.0 ✓ | +5.5 ✓ | +4.7 ✓ | +5.5 ✓ | +0.5 | +2.5 ✓ |
| minutes | +3.2 ✓ | +4.2 ✓ | +1.8 ✓ | +1.0 | +1.3 ✓ | +1.5 ✓ | +3.0 ✓ | +3.3 ✓ |
| form | +2.5 ✓ | +3.4 ✓ | +0.6 | +3.2 ✓ | +1.5 ✓ | +5.7 ✓ | +0.1 | +1.4 ✓ |
| rates | +0.4 | -0.1 | -0.4 | -0.6 | +1.7 ✓ | +1.6 ✓ | +1.6 ✓ | +1.5 ✓ |
| variance | -0.5 | -0.8 | -0.4 | -0.1 | +0.2 ✓ | +0.1 ✓ | +0.7 ✓ | +0.5 ✓ |
| opponent | +1.4 ✓ | +1.1 | -0.3 | -0.0 | +0.0 | +0.1 | +0.2 | +0.2 |
| opp_by_role | +0.1 | -0.8 | -0.4 | -0.4 | +0.6 ✓ | +0.6 ✓ | +0.5 ✓ | +0.3 ✓ |
| pace | +0.1 | -0.8 | -0.5 | -0.8 | -0.2 | -0.2 | -0.2 ✗ | -0.3 ✗ |
| context | +0.3 | -0.4 | -0.3 | +0.0 | -1.1 ✗ | -1.5 ✗ | -0.5 ✗ | +0.2 |
| comparables | +0.0 | -0.2 | -1.0 ✗ | -0.4 | +0.2 ✓ | +0.0 | -0.1 | +0.1 |

NLL change when the group is removed, in thousandths per game. ✓ = the group helps (CI above zero), ✗ = the group hurts (CI below zero), no mark = no clear effect.

- **Injuries is the biggest group for LightGBM** on all four stats, and for the GLM on points: who is out tonight, and how much each player gains when teammates sit.
- **Minutes and form** come next, as you'd expect. In the GLM they lead elsewhere: form on PRA, minutes on rebounds and assists.
- **Comparables did not help LightGBM** (no clear effect on points, PRA or assists, and it hurt rebounds), so the LightGBM champions leave them out. The GLM keeps them: they help points there, though only just.
- **Archetypes made no clear difference to LightGBM** on any of the four stats (dropping them changed NLL by -0.0001 to +0.0007, every CI spanning zero), so the default config for a first champion leaves them out. Weekly refits keep each champion's own config, though, and the four champions trained on 2026-12-14 still include them (`model_registry`); no weekly challenger tests LightGBM without them. The model already sees the raw stats the archetypes are built from; a label for the combination adds little. Archetypes are kept for the dashboard and explanations.
- **Context (rest, travel, altitude) hurts the GLM** on points, PRA and rebounds, but is neutral in LightGBM. The likely reason is that a linear model applies these effects to everyone, while the trees can mostly ignore them.
- **Role-matched opponent defence helps the GLM** on every stat but adds nothing to LightGBM, which can find those interactions itself.

## The betting policy

Policy v2.1, applied to each priced prop:

- Edge (model P minus no-vig market P) between **4% and 15%**. Edges above 15% are treated as a sign of missing information, not as an opportunity.
- An injury report that covers the player's team must be **in force** for the game. No report, no bet.
- The player must project for 20+ minutes and not be listed questionable or worse.
- **One bet per player per game**: the stat with the best expected value. A player's stats are related (PRA contains points), so a second bet would often overlap with the first.
- Stakes are **quarter Kelly**, capped at 2% of the bankroll per bet and 10% per day. The bankroll starts at 1000 virtual units.

Every priced prop is saved with its run, bet or not. The dashboard shows the latest slate, with a plain-language reason for each prop it passed on.

**Explanations.** Claude (Sonnet 5.5) writes one or two sentences per bet from a fixed set of facts: the projection, the market probability, the results that win the bet, and the GLM's biggest adjustments, each marked as for or against the bet. When the projection is on the other side of the line, code supplies the reason. A guard checks that every number in the text appears in those facts; if one doesn't, the explanation falls back to a template. The LLM never chooses bets.

## Self-improvement, and its limits

- **Champion/challenger.** Weekly, each challenger is scored against the champion on the last 8 weeks. It is promoted only if the upper end of the CI on the NLL difference is below zero. Otherwise the champion is refit on newer data with the same config. A test checks that a worse challenger is never promoted. A LightGBM + PyTorch average can join as an extra challenger; it is off by default ([decision record](docs/decisions/ensemble.md)).
- **Recalibration.** An isotonic map from model P to observed hit rate, fit on settled lines. It is switched on only if it improves log loss on a later holdout, with the CI below zero.
- **Retrospective.** After 50+ settled bets, Claude looks at results by segment (stat, side, edge size, rest) and proposes hypotheses. They are stored as `proposed` and change nothing until tested with the harness.
- **Changelog.** Every champion change and recalibration is logged with its evidence. Hypotheses have their own table.

## Two live bugs, fixed 2026-12-23

- **Bets priced from old odds.** Each pick run fetched fresh odds, then ignored them: it looked for prices up to its own start time, and the fresh ones were stamped a few seconds later. The recorded prices were 4.8 to 21.2 hours old (median 8.8). A run now bets only from the snapshot it just took, and a prop missing from it isn't bet. Bets made before this fix keep the prices they were recorded at.
- **Starting lineups stopped loading.** Only a manual command loaded them, so from late November `started_last` was empty for almost every player. The nightly job now loads them.

## Monitoring

Once a week, after Monday's settlement and retraining, `propscout/monitor` scores the finished week of production predictions and writes the results to DuckDB (`monitor_metrics`, `monitor_drift`, `monitor_alerts`).

- **Scores, per stat and model version:** NLL, mean absolute error, 80% interval coverage, and calibration error and log loss of P(over) on the real lines. The agent saves its inputs and the model version, so the full distribution is rebuilt from the registry; a version never scores a game it could have trained on.
- **Input drift:** the population stability index (PSI) of each model's top features against its training window. PSI measures the size of a shift. With about 600 player-games a week, a KS test would flag shifts too small to matter, and it doesn't handle flags or missing values.
- **Alerts** (thresholds in `monitor/rules.py`): coverage outside 70-90%, NLL more than 0.10 above the mean of the last four weeks, calibration error above 0.10, PSI above 0.2 (1.0 for teammate-absence inputs, which a whole team shares). Weeks under 300 rows are stored but not judged. Alerts go to the log and `data/monitor_status.json`.

**Backfill.** The production config, refit monthly on earlier data only, over 144 weeks since October 2022, 107 of them large enough to judge:

| Question | Result |
|---|---|
| Weeks alerting in past seasons, with no documented problem behind them | 11 of 99 |
| The missing-injury-report bug below, on the inputs saved from the real run | caught (PSI above 4.9; limit 1.0) |
| The same bug simulated in each week alone | caught in 107 of 107, by drift |
| Every projection 10% too low, simulated in each week alone | 103 of 107 weeks alert, mostly on calibration (101) |

The NLL and coverage rules are weak on their own: they caught the 10% error in 17 and 3 of 107 weeks. Three of the 11 unexplained weeks are the first full week of the playoffs and two the last week of the regular season.

The first live run also found a real gap: starting lineups had not been loaded since 2026-11-25, so `started_last` was empty in almost every prediction. It is fixed (above).

```bash
propscout monitor run             # score finished weeks now
propscout monitor status          # latest result; exits 1 on an alert
propscout monitor load-backfill   # load the history shipped with the code
propscout monitor report          # the numbers above
propscout monitor backfill        # recompute it (trains 156 models; 34 minutes on the PC)
```

## A bug worth describing: the under bias

The first day-ahead dry run leaned **under on 85% of points and PRA props**. The cause was not the model. In a day-ahead run no injury report is in force yet, so "rotation minutes of teammates out" read **zero for every player**. The model had learned, correctly, that teammates being out means more scoring, so a zero pulled every projection down about 5%. With the real report in place, the model's average points prediction on recent games was 13.73 against 13.72 actual.

The fix: when there's no fresh report, use the team's **last known list of players out or doubtful** from the previous seven days, from reports printed before the cutoff only. The "report in force" flag stays off, so the policy still won't bet without a fresh report. After the fix, the average P(over) for points on the next day-ahead slate went from 42% to 46% (market: 50%).

A smaller under lean remained on points and PRA, and it is a model error, not an edge: on settled lines the overs hit about as often as the market says. Two causes are known. Starter data was missing for games after 2026-11-25 (since backfilled), so `started_last` was empty in live predictions, and that input alone moved P(over) down by several points. The negative binomial is also too right-skewed for points, which puts too much probability just under the line.

## Betting results

**No edge has been shown, and there aren't enough bets yet to say.** As of 2026-12-23, over 23 game dates (paper bets, dry runs excluded; brackets are 95% CIs resampling whole game dates):

| | Mean | 95% CI | Bets |
|---|---|---|---|
| Hit rate | 47.2% | [36.9%, 57.3%] | 108 |
| Return, stake-weighted, at the recorded price | -5.5% | [-25.7%, +14.6%] | 108 |
| Return, flat stake, at the price on offer | -5.9% | [-28.1%, +14.6%] | 94 |
| **CLV vs the price on offer** | **+0.05%** | [-0.40%, +0.51%] | 85 |
| CLV vs the recorded price | +1.5% | [+0.3%, +2.6%] | 95 |

`propscout agent record` prints this and the verdict.

**Closing-line value (CLV)** is the no-vig probability of the bet's side at the last price before tip (30 minutes old at most) minus the no-vig probability when the bet was placed. Positive means the market moved toward the bet. If the line itself moved, the closing price is converted to the bet's line with a negative binomial, so those bets still count.

**Why two CLV figures.** Until a fix on 2026-12-23, the agent priced bets from an older snapshot (4.8 to 21.2 hours old, median 8.8), not from the one it takes at pick time. Measured from that old price, CLV looks positive, but nobody could have bet it any more. Measured from the price really on offer, it is about zero. The headline figure is the one from the price on offer.

### The bar for claiming an edge

`propscout agent record` returns `edge_supported` only if **all** of these hold (`EDGE_BAR` in `config.py`):

- at least **400** settled bets with a measured CLV,
- average CLV above 0,
- the 95% CI on return entirely above 0, both at recorded prices (stake-weighted) and at the price on offer (flat stake).

Otherwise it says `not_enough_bets` or `no_edge_shown`, with the reasons. The bar was set on 2026-12-23, **after** the first 108 bets had settled and been looked at, and before any later result. At 400 bets the return CI should be about ±10 points wide, so the bar can only confirm a large edge; a small real one would need thousands of bets.

## Limitations

- **One line source** (SharpAPI's free tier, two books). Some props are missed, and the "no-vig market P" is only as good as those two books.
- **No historical lines.** Market features and the market evaluation start from the day the line logger began, so there's no backtest of the betting policy on past seasons.
- **No historical spreads or totals**, so blowout risk and implied team totals are missing from the model.
- **Small edges.** The model improvements over the baseline are real but small, and books have the same public information.
- **Headshots** on the dashboard come from the NBA's CDN; NBA.com's terms don't allow them on another public site, so the public demo draws jerseys instead.

## Running it

```powershell
cd propscout
.venv\Scripts\activate
propscout features            # rebuild the feature table
propscout eval                # rolling evaluation vs the baseline
propscout ablate              # feature-group ablations
propscout agent run --dry-run # one agent run without touching the bankroll
propscout agent status        # bankroll, results and current champions
propscout export-performance  # rebuild only the Performance page data
propscout agent record        # betting record with CIs, and the verdict against the bar
propscout agent clv-recompute # re-measure CLV on settled bets (add --apply to save)
propscout dashboard           # local dashboard at http://127.0.0.1:5180
pytest                        # fast tests; pytest -m slow for leakage tests
```

API keys (`SHARPAPI_KEY`, `ANTHROPIC_API_KEY`) go in `.env`, which is git-ignored.

## Deploying on Kubernetes

The whole system runs from one container image (`Dockerfile`: a Node stage builds the dashboard, then a slim Python runtime runs as a non-root user). The manifests in `deploy/k8s` (Kustomize) split it into:

| Object | Role |
|---|---|
| `CronJob propscout-tick` | every 10 minutes, runs whatever is due: line snapshots, injury reports, the agent at each pick window, nightly scoring, weekly retraining. `concurrencyPolicy: Forbid`, because DuckDB has one writer. Each action is recorded in `tick_log`, so a missed or repeated run is safe. |
| `Deployment` + `Service propscout-dashboard` | serves the React app and the JSON snapshots, with `/healthz` liveness and readiness probes. It never opens the database. |
| `PersistentVolumeClaim propscout-data` | DuckDB, trained models, agent checkpoints, the dashboard export |
| `Secret propscout-secrets` | the API keys, created from `.env` and never committed |

All pods run non-root. The dashboard and tick pods also have a read-only root filesystem, no privilege escalation and all capabilities dropped. The CronJob ships **suspended**, so a cluster and the Windows scheduled task never both spend the free API quotas.

Local cluster with [kind](https://kind.sigs.k8s.io):

```bash
kind create cluster --name propscout
docker build -t propscout:dev . && kind load docker-image propscout:dev --name propscout
kubectl apply -k deploy/k8s/overlays/kind
kubectl -n propscout create secret generic propscout-secrets --from-env-file=.env
kubectl -n propscout port-forward svc/propscout-dashboard 8080:80   # http://localhost:8080
```

Seed the empty volume either by running `deploy/k8s/jobs/bootstrap.yaml` (backfill, features, training; a few hours) or by copying an existing `data/` folder in with `kubectl cp` through a pod that mounts the claim. Then hand scheduling to the cluster:

```bash
kubectl -n propscout patch cronjob propscout-tick -p '{"spec":{"suspend":false}}'
```

**CI** (`.github/workflows/ci.yml`) runs on every pull request and every push to `main`:
- the Python tests, with no API keys and an empty data directory, and the ensemble tests again with PyTorch installed;
- the type-checked dashboard build;
- a **smoke test on a throwaway kind cluster**: build the image, deploy with Kustomize, wait for the rollout, hit `/healthz` and the app through the Service, run the CLI in the pod to prove the non-root user can write the volume, and validate the CronJob with a server-side dry run.

On `main`, the image is then published to `ghcr.io/czhang06/propscout` (amd64 and arm64) as `latest` and as the commit SHA.

## Running it on a free VM

Without a cluster or a PC left on overnight, the same image runs on one small VM under systemd: a 10-minute timer for the tick (systemd never overlaps runs, which DuckDB's single writer needs), the dashboard bound to localhost and reached over an SSH tunnel, and a daily pull of the newest image that passed CI. Setup and the move from the PC are in [deploy/vm](deploy/vm/README.md).

## Layout

```
propscout/
  ingest/      box scores, schedules, injury reports, line logger
  features/    as-of feature pipeline, role tags, availability
  models/      baselines, GLM (Poisson / negative binomial), LightGBM, optional PyTorch, market-anchored layer
  eval/        rolling harness, metrics, ablations, market evaluation
  agent/       LangGraph workflow, policy, explanations, bankroll, scorer
  learn/       registry, champion/challenger, recalibration, retrospective
  monitor/     weekly scores, input drift and alerts
  export.py    JSON snapshots for the dashboard
  performance.py  weekly forecast scores, calibration, bet record (Performance page)
  serve.py     local dashboard server
dashboard/     React + Vite frontend
tests/
deploy/k8s/   Kustomize base + kind overlay, bootstrap Job
deploy/vm/    single-VM setup (systemd timers) and the migration script
Dockerfile    one image for the dashboard, the tick and one-off jobs
```
