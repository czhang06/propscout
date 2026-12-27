# Should the LightGBM + PyTorch ensemble ship?

**Status: decided 2026-12-24, not shipping.** Measured the same day. The flag stays off.

The ensemble predicts a player's stat better than production LightGBM, by a small, repeatable margin.
But on props with a real sportsbook line, which is what the agent bets on, it is no better. The
no-vig market still beats both by about the same amount. That gain doesn't justify a 70% larger image
and a weekly retrain that takes 1.7 times as long.

## Options

1. **Don't ship (chosen).** Production stays on LightGBM. The code stays, behind a flag that is off.
2. **Ship.** Publish the image with PyTorch and turn the flag on. The weekly gate then decides per stat.
3. **Delete the code.** Saves some upkeep, but the settled-props check below is worth rerunning with more games.

## Gain: the weekly gate's comparison

This is the gate's own code (`retrain.compare`): train before 2026-10-25, score the 8 weeks after it (4,852 rows
for rotation players), and promote only if the whole 95% CI is below zero. The ensemble uses the
champion's feature set. Negative means better than LightGBM.

| stat | in the live gate? | LightGBM NLL | ensemble minus LightGBM [95% CI] | gate's result |
|---|---|---|---|---|
| pts | yes | 3.2326 | −0.0089 [−0.0132, −0.0049] | promote |
| reb | yes | 2.2565 | −0.0065 [−0.0090, −0.0038] | promote |
| ast | yes | 1.9768 | −0.0050 [−0.0072, −0.0026] | promote |
| pra | yes | 3.4802 | −0.0052 [−0.0096, −0.0013] | promote |
| fg3m | no | 1.5165 | −0.0031 [−0.0055, −0.0007] | would pass |
| stl | no | 1.2715 | −0.0023 [−0.0041, −0.0005] | would pass |
| blk | no | 0.9067 | −0.0011 [−0.0033, +0.0012] | would not pass |

The live gate covers only the first four. The other three have no champion, so they ran through the same
code against LightGBM with the live champions' settings.

**Longer window.** Rolling monthly splits from 2025-10-01 to 2026-12-20 (12 months with games, 21,464 rows per
stat) agree: the ensemble's NLL is better on all 7 stats, every CI below zero, from −0.0021 (blk) to −0.0089 (pts).

## Gain where it matters: settled props

12,885 props the agent priced between 2026-11-27 and 2026-12-22, over 143 games, using the feature values saved at
pick time. Both models were refit each week on games before that week. Both are uncalibrated. The score
is log loss on over/under (lower is better).

| stat | props | LightGBM | ensemble | market | ensemble minus LightGBM [95% CI] |
|---|---|---|---|---|---|
| pts | 3,686 | 0.7109 | 0.7090 | 0.6927 | −0.0020 [−0.0045, +0.0005] |
| reb | 3,517 | 0.6957 | 0.6946 | 0.6868 | −0.0012 [−0.0051, +0.0032] |
| ast | 2,701 | 0.6983 | 0.7029 | 0.6827 | +0.0046 [−0.0004, +0.0105] |
| pra | 2,981 | 0.7220 | 0.7212 | 0.6923 | −0.0008 [−0.0061, +0.0054] |
| **all** | 12,885 | 0.7067 | 0.7066 | 0.6889 | **−0.0001 [−0.0027, +0.0029]** |

- LightGBM trails the market by 0.0178 [0.0115, 0.0242]; the ensemble trails it by 0.0177 [0.0112, 0.0241].
- This is under four weeks of games, so a small gain could be hidden. But even the favourable end of the CI
  (−0.0027) would close only about 15% of the gap.

## Cost, measured on the production VM

Oracle VM, 2 ARM cores, 11 GB. The training and prediction rows ran in containers limited to 2 CPUs (low priority) and 5 GB
with no swap. Production's own limit is 8 GB.

| | LightGBM only | with ensemble | change |
|---|---|---|---|
| Image, compressed | 319 MB | 541 MB | +221 MB (+69%) |
| Image, unpacked | 1.43 GB | 2.5 GB | +1.1 GB |
| Weekly retrain, all 7 stats | 28.1 min | 46.8 min | 1.67x |
| of which the 4 live stats | 18.8 min | 29.8 min | 1.59x |
| Peak process memory (one process, 7 stats) | 4.4 GB | 4.6 GB | +0.2 GB |
| Load and predict a 13-game slate (286 players, 7 stats) | 0.3 s | 1.6 s | +1.3 s |
| Process start-up | 5.5 s | 7.8 s | +2.3 s |

The retrain times were measured before the weekly check gained a second shape for points and PRA, so both would be longer now.

- "Weekly retrain" is every model fit the weekly job does: champion and challengers on the holdout, the final refit,
  and the explainer. It leaves out the feature rebuild (23 s in both), settlement and the LLM step. The ensemble
  column assumes it wins, so the final refit is the ensemble.
- Neither run was killed. Both came close to the 5 GB limit, and memory rose and fell between stats, so the
  0.2 GB difference is a rough figure.
- The live 10-minute job kept running throughout, and a new production image was pulled near the end of the ensemble
  run, so its last stats may be slightly slow.
- The images were built on the VM from this repo's Dockerfile. The VM has no BuildKit, so `--platform=$BUILDPLATFORM`
  was removed for that build; on one machine it makes no difference.

None of these costs rules the ensemble out. The time and memory fit; they just buy nothing for betting.

## What would change the decision

- **Settled props:** rerun the `market` report as games settle. Ship if the "all" row's CI for ensemble minus LightGBM
  is entirely below zero.
- **Purpose:** if the forecasts themselves become the product rather than the bets, the gate result is enough.

## If you ship it

1. Set the build argument `WITH_TORCH=1` in CI's publish job.
2. Add `PROPSCOUT_ENSEMBLE_CHALLENGER=1` to `/etc/propscout/env`. The next weekly run tries it.

Know before you do:

- Turning the flag off later stops new tries but doesn't demote an ensemble that already won. Go back with
  `registry.set_champion(con, "<old LightGBM version>", "reason")`.
- The active calibrators (pts, reb, pra) were fit on LightGBM's probabilities and would be applied to the ensemble's
  until they are refit. That effect wasn't measured.
- If PyTorch goes missing, nothing crashes: pick runs use the newest retired LightGBM champion, the weekly job goes
  back to LightGBM, and both log why.

## Reproduce

Needs a copy of the database in `PROPSCOUT_DATA`; `market` also needs the saved pick runs in `agent/`. Nothing is promoted or written.

```
python -m propscout.learn.ensemble_report gate
python -m propscout.learn.ensemble_report rolling --start 2025-10-01
python -m propscout.learn.ensemble_report market
python -m propscout.learn.ensemble_report cost --variant lgbm --build-features       # Linux only
python -m propscout.learn.ensemble_report cost --variant ensemble --build-features

docker build -t propscout-measure:plain .
docker build --build-arg WITH_TORCH=1 -t propscout-measure:ens .
docker image inspect -f '{{.Size}}' propscout-measure:plain propscout-measure:ens   # compressed, with Docker's containerd store
docker images propscout-measure                                                       # unpacked
```

The cost runs used `docker run --cpus 2 --cpu-shares 128 --memory 5g --memory-swap 5g --network none`. Start-up time is
`python -c "import propscout.agent.nodes, propscout.models.lgbm"` with and without `, torch`, median of 4.
