# PyTorch MLP vs LightGBM

**Short answer:** on its own, the MLP doesn't beat LightGBM, but an equal-weight average of the
two does, on all 7 stats (see "Stretch" below). LightGBM stays the production champion for now. For rotation players, the MLP's log loss (NLL) is within ±0.005 of
LightGBM's on every stat, and it is clearly better on points and steals for rotation players.
On CRPS, which scores the whole distribution, it is worse on 6 of 7 stats, the 95% CI excluding 0 each time.
It is also slightly worse on MAE and on P(over a line), which is what betting uses. Nothing ships: the
MLP is an experiment, and the weekly promotion check is unchanged.

Run `20261208-054914-a2d19b`: `propscout eval --models lgbm mlp`. It uses the local features table
(146,966 player-games up to 2026-11-25), 38 rolling monthly test windows from Oct 2022, and 110,808
scored rows per stat (68,092 of them rotation players, projected 20+ minutes).

## Setup (same data, same splits, same metrics)

| | LightGBM (`lgbm_nb`) | MLP (`mlp_nb`) |
|---|---|---|
| Inputs | all 259 features in every group | the same 259 features |
| Preprocessing | none needed (trees); role tags as categoricals | median fill, missing-value flags, standardized and clipped to ±6 sd, role tags one-hot; all **fit on the training window only** |
| Model | Poisson-objective GBM for the mean, plus a second GBM for the variance | 2 hidden layers (256, 128), ReLU, dropout 0.2, AdamW |
| Output | negative binomial (mean, variance) | negative binomial (mean, NB2 dispersion), trained on NB log loss |
| Early stopping | newest 10% of each training window | newest 10% of each training window (patience 4, max 40 epochs) |
| Final fit | refit on the whole window with the chosen number of trees | refit on the whole window for the chosen number of epochs |
| Refit cadence | every 3 months | every 3 months |
| Determinism | seed 0 | seed 0, `torch.use_deterministic_algorithms`, 8 CPU threads |

**Why a distribution head and not quantiles:** the harness scores a full probability for every
count (NLL, CRPS, P(over line)). A 10/50/90 quantile head can't be scored on NLL. Negative binomial
is also the family LightGBM's output already uses, so only the model inside differs.

## Results: difference vs LightGBM (MLP minus LightGBM; negative means the MLP is better)

Each 95% CI is the wider of two paired bootstraps: one resampling game dates, one resampling
players.

**Rotation players** (the population the bets and the promotion check use):

| stat | Δ NLL [95% CI] | Δ CRPS [95% CI] | 80% coverage LGBM / MLP | verdict (NLL) |
|---|---|---|---|---|
| pts | **−0.0025** [−0.0050, −0.0002] | +0.0205 [+0.0144, +0.0272] | 0.788 / 0.803 | MLP better |
| pra | −0.0004 [−0.0028, +0.0020] | +0.0414 [+0.0317, +0.0522] | 0.796 / 0.808 | no clear difference |
| reb | +0.0003 [−0.0018, +0.0023] | +0.0102 [+0.0072, +0.0135] | 0.802 / 0.801 | no clear difference |
| ast | +0.0042 [+0.0020, +0.0064] | +0.0118 [+0.0085, +0.0152] | 0.801 / 0.800 | **LightGBM better** |
| fg3m | +0.0006 [−0.0009, +0.0022] | +0.0022 [+0.0012, +0.0034] | 0.799 / 0.796 | no clear difference |
| stl | **−0.0018** [−0.0029, −0.0007] | +0.0002 [−0.0005, +0.0008] | 0.803 / 0.796 | MLP better |
| blk | +0.0008 [−0.0004, +0.0021] | +0.0020 [+0.0014, +0.0027] | 0.800 / 0.794 | no clear difference |

**All players:** the MLP's NLL is better on pts, pra, reb and stl, and there is no clear difference on ast, fg3m and blk. Its CRPS is
worse on 6 of 7 stats (steals show no clear difference).

Other scores (rotation players):

- **MAE:** worse for the MLP on 5 of 7 stats, equal on threes, and slightly better on steals (0.782 vs 0.783). For points it is 5.16 vs 5.14, and for PRA 6.53 vs 6.47.
- **Bias:** the MLP over-predicts slightly, by +0.17 on PRA, +0.11 on points and +0.10 on assists. LightGBM's bias stays within ±0.05.
- **P(over) at a synthetic line:** the MLP's log loss is higher on all 7 stats, and its ECE is about the same as LightGBM's on blocks and up to about 4 times it on assists.

Training time, summed over all 13 refits per stat on 24 cores: LightGBM took 80–240 s per stat, the
MLP 131–733 s. Rebounds was the slow one because it trained for more epochs. The full run took 46 minutes.

## Which model wins, and why

- **LightGBM wins overall.** By the gate's own metric (rotation NLL), the MLP wins 2 stats (points, steals), loses 1 (assists) and ties 4. By CRPS, LightGBM is better on 6 of 7 and ties on steals.
- **What the MLP gains:** its small NLL gains come with worse CRPS, which suggests it puts slightly more probability on unusual outcomes. That helps log loss on rare games, but its centre is a bit less accurate.
- **Why trees fit this data:** the features are tabular, mixed-scale and full of thresholds (minutes, injury flags, role tags), which suits gradient boosting.
- **What the MLP needs:** it relies on hand-built preprocessing and has no player or team embeddings. With about 100k–150k training rows per window, there is little room for it to learn interactions the trees don't already find.
- **Bottom line:** the comparison is fair and measured. Without new features or embeddings, a neural net isn't worth the added complexity for the production model.

## Stretch: average of the two (the strongest result)

Run `20261208-063537-befe4c`: `propscout eval --models lgbm lgbm+mlp`. The two models' probability
distributions are averaged with equal weights (a 50/50 mixture). Each member is fit exactly as above, on the same windows.

**The average beats LightGBM alone on NLL for all 7 stats, with every 95% CI excluding 0**, and
on CRPS for 6 of 7 (assists show no clear difference) for rotation players:

| stat | Δ NLL [95% CI] | Δ CRPS [95% CI] | 80% coverage LGBM / avg |
|---|---|---|---|
| pts | −0.0102 [−0.0116, −0.0088] | −0.0070 [−0.0097, −0.0038] | 0.788 / 0.799 |
| pra | −0.0091 [−0.0104, −0.0078] | −0.0050 [−0.0093, −0.0007] | 0.796 / 0.807 |
| reb | −0.0056 [−0.0066, −0.0045] | −0.0017 [−0.0031, −0.0003] | 0.802 / 0.805 |
| ast | −0.0037 [−0.0047, −0.0027] | +0.0000 [−0.0012, +0.0012] | 0.801 / 0.805 |
| fg3m | −0.0036 [−0.0044, −0.0028] | −0.0011 [−0.0015, −0.0006] | 0.799 / 0.801 |
| stl | −0.0031 [−0.0037, −0.0025] | −0.0011 [−0.0014, −0.0008] | 0.803 / 0.800 |
| blk | −0.0029 [−0.0035, −0.0022] | −0.0005 [−0.0008, −0.0001] | 0.800 / 0.800 |

Across all players, both NLL and CRPS improve on all 7 stats, each CI excluding 0.

- **The gains are small but consistent.** For points, the NLL gain is about 0.3% of LightGBM's 3.26.
- **MAE and P(over) are about unchanged.** P(over) log loss at the synthetic line is equal or better on 6 of 7 stats.
- **Why averaging helps when the MLP alone doesn't:** the two models make different mistakes. Mixing the
  distributions widens them where the models disagree, which is the main thing log loss rewards.

**Not shipped.** Costs, the gate's result and a check on settled props are in
[docs/decisions/ensemble.md](docs/decisions/ensemble.md). In production, the weekly promotion check is the only route to becoming the
champion. Making the average a challenger there would add PyTorch to the Docker image and
roughly double training time on the VM, which is a production change for a separate decision.

## Reproduce

```
pip install -e ".[torch]" --extra-index-url https://download.pytorch.org/whl/cpu
propscout eval --models lgbm mlp --description "PyTorch MLP (NB head) vs LightGBM"
pytest tests/test_torch_mlp.py
```

Tests check:

- valid probabilities, and lower ≤ median ≤ upper for the interval
- preprocessing statistics come from training rows only
- garbage written into a future month leaves every earlier prediction unchanged
- the same seed gives identical predictions
- a full end-to-end harness run against LightGBM
