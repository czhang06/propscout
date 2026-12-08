"""Experimental PyTorch MLP with a negative binomial head (not used in production).

Same inputs and output type as LightGBM so the harness compares them like for like:
every feature in the chosen groups goes in, and the output is a full predictive
distribution over 0..K (a negative binomial with mean mu and NB2 dispersion alpha),
scored on NLL, CRPS, MAE and 80% coverage.

Why a distribution head and not quantiles: the harness scores a whole pmf (NLL,
CRPS, P(over line)). Three quantiles can't be scored on NLL, and NB is the same
family LightGBM's output uses.

Leakage: the preprocessor (medians, missing flags, means, sds) is fit on the
training rows the harness passes in, which are all dated before the test month.
Early stopping uses the newest 10% of those rows, like LightGBM.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from ..eval import dist as D
from .lgbm import CATEGORICAL

log = logging.getLogger(__name__)

CAT_LEVELS = list(range(-1, 8))   # role tags: -1 (none) .. 7
CLIP = 6.0                        # standardized inputs are clipped to +-6 sd


class Preprocessor:
    """Median fill + missing flags + standardize + one-hot role tags. Fit on train only."""

    def fit(self, df: pd.DataFrame, features: list[str]) -> "Preprocessor":
        self.cat_ = [c for c in CATEGORICAL if c in features]
        num = [c for c in features if c not in self.cat_]
        X = df[num].astype(float).replace([np.inf, -np.inf], np.nan)
        # Columns with (almost) no data in this window are dropped, e.g. features that start later.
        self.num_ = [c for c in num if X[c].notna().mean() > 0.02]
        X = X[self.num_]
        self.medians_ = X.median()
        self.miss_ = [c for c in self.num_ if X[c].isna().mean() > 0.01]
        Xf = X.fillna(self.medians_)
        self.means_ = Xf.mean()
        self.sds_ = Xf.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.num_].astype(float).replace([np.inf, -np.inf], np.nan)
        miss = X[self.miss_].isna().to_numpy(float)
        Z = ((X.fillna(self.medians_) - self.means_) / self.sds_).clip(-CLIP, CLIP).to_numpy(float)
        cats = [np.equal.outer(df[c].fillna(-1).astype(int).to_numpy(), CAT_LEVELS).astype(float)
                for c in self.cat_]
        return np.column_stack([Z, miss, *cats]).astype(np.float32)


def _nb_nll(torch, y, log_mu, log_alpha):
    """Negative log likelihood of NB2: var = mu + alpha * mu^2."""
    mu, alpha = log_mu.exp(), log_alpha.exp()
    r = 1.0 / alpha
    ll = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
          + r * (torch.log(r) - torch.log(r + mu)) + y * (log_mu - torch.log(r + mu)))
    return -ll


class TorchMLP:
    name = "mlp_nb"
    refit_months = 3   # same cadence as LightGBM

    def __init__(self, feature_groups: dict[str, list[str]], exclude_groups: tuple[str, ...] = (),
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-4, batch_size: int = 1024, max_epochs: int = 40, patience: int = 4,
                 holdout_frac: float = 0.1, max_train_rows: int = 300_000, refit_all: bool = True,
                 seed: int = 0, threads: int = 8):
        self.groups = feature_groups
        self.exclude_groups = tuple(exclude_groups)
        self.hidden, self.dropout = tuple(hidden), dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.holdout_frac, self.max_train_rows, self.refit_all = holdout_frac, max_train_rows, refit_all
        self.seed, self.threads = seed, threads
        self.fit_seconds = 0.0   # summed over every fit, for the results table
        if exclude_groups:
            self.name = f"{self.name}-no_{'+'.join(exclude_groups)}"

    # ------------------------------------------------------------- torch setup
    def _torch(self):
        import torch
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(self.threads)  # thread count changes float summation order
        return torch

    def _net(self, torch, n_in: int, y_mean: float):
        layers, d = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            d = h
        head = torch.nn.Linear(d, 2)   # (log mu, log alpha)
        with torch.no_grad():          # start at the training mean with mild overdispersion
            head.weight.mul_(0.1)
            head.bias.copy_(torch.tensor([np.log(max(y_mean, 0.05)), np.log(0.1)]))
        return torch.nn.Sequential(*layers, head)

    def _train(self, torch, X, y, epochs: int, X_val=None, y_val=None):
        """Train a fresh net; with a validation set, stop early and keep the best epoch."""
        gen = torch.Generator().manual_seed(self.seed)
        net = self._net(torch, X.shape[1], float(y.mean()))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        best, best_state, best_epoch, bad = np.inf, None, 0, 0
        for epoch in range(1, epochs + 1):
            net.train()
            for idx in torch.randperm(len(Xt), generator=gen).split(self.batch_size):
                out = net(Xt[idx])
                loss = _nb_nll(torch, yt[idx], out[:, 0], out[:, 1].clamp(np.log(1e-4), np.log(5.0))).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if X_val is None:
                continue
            v = self._loss(torch, net, X_val, y_val)
            if v < best - 1e-4:
                best, best_epoch, bad = v, epoch, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net, best_epoch or epochs

    def _loss(self, torch, net, X, y) -> float:
        out = self._forward(torch, net, X)
        return float(_nb_nll(torch, torch.from_numpy(y), torch.from_numpy(out[:, 0]),
                             torch.from_numpy(out[:, 1])).mean())

    def _forward(self, torch, net, X) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(b) for b in torch.from_numpy(X).split(65536)])
        out[:, 1] = out[:, 1].clamp(np.log(1e-4), np.log(5.0))
        return out.numpy()

    # ------------------------------------------------------------- harness API
    def fit(self, train: pd.DataFrame, stat: str) -> None:
        t0 = time.perf_counter()
        torch = self._torch()
        train = train.dropna(subset=[stat]).sort_values("game_date", kind="stable")
        if len(train) > self.max_train_rows:
            train = train.tail(self.max_train_rows)
        feats = [c for g, cols in self.groups.items() if g not in self.exclude_groups for c in cols]
        features = [c for c in dict.fromkeys(feats) if c in train.columns]
        cut = int(len(train) * (1 - self.holdout_frac))
        early, late = train.iloc[:cut], train.iloc[cut:]
        # Early-stopping run: preprocessing fit on the early block only, so the
        # validation block is as unseen as a test month.
        pre = Preprocessor().fit(early, features)
        y_e, y_l = early[stat].to_numpy(np.float32), late[stat].to_numpy(np.float32)
        net, self.best_epoch_ = self._train(torch, pre.transform(early), y_e, self.max_epochs,
                                            pre.transform(late), y_l)
        if self.refit_all:
            # Like LightGBM: refit on every training row for the chosen number of epochs.
            pre = Preprocessor().fit(train, features)
            net, _ = self._train(torch, pre.transform(train), train[stat].to_numpy(np.float32), self.best_epoch_)
        self.pre_, self.net_, self.features_ = pre, net, features
        dt = time.perf_counter() - t0
        self.fit_seconds += dt
        log.info("mlp %s: %d rows, %d inputs, %d epochs, %.0fs", stat, len(train),
                 pre.transform(train.head(1)).shape[1], self.best_epoch_, dt)

    def params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch()
        out = self._forward(torch, self.net_, self.pre_.transform(df))
        return np.exp(out[:, 0]).astype(float), np.exp(out[:, 1]).astype(float)

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        return self.params(df)[0]

    def predict(self, df: pd.DataFrame, stat: str):
        mu, alpha = self.params(df)
        mu = np.clip(mu, 0.02, None)
        return D.negbin(mu, mu + alpha * mu ** 2, D.STAT_MAX[stat])
