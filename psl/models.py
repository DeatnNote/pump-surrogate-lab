"""
Surrogate models for the pump operating point.

  physics_only  — solve the approximate (clear-water) physics; no data
  poly          — ridge regression on degree-3 polynomial features (log outputs)
  gp            — Gaussian process, RBF + white noise (log outputs)
  mlp           — neural network trained on data only
  pinn_train    — same network + approximate-physics residual loss at unlabelled
                  collocation points inside the training domain
  pinn_extrap   — same, but collocation points also cover the extrapolation domain
                  (the physics loss needs no labels, so it can be evaluated anywhere)
  pinn_head     — pinn_extrap, but the physics loss keeps only the two HEAD equations
                  (the approximate power formula ignores slurry density, so it is left out)
  hybrid        — physics-only prediction + a neural network that learns the correction
                  (grey-box / residual model)

All networks predict log(Q), log(H), log(P) so outputs stay positive, and all of them use
early stopping: 20% of the training rows are held out, and the weights with the lowest
validation data-loss are kept. (Without it, the hybrid's small correction term — about the
same size as the 2% sensor noise — was fitted to the noise.)
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .physics import approx_operating_point, physics_residuals_t

torch.set_num_threads(4)


class InputScaler:
    """Standardise inputs (log for length and roughness) using TRAINING statistics only."""
    LOG_COLS = (2, 3)

    def fit(self, x):
        z = self._pre(x)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-9
        return self

    def _pre(self, x):
        z = np.array(x, dtype=float, copy=True)
        for c in self.LOG_COLS:
            z[:, c] = np.log(z[:, c])
        return z

    def transform(self, x):
        return (self._pre(x) - self.mu) / self.sd


class Net(nn.Module):
    def __init__(self, d_in=7, width=64, d_out=3):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                               nn.Linear(width, width), nn.Tanh(), nn.Linear(width, d_out))

    def forward(self, z):
        return self.f(z)


def _fit_net(z, y_log, y_mu, y_sd, seed, epochs, colloc_raw=None, colloc_z=None, lam=0.0,
             wd=1e-5, terms=(1, 1, 1), val_frac=0.2, check_every=20):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    perm = np.random.default_rng(seed).permutation(len(z))
    n_val = max(5, int(val_frac * len(z)))
    vi, ti = perm[:n_val], perm[n_val:]
    zall = torch.tensor(z, dtype=torch.float32)
    yall = torch.tensor((y_log - y_mu) / y_sd, dtype=torch.float32)
    zt, yt, zv, yv = zall[ti], yall[ti], zall[vi], yall[vi]
    best, best_state = float("inf"), None
    if colloc_raw is not None:
        cr = torch.tensor(colloc_raw, dtype=torch.float32)
        cz = torch.tensor(colloc_z, dtype=torch.float32)
        mu_t, sd_t = torch.tensor(y_mu, dtype=torch.float32), torch.tensor(y_sd, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(zt) - yt) ** 2).mean()
        if lam > 0:
            out = torch.exp(net(cz) * sd_t + mu_t)
            r1, r2, r3 = physics_residuals_t(cr, out[:, 0], out[:, 1], out[:, 2])
            w1, w2, w3 = terms
            loss = loss + lam * (w1 * r1 ** 2 + w2 * r2 ** 2 + w3 * r3 ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if _ % check_every == 0 or _ == epochs - 1:
            with torch.no_grad():
                v = ((net(zv) - yv) ** 2).mean().item()
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


class Surrogate:
    def __init__(self, kind, seed=0, epochs=3000, lam=1.0, n_colloc=2048,
                 train_domain=None, extrap_domain=None):
        self.kind, self.seed, self.epochs, self.lam = kind, seed, epochs, lam
        self.n_colloc, self.train_domain, self.extrap_domain = n_colloc, train_domain, extrap_domain

    def fit(self, x, y):
        y_log = np.log(y)
        self.scaler = InputScaler().fit(x)
        z = self.scaler.transform(x)
        if self.kind == "physics_only":
            return self
        if self.kind == "poly":
            self.m = make_pipeline(PolynomialFeatures(3), StandardScaler(), Ridge(alpha=1.0)).fit(z, y_log)
            return self
        if self.kind == "gp":
            kern = ConstantKernel(1.0) * RBF(length_scale=np.ones(z.shape[1])) + WhiteKernel(1e-3)
            self.y_mu, self.y_sd = y_log.mean(0), y_log.std(0)
            yz = (y_log - self.y_mu) / self.y_sd
            self.m = [GaussianProcessRegressor(kern, normalize_y=False, random_state=self.seed,
                                               n_restarts_optimizer=1).fit(z, yz[:, j]) for j in range(3)]
            return self
        if self.kind == "hybrid":
            base = np.log(np.column_stack(approx_operating_point(x)))
            resid = y_log - base
            self.y_mu, self.y_sd = resid.mean(0), resid.std(0) + 1e-9
            self.net = _fit_net(z, resid, self.y_mu, self.y_sd, self.seed, self.epochs)
            return self
        # mlp / pinn
        self.y_mu, self.y_sd = y_log.mean(0), y_log.std(0)
        colloc_raw = colloc_z = None
        lam = 0.0
        terms = (1, 1, 0) if self.kind == "pinn_head" else (1, 1, 1)
        if self.kind in ("pinn_train", "pinn_extrap", "pinn_head"):
            from .data import sample_inputs
            rng = np.random.default_rng(1000 + self.seed)
            parts = [sample_inputs(self.n_colloc, self.train_domain, rng)]
            if self.kind in ("pinn_extrap", "pinn_head"):
                parts.append(sample_inputs(self.n_colloc, self.extrap_domain, rng))
            colloc_raw = np.vstack(parts)
            colloc_z = self.scaler.transform(colloc_raw)
            lam = self.lam
        self.net = _fit_net(z, y_log, self.y_mu, self.y_sd, self.seed, self.epochs,
                            colloc_raw, colloc_z, lam, terms=terms)
        return self

    def predict(self, x):
        if self.kind == "physics_only":
            return np.column_stack(approx_operating_point(x))
        z = self.scaler.transform(x)
        if self.kind == "poly":
            return np.exp(self.m.predict(z))
        if self.kind == "gp":
            out = np.column_stack([m.predict(z) for m in self.m])
            return np.exp(out * self.y_sd + self.y_mu)
        with torch.no_grad():
            out = self.net(torch.tensor(z, dtype=torch.float32)).numpy() * self.y_sd + self.y_mu
        if self.kind == "hybrid":
            out = out + np.log(np.column_stack(approx_operating_point(x)))
        return np.exp(out)
