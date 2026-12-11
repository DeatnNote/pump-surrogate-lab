"""
Study runner (resumable): every (model, train size, seed) result is saved as one JSON file,
so an interrupted run picks up where it stopped.

  python -m psl.study            # main grid: 8 models x n in {50, 200, 1000} x 5 seeds
  python -m psl.study lambda     # physics-loss weight sweep at n=200, 3 seeds
"""
import json
import os
import sys
import time
import warnings

import numpy as np

from .data import EXTRAP_DOMAIN, TRAIN_DOMAIN, simulate, validate, write_dataset
from .models import Surrogate
from .physics import INPUTS, OUTPUTS

warnings.filterwarnings("ignore")
OUT = "results"
TRUE = ["flow_true", "head_true", "power_true"]
MODELS = ["physics_only", "poly", "gp", "mlp", "pinn_train", "pinn_extrap", "pinn_head", "hybrid"]
SIZES = [50, 200, 1000]
SEEDS = [0, 1, 2, 3, 4]


def test_sets():
    os.makedirs(f"{OUT}/data", exist_ok=True)
    te, mte = simulate(3000, TRAIN_DOMAIN, seed=9001, noise=0.0)
    ex, mex = simulate(3000, EXTRAP_DOMAIN, seed=9002, noise=0.0)
    write_dataset(te, mte, f"{OUT}/data/test_in_domain")
    write_dataset(ex, mex, f"{OUT}/data/test_extrapolation")
    return te, ex


def evaluate(model, df):
    pred = model.predict(df[INPUTS].to_numpy())
    true = df[TRUE].to_numpy()
    ape = np.abs(pred / true - 1)
    res = {f"mape_{o}": float(100 * ape[:, j].mean()) for j, o in enumerate(OUTPUTS)}
    res.update({f"p90_ape_{o}": float(100 * np.percentile(ape[:, j], 90)) for j, o in enumerate(OUTPUTS)})
    hi = df["solids_cv"].to_numpy() >= np.percentile(df["solids_cv"], 75)
    res.update({f"mape_{o}_high_cv": float(100 * ape[hi, j].mean()) for j, o in enumerate(OUTPUTS)})
    return res


def run_one(kind, n, seed, te, ex, lam=1.0, tag=""):
    path = f"{OUT}/runs/{kind}{tag}_n{n}_s{seed}.json"
    if os.path.exists(path):
        return
    tr, meta = simulate(n, TRAIN_DOMAIN, seed=seed, noise=0.02)
    assert not validate(tr), validate(tr)
    t0 = time.time()
    m = Surrogate(kind, seed=seed, lam=lam, train_domain=TRAIN_DOMAIN,
                  extrap_domain=EXTRAP_DOMAIN).fit(tr[INPUTS].to_numpy(), tr[OUTPUTS].to_numpy())
    fit_s = time.time() - t0
    t0 = time.time()
    rec = {"model": kind, "n_train": n, "seed": seed, "lam": lam, "fit_seconds": fit_s,
           "in_domain": evaluate(m, te), "extrapolation": evaluate(m, ex)}
    rec["predict_seconds_6000"] = time.time() - t0
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"{kind}{tag} n={n} s={seed} fit {fit_s:.0f}s  "
          f"in {rec['in_domain']['mape_flow_m3s']:.1f}/{rec['in_domain']['mape_head_m']:.1f}/{rec['in_domain']['mape_power_kw']:.1f}  "
          f"ext {rec['extrapolation']['mape_flow_m3s']:.1f}/{rec['extrapolation']['mape_head_m']:.1f}/{rec['extrapolation']['mape_power_kw']:.1f}",
          flush=True)


def main(mode="grid"):
    te, ex = test_sets()
    if mode == "lambda":
        for lam in (0.1, 1.0, 10.0):
            for kind in ("pinn_extrap", "pinn_head"):
                for seed in SEEDS[:3]:
                    run_one(kind, 200, seed, te, ex, lam=lam, tag=f"_lam{lam}")
        return
    for n in SIZES:
        for seed in SEEDS:
            for kind in MODELS:
                run_one(kind, n, seed, te, ex)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "grid")
