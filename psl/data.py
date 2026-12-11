"""
Data foundation: sampling design, simulation, sensor noise, schema validation and metadata.

Every dataset written by this module carries a schema (units, allowed ranges) and a metadata
record (seed, domain, row counts, rows rejected and why), so a result can always be traced
back to exactly the data that produced it.
"""
import json
import numpy as np
import pandas as pd

from .physics import INPUTS, OUTPUTS, operating_point

SCHEMA_VERSION = "1.0"

# Units and the physically allowed range for every column (used by validate()).
SCHEMA = {
    "speed_rpm":     {"unit": "rpm",    "min": 500,   "max": 2500},
    "diameter_m":    {"unit": "m",      "min": 0.05,  "max": 0.6},
    "length_m":      {"unit": "m",      "min": 10,    "max": 2000},
    "roughness_mm":  {"unit": "mm",     "min": 0.001, "max": 2.0},
    "static_head_m": {"unit": "m",      "min": 0,     "max": 60},
    "minor_loss_K":  {"unit": "-",      "min": 0,     "max": 50},
    "solids_cv":     {"unit": "vol frac", "min": 0,   "max": 0.4},
    "flow_m3s":      {"unit": "m^3/s",  "min": 0,     "max": 1.0},
    "head_m":        {"unit": "m",      "min": 0,     "max": 100},
    "power_kw":      {"unit": "kW",     "min": 0,     "max": 2000},
}

# Training domain, and an extrapolation domain the models never see labels from:
# faster pump speeds, bigger pipes and denser slurry than anything in training.
TRAIN_DOMAIN = {
    "speed_rpm": (1000, 1600), "diameter_m": (0.15, 0.30), "length_m": (50, 500),
    "roughness_mm": (0.02, 0.5), "static_head_m": (0, 15), "minor_loss_K": (2, 20),
    "solids_cv": (0.0, 0.20),
}
EXTRAP_DOMAIN = dict(TRAIN_DOMAIN, speed_rpm=(1600, 1900), diameter_m=(0.30, 0.40),
                     solids_cv=(0.20, 0.30))


def sample_inputs(n, domain, rng):
    cols = []
    for name in INPUTS:
        lo, hi = domain[name]
        if name in ("length_m", "roughness_mm"):        # spans orders of magnitude
            cols.append(np.exp(rng.uniform(np.log(lo), np.log(hi), n)))
        else:
            cols.append(rng.uniform(lo, hi, n))
    return np.column_stack(cols)


def simulate(n, domain, seed, noise=0.02):
    """
    Draw inputs, run the simulator, drop infeasible rows (no operating point), and add
    multiplicative sensor noise to the outputs. Returns (DataFrame, metadata).
    """
    rng = np.random.default_rng(seed)
    x = sample_inputs(int(n * 1.6) + 20, domain, rng)   # oversample; some are infeasible
    q, h, p, ok = operating_point(x)
    df = pd.DataFrame(x, columns=INPUTS)
    df["flow_m3s"], df["head_m"], df["power_kw"] = q, h, p
    df["flow_true"], df["head_true"], df["power_true"] = q, h, p
    n_infeasible = int((~ok).sum())
    df = df[ok].head(n).reset_index(drop=True)
    if noise > 0:
        for c in OUTPUTS:
            df[c] = df[c] * (1 + rng.normal(0, noise, len(df)))
    meta = {"schema_version": SCHEMA_VERSION, "seed": seed, "n_rows": len(df),
            "noise_rel_sd": noise, "domain": domain,
            "rejected_no_operating_point": n_infeasible}
    return df, meta


def validate(df):
    """
    Check a dataset against the schema. Returns a list of problems (empty = valid):
    missing columns, NaN/inf, values outside physical ranges, non-positive flow.
    """
    problems = []
    for col, spec in SCHEMA.items():
        if col not in df.columns:
            problems.append(f"missing column: {col}")
            continue
        v = df[col].to_numpy(dtype=float)
        if not np.isfinite(v).all():
            problems.append(f"{col}: {int((~np.isfinite(v)).sum())} non-finite values")
        bad = (v < spec["min"]) | (v > spec["max"])
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} values outside [{spec['min']}, {spec['max']}] {spec['unit']}")
    if "flow_m3s" in df and (df["flow_m3s"] <= 0).any():
        problems.append("flow_m3s: non-positive flow at an operating point")
    return problems


def write_dataset(df, meta, path_prefix):
    problems = validate(df)
    if problems:
        raise ValueError("dataset failed validation: " + "; ".join(problems))
    df.to_csv(f"{path_prefix}.csv", index=False)
    with open(f"{path_prefix}.meta.json", "w") as f:
        json.dump({**meta, "schema": SCHEMA}, f, indent=2)
