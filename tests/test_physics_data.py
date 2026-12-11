import numpy as np
import pandas as pd
import pytest
import torch

from psl.data import EXTRAP_DOMAIN, TRAIN_DOMAIN, simulate, validate
from psl.physics import (INPUTS, approx_operating_point, colebrook, operating_point,
                         physics_residuals_t, pump_head, system_head)


def test_colebrook_matches_textbook_value():
    # Moody chart: Re = 1e5, eps/D = 1e-4  ->  f ~= 0.0185
    f = colebrook(np.array([1e5]), 1e-4)[0]
    assert abs(f - 0.0185) < 0.0005


def test_colebrook_laminar_branch():
    assert colebrook(np.array([1000.0]), 1e-4)[0] == pytest.approx(64 / 1000)


def test_operating_point_balances_pump_and_system():
    df, _ = simulate(200, TRAIN_DOMAIN, seed=0, noise=0.0)
    x = df[INPUTS].to_numpy()
    q = df["flow_true"].to_numpy()
    n, d, L, e, dz, k, cv = [x[:, i] for i in range(7)]
    gap = pump_head(q, n, cv) - system_head(q, d, L, e, dz, k, cv)
    assert np.max(np.abs(gap)) < 1e-6


def test_affinity_law_more_speed_more_flow():
    x = np.array([[1200, 0.2, 200, 0.1, 5, 5, 0.1], [1500, 0.2, 200, 0.1, 5, 5, 0.1]])
    q, h, p, ok = operating_point(x)
    assert ok.all() and q[1] > q[0] and p[1] > p[0]


def test_infeasible_when_static_head_exceeds_shutoff():
    x = np.array([[1000, 0.2, 200, 0.1, 40, 5, 0.1]])   # 40 m > shut-off head at 1000 rpm (~21 m)
    *_, ok = operating_point(x)
    assert not ok[0]


def test_slurry_reduces_flow_vs_water():
    base = [1400, 0.2, 200, 0.1, 5, 5]
    q, *_ = operating_point(np.array([base + [0.0], base + [0.25]]))
    assert q[1] < q[0]


def test_approx_physics_exact_for_clear_water_head():
    # With no solids, the approximate model differs only by Swamee-Jain vs Colebrook (<2%).
    df, _ = simulate(300, dict(TRAIN_DOMAIN, solids_cv=(0.0, 0.0)), seed=3, noise=0.0)
    q, h, _ = approx_operating_point(df[INPUTS].to_numpy())
    assert np.mean(np.abs(q / df["flow_true"] - 1)) < 0.02


def test_physics_residuals_zero_at_approx_solution():
    df, _ = simulate(100, TRAIN_DOMAIN, seed=4, noise=0.0)
    x = df[INPUTS].to_numpy()
    q, h, p = approx_operating_point(x)
    t = lambda a: torch.tensor(a, dtype=torch.float64)
    r1, r2, r3 = physics_residuals_t(t(x), t(q), t(h), t(p))
    assert max(r1.abs().max(), r2.abs().max(), r3.abs().max()) < 1e-4


def test_validate_flags_bad_rows():
    df, _ = simulate(50, TRAIN_DOMAIN, seed=5)
    assert validate(df) == []
    bad = df.copy()
    bad.loc[0, "diameter_m"] = -1
    bad.loc[1, "head_m"] = np.nan
    problems = validate(bad.drop(columns=["power_kw"]))
    assert any("diameter_m" in p for p in problems)
    assert any("head_m" in p and "non-finite" in p for p in problems)
    assert any("missing column: power_kw" in p for p in problems)


def test_extrapolation_domain_is_outside_training():
    assert EXTRAP_DOMAIN["speed_rpm"][0] >= TRAIN_DOMAIN["speed_rpm"][1]
    assert EXTRAP_DOMAIN["diameter_m"][0] >= TRAIN_DOMAIN["diameter_m"][1]
    assert EXTRAP_DOMAIN["solids_cv"][0] >= TRAIN_DOMAIN["solids_cv"][1]


def test_simulation_is_reproducible():
    a, _ = simulate(30, TRAIN_DOMAIN, seed=7)
    b, _ = simulate(30, TRAIN_DOMAIN, seed=7)
    pd.testing.assert_frame_equal(a, b)
