import numpy as np

from psl.data import EXTRAP_DOMAIN, TRAIN_DOMAIN, simulate
from psl.models import InputScaler, Surrogate
from psl.physics import INPUTS, OUTPUTS


def _data(n=120, seed=0):
    df, _ = simulate(n, TRAIN_DOMAIN, seed=seed, noise=0.0)
    return df[INPUTS].to_numpy(), df[OUTPUTS].to_numpy()


def test_scaler_uses_training_statistics_only():
    x, _ = _data()
    s = InputScaler().fit(x)
    z = s.transform(x)
    assert np.allclose(z.mean(0), 0, atol=1e-9) and np.allclose(z.std(0), 1, atol=1e-6)


def test_every_model_predicts_positive_outputs():
    x, y = _data()
    for kind in ["physics_only", "poly", "mlp", "pinn_head", "hybrid"]:
        m = Surrogate(kind, epochs=200, n_colloc=128, train_domain=TRAIN_DOMAIN,
                      extrap_domain=EXTRAP_DOMAIN).fit(x, y)
        p = m.predict(x[:20])
        assert p.shape == (20, 3) and (p > 0).all(), kind


def test_mlp_learns_better_than_mean_baseline():
    x, y = _data(300)
    xt, yt = _data(300, seed=1)
    m = Surrogate("mlp", epochs=1500).fit(x, y)
    err_model = np.mean(np.abs(m.predict(xt) / yt - 1))
    err_mean = np.mean(np.abs(y.mean(0) / yt - 1))
    assert err_model < 0.5 * err_mean


def test_hybrid_correction_does_not_fit_sensor_noise():
    # Regression test: before early stopping, the hybrid's correction network memorised the
    # 2% sensor noise and its error plateaued near 2% however much data it had (only slightly
    # better than physics alone). With early stopping it must beat physics-only clearly.
    df, _ = simulate(400, TRAIN_DOMAIN, seed=11, noise=0.02)
    te, _ = simulate(800, TRAIN_DOMAIN, seed=12, noise=0.0)
    x, y = df[INPUTS].to_numpy(), df[OUTPUTS].to_numpy()
    true = te[["flow_true", "head_true", "power_true"]].to_numpy()
    err = lambda m: np.mean(np.abs(m.predict(te[INPUTS].to_numpy()) / true - 1), axis=0)
    hyb = err(Surrogate("hybrid", epochs=1500).fit(x, y))
    phys = err(Surrogate("physics_only").fit(x, y))
    assert (hyb[:2] < 0.6 * phys[:2]).all(), (hyb, phys)
