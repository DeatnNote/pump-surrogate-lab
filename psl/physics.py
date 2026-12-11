"""
Physics of a centrifugal slurry pump feeding a pipeline (steady state).

Two versions of the physics live here:

  * TRUE simulator   (numpy)  — what the "plant" does. Slurry mixture density and
                               viscosity, slurry head derating, Colebrook friction
                               solved numerically.
  * APPROXIMATE prior (torch)  — what an engineer would write down quickly: clear-water
                               pump curve and the explicit Swamee-Jain friction factor.
                               It ignores the solids. Used as the physics loss and as the
                               physics-only baseline.

The gap between the two is deliberate: real physics models are always incomplete, and
the interesting question is how ML should combine an imperfect physics model with data.

These are textbook relations (affinity laws, Darcy-Weisbach, Colebrook, Thomas viscosity),
with a simplified homogeneous-slurry treatment. They are a stand-in for an expensive
simulator, not a validated slurry-transport model.
"""
import numpy as np

G = 9.81
RHO_W = 1000.0          # kg/m^3
MU_W = 1.0e-3           # Pa.s
N0 = 1450.0             # rpm, reference pump speed
H0 = 45.0               # m, shut-off head at N0
A2 = 900.0              # s^2/m^5, head drop coefficient
Q_BEP0 = 0.12           # m^3/s, best-efficiency flow at N0
ETA_MAX = 0.82
SOLIDS_SG = 2.65        # sand
HEAD_DERATE = 0.6       # head ratio HR = 1 - 0.6*Cv (simplified)

INPUTS = ["speed_rpm", "diameter_m", "length_m", "roughness_mm", "static_head_m",
          "minor_loss_K", "solids_cv"]
OUTPUTS = ["flow_m3s", "head_m", "power_kw"]


# ── True simulator (numpy, vectorised) ───────────────────────────────────────

def mixture(cv):
    rho = RHO_W * (1 + cv * (SOLIDS_SG - 1))
    mu = MU_W * (1 + 2.5 * cv + 10.05 * cv ** 2 + 0.00273 * np.exp(16.6 * cv))  # Thomas (1965)
    return rho, mu


def pump_head(q, n, cv=0.0):
    """Pump head in metres of mixture: affinity laws + slurry head ratio."""
    s = n / N0
    return (1 - HEAD_DERATE * cv) * (H0 * s ** 2 - A2 * q ** 2)


def pump_eff(q, n, cv=0.0):
    qn = q * N0 / n                                   # flow mapped back to N0
    eta = ETA_MAX * (1 - ((qn - Q_BEP0) / Q_BEP0) ** 2)
    eta = eta * (1 - 0.8 * cv)                        # slurry efficiency loss (simplified)
    return np.clip(eta, 0.05, None)


def colebrook(re, rel_rough, iters=40):
    """Darcy friction factor from the implicit Colebrook equation (fixed-point iteration)."""
    re = np.asarray(re, dtype=float)
    x = np.full_like(re, 8.0)                         # x = 1/sqrt(f)
    for _ in range(iters):
        x = -2.0 * np.log10(np.maximum(rel_rough / 3.7 + 2.51 * x / re, 1e-12))
        x = np.maximum(x, 1e-3)                       # keep the iteration in its valid branch
    f = 1.0 / x ** 2
    return np.where(re < 2300, 64.0 / np.maximum(re, 1.0), f)


def system_head(q, d, length, rough_mm, dz, k, cv=0.0):
    rho, mu = mixture(cv)
    area = np.pi * d ** 2 / 4
    v = q / area
    re = rho * v * d / mu
    f = colebrook(np.maximum(re, 1.0), (rough_mm / 1000.0) / d)
    return dz + (f * length / d + k) * v ** 2 / (2 * G)


def operating_point(x, iters=80):
    """
    Solve pump head = system head for flow by bisection (vectorised).
    x: array [n, 7] in INPUTS order. Returns (Q, H, P_kw, ok) where ok=False means the
    pump cannot overcome the static head (no operating point).
    """
    n, d, length, rough, dz, k, cv = [x[:, i] for i in range(7)]
    q_max = np.sqrt(H0 * (n / N0) ** 2 / A2)          # pump head reaches 0
    lo, hi = np.zeros_like(n), q_max.copy()
    g = lambda q: pump_head(q, n, cv) - system_head(q, d, length, rough, dz, k, cv)
    ok = g(np.full_like(n, 1e-6)) > 0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = g(mid) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    q = 0.5 * (lo + hi)
    h = pump_head(q, n, cv)
    rho, _ = mixture(cv)
    p_kw = rho * G * q * h / pump_eff(q, n, cv) / 1000.0
    return q, h, p_kw, ok


# ── Approximate physics prior (torch, differentiable) ────────────────────────

def _torch():
    import torch
    return torch


def approx_pump_head_t(q, n):
    """Clear-water pump curve — ignores solids."""
    return H0 * (n / N0) ** 2 - A2 * q ** 2


def approx_system_head_t(q, d, length, rough_mm, dz, k):
    """Water, explicit Swamee-Jain friction factor — ignores solids."""
    torch = _torch()
    v = q / (np.pi * d ** 2 / 4)
    re = torch.clamp(RHO_W * v * d / MU_W, min=4000.0)
    f = 0.25 / torch.log10((rough_mm / 1000.0) / (3.7 * d) + 5.74 / re ** 0.9) ** 2
    return dz + (f * length / d + k) * v ** 2 / (2 * G)


def approx_power_t(q, h, n):
    torch = _torch()
    qn = q * N0 / n
    eta = torch.clamp(ETA_MAX * (1 - ((qn - Q_BEP0) / Q_BEP0) ** 2), min=0.05)
    return RHO_W * G * q * h / eta / 1000.0


def physics_residuals_t(x_raw, q, h, p):
    """
    Residuals of the approximate physics at predicted outputs, scaled to be O(1):
      r1: predicted head vs. clear-water pump curve
      r2: predicted head vs. water system curve
      r3: predicted power vs. hydraulic power / efficiency
    """
    n, d, length, rough, dz, k = [x_raw[:, i] for i in range(6)]
    r1 = (h - approx_pump_head_t(q, n)) / H0
    r2 = (h - approx_system_head_t(q, d, length, rough, dz, k)) / H0
    r3 = (p - approx_power_t(q, h, n)) / (p.detach().abs() + 1.0)
    return r1, r2, r3


def approx_operating_point(x, iters=80):
    """Physics-only baseline: solve the APPROXIMATE (water, Swamee-Jain) model."""
    n, d, length, rough, dz, k = [x[:, i] for i in range(6)]
    def sys_h(q):
        v = q / (np.pi * d ** 2 / 4)
        re = np.maximum(RHO_W * v * d / MU_W, 4000.0)
        f = 0.25 / np.log10((rough / 1000.0) / (3.7 * d) + 5.74 / re ** 0.9) ** 2
        return dz + (f * length / d + k) * v ** 2 / (2 * G)
    pump = lambda q: H0 * (n / N0) ** 2 - A2 * q ** 2
    lo, hi = np.zeros_like(n), np.sqrt(H0 * (n / N0) ** 2 / A2)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = pump(mid) - sys_h(mid) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    q = 0.5 * (lo + hi)
    h = pump(q)
    qn = q * N0 / n
    eta = np.clip(ETA_MAX * (1 - ((qn - Q_BEP0) / Q_BEP0) ** 2), 0.05, None)
    return q, h, RHO_W * G * q * h / eta / 1000.0
