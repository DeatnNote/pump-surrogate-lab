# Pump Surrogate Lab: physics-informed ML for a slurry pump and pipeline

How should an ML surrogate combine an **imperfect physics model** with **scarce, noisy data**?

This project simulates the operating point of a centrifugal slurry pump feeding a pipeline (flow, head and power from pump speed, pipe geometry, roughness, static head, minor losses and solids concentration). It then compares eight surrogate models: physics only, classical regression, a Gaussian process, a plain neural net, three physics-informed neural nets (PINNs), and a hybrid physics + ML model. They're tested inside the training range and in an **extrapolation** region: faster pumps, bigger pipes and denser slurry than anything seen in training.

> **All data are simulated.** The "true" simulator is a textbook steady-state model, not a validated slurry-transport model and not any manufacturer's method:
> - affinity laws
> - Darcy–Weisbach with the Colebrook friction factor solved numerically
> - homogeneous slurry density
> - Thomas viscosity
> - a simplified head-derating rule
>
> It stands in for an expensive simulator or test rig, so the absolute numbers matter less than how the methods compare.

## The setup

- **True simulator** (`psl/physics.py`): solves *pump head = system head* for the flow by bisection, with the implicit Colebrook equation solved by fixed-point iteration. It includes slurry effects: mixture density and viscosity, head derating, and efficiency loss.
- **Approximate physics**: what an engineer might write down quickly. It uses a clear-water pump curve and the explicit Swamee–Jain friction factor, and **ignores the solids**. It's roughly 3% off on flow and head, but 15–37% off on power, because power depends directly on slurry density. This deliberate gap is the point of the study: real physics models are always incomplete.
- **Data** (`psl/data.py`):
  - training sets of 50, 200 or 1,000 rows, with 2% multiplicative sensor noise
  - noise-free test sets of 3,000 rows in the training domain and 3,000 in the extrapolation domain
  - every dataset is checked against a schema of units and physical ranges, and written with a metadata record (seed, domain, rows rejected and why)
- **Models** (`psl/models.py`):

| Model | What it is |
|---|---|
| Physics only | Solve the approximate (water) model; no data |
| Polynomial ridge / Gaussian process / neural net | Data only |
| PINN, physics in training domain | Neural net + approximate-physics residual loss at unlabelled points inside the training range |
| PINN, physics extended | Same, with physics points also in the extrapolation region (the physics loss needs no labels, so it can be applied anywhere) |
| PINN, head physics only | Same as extended, but keeps only the two head equations and drops the wrong power formula |
| Hybrid | Physics-only prediction + a neural net that learns the correction |

All neural nets use early stopping on a 20% validation split. Every result is the mean ± sd over 5 seeds.

## Findings

Full tables are in [RESULTS.md](RESULTS.md). Errors are mean absolute % error against the true simulator.

**1. With little data, the hybrid model wins by a wide margin.** With **50** training samples, in the training domain (flow / head / power):

| | Flow | Head | Power |
|---|---|---|---|
| Physics only | 2.8% | 3.1% | 15.2% |
| Neural net, data only | 8.5% | 9.0% | 6.6% |
| Gaussian process | 3.4% | 4.4% | 3.0% |
| **Hybrid** | **1.3%** | **1.2%** | **1.7%** |

With 50 samples, the hybrid is about as accurate as the data-only models are with 1,000 (GP: 0.7 / 0.8 / 0.7%; neural net: 0.9 / 1.0 / 0.9%). At 1,000 samples the hybrid is still best on flow and head (0.5 / 0.3%), but the GP edges it on power (0.7% vs. 0.8%).

**2. Data-only models break when extrapolating, and physics fixes the parts it knows.**
- **Head error in the extrapolation region, n = 50:** neural net 31%, Gaussian process 18%, hybrid 2.9%. The polynomial model blows up completely.
- **Even with 1,000 samples:** neural net 9.9% and GP 7.8%, against 1.0% for the hybrid.
- **But physics alone was better still with little data.** The physics-only model's extrapolated head error is 1.5%. The hybrid is worse than that at 50 and 200 samples (2.9% and 1.7%), and only beats it at 1,000 (1.0%). A correction learned from little data can *add* error outside the range it was trained on, so check a hybrid against plain physics before trusting it for extrapolation.

**3. A physics loss built on *wrong* physics hurts, even with lots of data.** The two full-physics PINNs kept the water-only power formula in their loss.
- **Inside the training domain, n = 1,000:** their power error stayed at 3.5–4.6%, against 0.9% for a plain neural net.
- **In the extrapolation region:** the PINN with extended physics points had its power error pulled to 35%, essentially the physics-only answer (36.7%).
- **Fix:** keep only the trustworthy equations (head). The head-only PINN reaches 0.8% power error in-domain and 13% when extrapolating.

**4. Physics constraints only help where they're applied.** Extrapolated head error at n = 50:
- 26.7% with physics points only in the training range
- 14.8% with points extended into the new region, but with the wrong power physics still in the loss
- 4.5% with extended points and head physics only

**5. Nothing extrapolates power well, because nothing knows the missing physics.**
- The best extrapolated power errors are 11–13% (hybrid) and 7.1 ± 4.8% (GP at n = 1,000, but highly variable between seeds).
- No method can learn the effect of denser slurry than it has ever seen when the physics doesn't describe it. The honest fix is better physics, or data in that region.

**6. Cost.** The hybrid trains in about 8–13 s on a CPU, against 39–52 s for each PINN. It's the most accurate *and* among the cheapest to train.

**What I'd recommend for a real system:** use the best available physics model as the backbone and learn a correction on top (the hybrid). Add physics losses only for equations you trust. Report extrapolation error separately, and don't trust any model's power prediction outside the measured range of solids concentration.

## Physics-loss weight

The weight λ on the physics loss was swept over 0.1, 1 and 10 at n = 200 (3 seeds); the main grid uses λ = 1. Extrapolation error:

| Model | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|
| Head physics only: head error | 9.3% | 3.7% | 2.4% |
| Full (incl. wrong power physics): power error | 32.3% | 34.4% | 35.8% |

A higher weight helps when the physics is right: extrapolated head error drops from 9.3% to 2.4%. When the physics is wrong, a higher weight hurts, pulling power further toward the wrong water-only answer. The weight can't fix bad physics; it only decides how strongly you trust it.

## Run it

```bash
pip install -r requirements.txt
python -m pytest              # 15 tests: physics, data validation, models
python -m psl.study           # main grid, about 45 min on a laptop CPU (resumable)
python -m psl.study lambda    # physics-loss weight sweep
python -m psl.report          # writes RESULTS.md and results/error_vs_data.png
```

## Tests

- Colebrook matches the Moody-chart value at Re = 10⁵, ε/D = 10⁻⁴, and the laminar branch is correct.
- The solved operating point balances pump and system head to within 10⁻⁶ m.
- The affinity laws and the slurry effects point the right way, and an infeasible static head is detected.
- The approximate physics' residuals are zero at its own solution.
- Schema validation catches missing columns, non-finite values and out-of-range values.
- The extrapolation domain lies outside the training domain.
- Simulation is reproducible.
- **Regression test for a real bug:** before early stopping was added, the hybrid's correction network memorised the 2% sensor noise, and its error plateaued near 2% however much data it had.

## Limitations

- The data are simulated, and the simulator is a simplified steady-state model with no transient behaviour, wear, cavitation or settling-slurry regimes.
- The models were only tried on smooth, low-dimensional inputs (7 inputs, 3 outputs). Real surrogates of CFD or finite-element simulations deal with fields and far higher dimensions.
- The simulator here is cheap, so the usual reason for a surrogate, speed over an expensive simulator, isn't measured.
- The PINNs use soft constraints with a single weight and no adaptive weighting.

## Layout

| File | Contents |
|---|---|
| `psl/physics.py` | True simulator (numpy) and approximate physics (numpy + differentiable torch) |
| `psl/data.py` | Sampling design, simulation, sensor noise, schema validation, metadata |
| `psl/models.py` | The eight surrogates and early-stopped training |
| `psl/study.py` | Resumable experiment runner (one JSON file per run) |
| `psl/report.py` | Builds RESULTS.md and the figure from the run files |
| `tests/` | 15 pytest tests |
