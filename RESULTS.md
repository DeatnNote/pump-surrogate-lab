# Results

All numbers are generated from `results/runs/*.json` by `python -m psl.report`. Data are simulated (see README); test sets have no noise, training sets have 2% sensor noise. Mean ± sd over 5 seeds. MAPE = mean absolute percentage error against the true simulator.

## n = 50 training samples — inside the training domain

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.8 | 3.1 | 15.2 | 25.8 |
| Polynomial ridge | 11.0 ± 1.6 | 14.5 ± 0.9 | 12.3 ± 1.1 | 25.1 |
| Gaussian process | 3.4 ± 0.5 | 4.4 ± 0.9 | 3.0 ± 0.7 | 6.4 |
| Neural net (data only) | 8.5 ± 0.9 | 9.0 ± 1.1 | 6.6 ± 0.8 | 13.7 |
| PINN, physics in training domain | 5.5 ± 1.3 | 7.1 ± 1.7 | 9.5 ± 3.2 | 18.2 |
| PINN, physics extended to new region | 5.4 ± 1.3 | 6.8 ± 2.0 | 9.0 ± 3.4 | 17.6 |
| PINN, head physics only (extended) | 2.8 ± 0.2 | 3.5 ± 0.4 | 4.5 ± 0.7 | 9.7 |
| Hybrid: physics + learned correction | 1.3 ± 0.3 | 1.2 ± 0.2 | 1.7 ± 0.2 | 3.4 |

## n = 50 training samples — extrapolation (faster pump, bigger pipe, denser slurry)

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.3 | 1.5 | 36.7 | 40.9 |
| Polynomial ridge | 1739.3 ± 1461.3 | 56.5 ± 8.6 | 8783.4 ± 14438.7 | 16178.2 |
| Gaussian process | 11.7 ± 6.0 | 17.6 ± 10.6 | 17.4 ± 9.6 | 31.2 |
| Neural net (data only) | 13.2 ± 4.6 | 31.1 ± 6.1 | 27.2 ± 6.4 | 38.4 |
| PINN, physics in training domain | 5.7 ± 2.6 | 26.7 ± 10.1 | 30.2 ± 7.0 | 40.9 |
| PINN, physics extended to new region | 3.0 ± 0.5 | 14.8 ± 9.1 | 34.2 ± 1.2 | 42.5 |
| PINN, head physics only (extended) | 2.3 ± 0.1 | 4.5 ± 1.5 | 24.3 ± 4.9 | 33.0 |
| Hybrid: physics + learned correction | 1.3 ± 0.7 | 2.9 ± 1.3 | 12.6 ± 1.9 | 17.3 |

## n = 200 training samples — inside the training domain

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.8 | 3.1 | 15.2 | 25.8 |
| Polynomial ridge | 2.5 ± 0.3 | 3.1 ± 0.2 | 3.1 ± 0.3 | 6.6 |
| Gaussian process | 1.3 ± 0.1 | 1.7 ± 0.1 | 1.4 ± 0.1 | 3.0 |
| Neural net (data only) | 2.9 ± 0.3 | 2.9 ± 0.2 | 2.6 ± 0.4 | 5.5 |
| PINN, physics in training domain | 3.9 ± 0.9 | 4.7 ± 0.7 | 5.4 ± 0.5 | 10.5 |
| PINN, physics extended to new region | 3.6 ± 0.1 | 4.1 ± 0.4 | 4.7 ± 0.3 | 9.3 |
| PINN, head physics only (extended) | 1.9 ± 0.1 | 2.3 ± 0.1 | 2.3 ± 0.1 | 4.9 |
| Hybrid: physics + learned correction | 0.8 ± 0.1 | 0.7 ± 0.1 | 1.2 ± 0.2 | 2.5 |

## n = 200 training samples — extrapolation (faster pump, bigger pipe, denser slurry)

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.3 | 1.5 | 36.7 | 40.9 |
| Polynomial ridge | 90.5 ± 20.5 | 17.5 ± 4.6 | 100.8 ± 42.9 | 194.2 |
| Gaussian process | 10.3 ± 6.9 | 11.6 ± 6.5 | 10.7 ± 5.2 | 20.0 |
| Neural net (data only) | 5.4 ± 2.5 | 18.8 ± 2.8 | 16.0 ± 2.9 | 25.8 |
| PINN, physics in training domain | 3.5 ± 0.9 | 19.3 ± 3.7 | 20.8 ± 5.2 | 30.7 |
| PINN, physics extended to new region | 2.6 ± 0.2 | 6.1 ± 0.5 | 35.1 ± 1.7 | 43.3 |
| PINN, head physics only (extended) | 2.0 ± 0.4 | 4.0 ± 0.6 | 16.0 ± 4.6 | 23.4 |
| Hybrid: physics + learned correction | 1.3 ± 0.5 | 1.7 ± 0.8 | 12.0 ± 0.8 | 16.7 |

## n = 1000 training samples — inside the training domain

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.8 | 3.1 | 15.2 | 25.8 |
| Polynomial ridge | 0.8 ± 0.1 | 1.2 ± 0.1 | 0.9 ± 0.1 | 1.8 |
| Gaussian process | 0.7 ± 0.1 | 0.8 | 0.7 | 1.4 |
| Neural net (data only) | 0.9 | 1.0 ± 0.1 | 0.9 | 1.8 |
| PINN, physics in training domain | 3.2 ± 0.2 | 3.3 ± 0.2 | 4.6 ± 0.2 | 8.6 |
| PINN, physics extended to new region | 2.6 ± 0.1 | 2.7 ± 0.1 | 3.5 ± 0.2 | 6.5 |
| PINN, head physics only (extended) | 0.8 ± 0.1 | 1.0 | 0.8 | 1.7 |
| Hybrid: physics + learned correction | 0.5 ± 0.1 | 0.3 | 0.8 ± 0.1 | 1.6 |

## n = 1000 training samples — extrapolation (faster pump, bigger pipe, denser slurry)

| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |
|---|---|---|---|---|
| Physics only (water model) | 2.3 | 1.5 | 36.7 | 40.9 |
| Polynomial ridge | 15.2 ± 6.4 | 10.5 ± 5.3 | 8.2 ± 3.2 | 16.7 |
| Gaussian process | 9.0 ± 3.7 | 7.8 ± 3.4 | 7.1 ± 4.8 | 13.5 |
| Neural net (data only) | 3.4 ± 0.9 | 9.9 ± 3.8 | 12.0 ± 1.5 | 19.4 |
| PINN, physics in training domain | 5.4 ± 1.1 | 11.3 ± 4.8 | 15.9 ± 4.3 | 23.4 |
| PINN, physics extended to new region | 2.2 ± 0.3 | 4.1 ± 0.5 | 35.2 ± 0.2 | 43.0 |
| PINN, head physics only (extended) | 2.3 ± 0.1 | 3.1 ± 0.4 | 13.2 ± 4.0 | 19.5 |
| Hybrid: physics + learned correction | 1.0 ± 0.3 | 1.0 ± 0.3 | 10.8 ± 0.9 | 15.3 |

## Physics-loss weight (λ), n = 200, extrapolation

| Model | λ | Flow MAPE % | Head MAPE % | Power MAPE % |
|---|---|---|---|---|
| PINN, physics extended to new region | 0.1 | 2.1 ± 0.3 | 9.9 ± 1.7 | 32.3 ± 1.1 |
| PINN, physics extended to new region | 1 | 2.7 ± 0.1 | 6.2 ± 0.7 | 34.4 ± 0.3 |
| PINN, physics extended to new region | 10 | 2.3 ± 0.3 | 3.6 ± 0.1 | 35.8 ± 0.3 |
| PINN, head physics only (extended) | 0.1 | 2.1 ± 0.2 | 9.3 ± 1.4 | 15.1 ± 1.6 |
| PINN, head physics only (extended) | 1 | 2.1 ± 0.3 | 3.7 ± 0.5 | 15.4 ± 4.6 |
| PINN, head physics only (extended) | 10 | 2.4 | 2.4 ± 0.2 | 13.6 ± 3.1 |

## Densest slurry quarter of the in-domain test set (n = 200)

| Model | Head MAPE %, high Cv | Power MAPE %, high Cv |
|---|---|---|
| Physics only (water model) | 5.5 | 25.3 |
| Polynomial ridge | 3.4 | 3.3 |
| Gaussian process | 1.7 | 1.5 |
| Neural net (data only) | 3.1 | 2.7 |
| PINN, physics in training domain | 7.3 | 8.1 |
| PINN, physics extended to new region | 5.6 | 6.9 |
| PINN, head physics only (extended) | 2.7 | 2.4 |
| Hybrid: physics + learned correction | 0.9 | 1.3 |

## Mean fit time (seconds, CPU)

| Model | n=50 | n=200 | n=1000 |
|---|---|---|---|
| Physics only (water model) | 0 | 0 | 0 |
| Polynomial ridge | 0 | 0 | 0 |
| Gaussian process | 0 | 2 | 39 |
| Neural net (data only) | 8 | 8 | 14 |
| PINN, physics in training domain | 40 | 39 | 44 |
| PINN, physics extended to new region | 48 | 47 | 52 |
| PINN, head physics only (extended) | 47 | 47 | 52 |
| Hybrid: physics + learned correction | 8 | 9 | 13 |

![Error vs. training data](results/error_vs_data.png)
