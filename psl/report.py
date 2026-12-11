"""Build RESULTS.md and figures from results/runs/*.json.   python -m psl.report"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results"
LABEL = {"physics_only": "Physics only (water model)", "poly": "Polynomial ridge", "gp": "Gaussian process",
         "mlp": "Neural net (data only)", "pinn_train": "PINN, physics in training domain",
         "pinn_extrap": "PINN, physics extended to new region", "pinn_head": "PINN, head physics only (extended)",
         "hybrid": "Hybrid: physics + learned correction"}
ORDER = list(LABEL)
OUTS = [("flow_m3s", "Flow"), ("head_m", "Head"), ("power_kw", "Power")]


def load():
    rows = []
    for p in glob.glob(f"{OUT}/runs/*.json"):
        r = json.load(open(p))
        tag = "lam" if "_lam" in os.path.basename(p) else "grid"
        for split in ("in_domain", "extrapolation"):
            rows.append({"model": r["model"], "n": r["n_train"], "seed": r["seed"], "lam": r["lam"],
                         "tag": tag, "split": split, "fit_s": r["fit_seconds"], **r[split]})
    return pd.DataFrame(rows)


def fmt(m, s):
    return f"{m:.1f} ± {s:.1f}" if s >= 0.05 else f"{m:.1f}"


def table(df, split, n):
    d = df[(df.tag == "grid") & (df.split == split) & (df.n == n)]
    lines = ["| Model | Flow MAPE % | Head MAPE % | Power MAPE % | Worst-10% power error % |", "|---|---|---|---|---|"]
    for m in ORDER:
        g = d[d.model == m]
        if g.empty:
            continue
        cells = [fmt(g[f"mape_{o}"].mean(), g[f"mape_{o}"].std()) for o, _ in OUTS]
        lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + f" | {g['p90_ape_power_kw'].mean():.1f} |")
    return "\n".join(lines)


def figure(df):
    d = df[df.tag == "grid"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for i, split in enumerate(("in_domain", "extrapolation")):
        for j, (o, name) in enumerate(OUTS):
            ax = axes[i, j]
            for m in ORDER:
                g = d[(d.model == m) & (d.split == split)].groupby("n")[f"mape_{o}"]
                if g.ngroups == 0:
                    continue
                mu, sd = g.mean(), g.std()
                ls = "--" if m == "physics_only" else "-"
                ax.errorbar(mu.index, mu.values, yerr=sd.values, marker="o", ms=3, lw=1.4, ls=ls,
                            capsize=2, label=LABEL[m])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{name} — {'in training domain' if split == 'in_domain' else 'extrapolation'}", fontsize=10)
            ax.grid(alpha=0.3, which="both")
            if j == 0:
                ax.set_ylabel("Mean abs. % error (log)")
            if i == 1:
                ax.set_xlabel("Training samples")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Surrogate error vs. training data (mean ± sd over 5 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/error_vs_data.png", dpi=140)


def main():
    df = load()
    figure(df)
    lines = ["# Results", "",
             "All numbers are generated from `results/runs/*.json` by `python -m psl.report`. "
             "Data are simulated (see README); test sets have no noise, training sets have 2% sensor noise. "
             "Mean ± sd over 5 seeds. MAPE = mean absolute percentage error against the true simulator.", ""]
    for n in (50, 200, 1000):
        for split, title in (("in_domain", "inside the training domain"), ("extrapolation", "extrapolation (faster pump, bigger pipe, denser slurry)")):
            lines += [f"## n = {n} training samples — {title}", "", table(df, split, n), ""]
    lam = df[(df.tag == "lam") & (df.split == "extrapolation")]
    if not lam.empty:
        lines += ["## Physics-loss weight (λ), n = 200, extrapolation", "",
                  "| Model | λ | Flow MAPE % | Head MAPE % | Power MAPE % |", "|---|---|---|---|---|"]
        for m in ("pinn_extrap", "pinn_head"):
            for l in sorted(lam.lam.unique()):
                g = lam[(lam.model == m) & (lam.lam == l)]
                if g.empty:
                    continue
                lines.append(f"| {LABEL[m]} | {l:g} | " + " | ".join(
                    fmt(g[f"mape_{o}"].mean(), g[f"mape_{o}"].std()) for o, _ in OUTS) + " |")
        lines.append("")
    hi = df[(df.tag == "grid") & (df.split == "in_domain") & (df.n == 200)]
    lines += ["## Densest slurry quarter of the in-domain test set (n = 200)", "",
              "| Model | Head MAPE %, high Cv | Power MAPE %, high Cv |", "|---|---|---|"]
    for m in ORDER:
        g = hi[hi.model == m]
        if not g.empty:
            lines.append(f"| {LABEL[m]} | {g['mape_head_m_high_cv'].mean():.1f} | {g['mape_power_kw_high_cv'].mean():.1f} |")
    fit = df[(df.tag == "grid") & (df.split == "in_domain")].groupby(["model", "n"]).fit_s.mean().unstack()
    lines += ["", "## Mean fit time (seconds, CPU)", "", "| Model | n=50 | n=200 | n=1000 |", "|---|---|---|---|"]
    for m in ORDER:
        if m in fit.index:
            lines.append(f"| {LABEL[m]} | " + " | ".join(f"{fit.loc[m, n]:.0f}" for n in (50, 200, 1000)) + " |")
    lines += ["", "![Error vs. training data](results/error_vs_data.png)", ""]
    open("RESULTS.md", "w", encoding="utf-8").write("\n".join(lines))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
