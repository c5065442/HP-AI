"""Re-draw report figures from saved results (no retraining needed).

    python figures_from_results.py

Reads outputs/results.json (GA v2) and outputs_v1/results.json (GA v1,
before the premature-convergence fix) if present.
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from run_experiments import COL, INK, INK2  # also applies the shared plot style

METHODS = ["Grid search", "Random search", "Genetic algorithm"]


def load(path):
    with open(path) as f:
        return json.load(f)


def convergence(res, out):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m in METHODS:
        rs = [r for r in res["runs"] if r["method"] == m]
        xs = np.arange(1, max(r["history"][-1][0] for r in rs) + 1)
        curves = []
        for r in rs:
            ev = np.array([h[0] for h in r["history"]]); bs = np.array([h[1] for h in r["history"]])
            curves.append([bs[ev <= x][-1] if np.any(ev <= x) else np.nan for x in xs])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, lo, hi = (np.nanmean(curves, 0), np.nanmin(curves, 0), np.nanmax(curves, 0))
        ax.step(xs, mean, where="post", color=COL[m], lw=2, label=m)
        if len(rs) > 1:
            ax.fill_between(xs, lo, hi, step="post", color=COL[m], alpha=0.15, lw=0)
    ax.set_ylim(0.54, 0.66)
    ax.set_xlabel("Models trained (fitness evaluations)")
    ax.set_ylabel("Best validation RMSE so far ($100k)")
    ax.set_title("Search convergence (line = mean of 3 seeds, band = range)",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def comparison(res, out):
    order = ["Linear Regression", "Default MLP", *METHODS]
    s = res["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = [m.replace(" ", "\n", 1) for m in order]
    x = np.arange(len(order))
    # left: test RMSE, mean +/- std across seeds
    vals = [s[m]["test_rmse"]["mean"] for m in order]
    errs = [s[m]["test_rmse"]["std"] for m in order]
    ax = axes[0]
    bars = ax.bar(x, vals, color=[COL[m] for m in order], width=0.62,
                  edgecolor="white", linewidth=2, yerr=errs, ecolor=INK2, capsize=3)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_title("Test RMSE ($100k, lower is better)", loc="left", color=INK, fontsize=11)
    # right: time - bar = median, dots = individual seeds
    ax = axes[1]
    per_seed = {m: [r["time"] for r in res["runs"] if r["method"] == m] for m in METHODS}
    per_seed.update({m: [s[m]["time_s"]["mean"]] for m in order[:2]})
    med = [float(np.median(per_seed[m])) for m in order]
    bars = ax.bar(x, med, color=[COL[m] for m in order], width=0.62, edgecolor="white", linewidth=2)
    for i, m in enumerate(order):
        if len(per_seed[m]) > 1:
            ax.scatter([i] * len(per_seed[m]), per_seed[m], s=22, color=INK,
                       zorder=3, label="individual seed" if i == 3 else None)
    for b, v in zip(bars, med):
        ax.annotate("<1" if v < 1 else f"{v:.0f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(-12 if v > 30 else 0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_yticks([0, 10, 100, 1000]); ax.set_yticklabels(["0", "10", "100", "1000"])
    ax.set_title("Search / fit time, seconds (bar = median)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    for ax in axes:
        ax.set_xticks(x, labels); ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def ga_versions(v1, v2, out):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    width = 0.36
    for k, (res, name, colour) in enumerate([(v1, "GA v1 (fixed generations)", "#b5b5b5"),
                                            (v2, "GA v2 (budget + immigrants)", COL["Genetic algorithm"])]):
        rs = sorted((r for r in res["runs"] if r["method"] == "Genetic algorithm"),
                    key=lambda r: r["seed"])
        xs = np.arange(len(rs)) + (k - 0.5) * width
        bars = ax.bar(xs, [r["test"]["rmse"] for r in rs], width=width - 0.04,
                      color=colour, label=name)
        for b, r in zip(bars, rs):
            ax.annotate(f"{r['test']['rmse']:.3f}",
                        (b.get_x() + b.get_width() / 2, r["test"]["rmse"]), xytext=(0, -6),
                        textcoords="offset points", ha="center", va="top", fontsize=7.5,
                        color="white" if k else INK)
    rand = v2["summary"]["Random search"]["test_rmse"]["mean"]
    ax.axhline(rand, color=COL["Random search"], ls="--", lw=1.5, zorder=1, label=f"Random search mean ({rand:.3f})")
    ax.set_ylim(0.45, 0.69)
    n = {v: {r["seed"]: r["n_evals"] for r in res["runs"] if r["method"] == "Genetic algorithm"}
         for v, res in (("v1", v1), ("v2", v2))}
    ax.set_xticks(range(3), [f"Seed {i}\nmodels trained: {n['v1'][i]} / {n['v2'][i]}"
                             for i in range(3)], fontsize=8.5)
    ax.set_ylabel("Test RMSE ($100k)")
    ax.set_title("Fixing premature convergence", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    v2 = load(config.OUTPUT_DIR / "results.json")
    convergence(v2, config.FIG_DIR / "convergence.png")
    comparison(v2, config.FIG_DIR / "method_comparison.png")
    v1_path = config.ROOT / "outputs_v1" / "results.json"
    if v1_path.exists():
        ga_versions(load(v1_path), v2, config.FIG_DIR / "ga_v1_vs_v2.png")
    print("figures written to", config.FIG_DIR)
