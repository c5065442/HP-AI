"""Run the full experiment pipeline end-to-end from the command line.

    python run_experiments.py            # full run (~10 min on 8 cores)
    python run_experiments.py --quick    # smoke test (~1 min)

Steps
 1. Load and split California Housing (train / validation / test).
 2. Baselines: Linear Regression and an untuned MLP.
 3. Hyperparameter search with the same fitness function and budget:
      grid search, random search (3 seeds), genetic algorithm (3 seeds).
 4. Retrain each method's winner on the full training set, score on the test set.
 5. Advanced: NSGA-II multi-objective search (accuracy vs model size).
 6. Explain the deployed GA model with SHAP.
 7. Save results.json, figures and the deployable model (model.joblib).
"""
import os
# One BLAS thread per process: we already parallelise across worker processes,
# and letting every worker also spawn 12 maths threads oversubscribes the CPU
# (measured: quick test >10 min unfinished before, ~5 min after). Set before numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
import warnings
from multiprocessing import Pool

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning

import config
from baseline_search import grid_search, random_search
from baselines import metrics, run_baselines
from data import load_splits
from explain import explain
from ga_tuner import run_ga
from multi_objective import n_weights, run_nsga2
from search_space import build_model, init_worker

# Reference categorical palette (validated for colour-blind separation)
COL = {"Genetic algorithm": "#257de0", "Grid search": "#f47230",
       "Random search": "#00b894", "Linear Regression": "#8c8c8c",
       "Default MLP": "#b5b5b5"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 150})


def fit_final(params, s):
    """Retrain chosen settings on the full training set with more epochs."""
    mask = np.array(params["feature_mask"])
    model = build_model(params, max_iter=config.FINAL_MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(s.X_train[:, mask], s.y_train)
    return model, mask


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if k != "model"}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def describe(params, names):
    feats = [n for n, m in zip(names, params["feature_mask"]) if m]
    return (f"layers={params['hidden_layer_sizes']}, lr={params['learning_rate_init']:.4g}, "
            f"alpha={params['alpha']:.2g}, {params['activation']}, batch={params['batch_size']}, "
            f"features={len(feats)}/{len(names)}")


# ---------------------------------------------------------------------------
def main(quick=False):
    if quick:
        config.GA_POP_SIZE, config.GA_GENERATIONS = 8, 2
        config.RANDOM_SEARCH_BUDGET, config.SEEDS = 24, [0]
        config.GA_EVAL_BUDGET = 24
        config.SHAP_EXPLAIN, config.SEARCH_MAX_ITER = 50, 40
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("1. Loading data")
    s = load_splits()
    names = s.feature_names
    print(f"   train {len(s.X_train)}  val {len(s.X_val)}  test {len(s.X_test)}  "
          f"tuning subset {len(s.X_tune)}")

    print("2. Baselines")
    base = run_baselines(s)

    print("3. Hyperparameter search")
    runs = []
    with Pool(config.N_JOBS, initializer=init_worker) as pool:
        runs.append(grid_search(pool))
        for seed in config.SEEDS:
            runs.append(random_search(config.RANDOM_SEARCH_BUDGET, seed, pool))
        for seed in config.SEEDS:
            runs.append(run_ga(seed, pool))
        print("5. NSGA-II multi-objective search (advanced element)")
        mo = run_nsga2(seed=0, pool=pool, pop_size=12 if quick else 24,
                       generations=2 if quick else 8)

    print("4. Retraining winners on full training set, scoring on test set")
    for r in runs:
        model, mask = fit_final(r["best_params"], s)
        r["val"] = metrics(s.y_val, model.predict(s.X_val[:, mask]))
        r["test"] = metrics(s.y_test, model.predict(s.X_test[:, mask]))
        r["weights"] = n_weights(r["best_params"])
        r["model"], r["mask"] = model, mask
        print(f"   {r['method']:17s} seed {r['seed']}  test RMSE {r['test']['rmse']:.4f}  "
              f"R2 {r['test']['r2']:.3f}  | {describe(r['best_params'], names)}")

    # Pareto models: retrain the front so test scores are reported too
    for p in mo["front"]:
        m, mk = fit_final(p["params"], s)
        p["test"] = metrics(s.y_test, m.predict(s.X_test[:, mk]))

    # Summary per method (mean +/- std over seeds)
    summary = {}
    for method in ["Grid search", "Random search", "Genetic algorithm"]:
        rs = [r for r in runs if r["method"] == method]
        summary[method] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in {"val_rmse_search": [r["best_val_rmse"] for r in rs],
                         "test_rmse": [r["test"]["rmse"] for r in rs],
                         "test_mae": [r["test"]["mae"] for r in rs],
                         "test_r2": [r["test"]["r2"] for r in rs],
                         "time_s": [r["time"] for r in rs],
                         "n_evals": [r["n_evals"] for r in rs]}.items()}
    for name, b in base.items():
        summary[name] = {"test_rmse": {"mean": b["test"]["rmse"], "std": 0.0},
                         "test_mae": {"mean": b["test"]["mae"], "std": 0.0},
                         "test_r2": {"mean": b["test"]["r2"], "std": 0.0},
                         "time_s": {"mean": b["fit_time"], "std": 0.0}}

    # Deploy the GA run with the best *validation* score (test set untouched)
    ga_runs = [r for r in runs if r["method"] == "Genetic algorithm"]
    best = min(ga_runs, key=lambda r: r["val"]["rmse"])
    predict_fn = lambda X: best["model"].predict(X[:, best["mask"]])

    print("6. SHAP explanations for the deployed GA model")
    rng = np.random.default_rng(0)
    bg = s.X_train[rng.choice(len(s.X_train), config.SHAP_BACKGROUND, replace=False)]
    ex_idx = rng.choice(len(s.X_test), config.SHAP_EXPLAIN, replace=False)
    sv, importance = explain(predict_fn, bg, s.X_test[ex_idx], names)
    # show original (unscaled) feature values on SHAP plots for readability
    sv.data = s.scaler.inverse_transform(s.X_test[ex_idx])
    print("   mean |SHAP|:", importance)

    joblib.dump({"model": best["model"], "mask": best["mask"], "scaler": s.scaler,
                 "feature_names": names, "params": best["best_params"],
                 "test": best["test"], "shap_background": bg},
                config.OUTPUT_DIR / "model.joblib")

    make_figures(runs, base, mo, best, s, sv, names)

    results = {"summary": summary, "runs": runs, "nsga2": mo,
               "baselines": base, "shap_importance": importance,
               "deployed": {"seed": best["seed"], "params": best["best_params"],
                            "test": best["test"], "weights": best["weights"],
                            "description": describe(best["best_params"], names)},
               "data": {"train": len(s.X_train), "val": len(s.X_val),
                        "test": len(s.X_test), "tune": len(s.X_tune)},
               "total_time_s": time.perf_counter() - t_start, "quick": quick}
    with open(config.OUTPUT_DIR / "results.json", "w") as f:
        json.dump(jsonable(results), f, indent=2, default=str)
    print(f"Done in {results['total_time_s']:.0f}s -> {config.OUTPUT_DIR}")


# ---------------------------------------------------------------------------
def make_figures(runs, base, mo, best, s, sv, names):
    import shap
    F = config.FIG_DIR

    # 1. Convergence: best-so-far validation RMSE vs number of models trained
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in ["Grid search", "Random search", "Genetic algorithm"]:
        rs = [r for r in runs if r["method"] == method]
        max_n = max(h[-1][0] for h in (r["history"] for r in rs))
        xs = np.arange(1, max_n + 1)
        curves = []
        for r in rs:
            ev = np.array([h[0] for h in r["history"]])
            bs = np.array([h[1] for h in r["history"]])
            curves.append([bs[ev <= x][-1] if np.any(ev <= x) else np.nan for x in xs])
        with warnings.catch_warnings():      # first few x values may be all-NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(curves, axis=0)
        ax.plot(xs, mean, color=COL[method], lw=2, label=method)
        if len(rs) > 1:
            ax.fill_between(xs, np.nanmin(curves, 0), np.nanmax(curves, 0),
                            color=COL[method], alpha=0.15, lw=0)
    ax.set_xlabel("Models trained (fitness evaluations)")
    ax.set_ylabel("Best validation RMSE so far ($100k)")
    ax.set_title("Search convergence (line = mean of seeds, band = range)",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(F / "convergence.png"); plt.close(fig)

    # 2. Test RMSE and search time per method - two separate panels, one axis each
    order = ["Linear Regression", "Default MLP", "Grid search", "Random search",
             "Genetic algorithm"]
    rmse, err, tm = [], [], []
    for m in order:
        if m in base:
            rmse.append(base[m]["test"]["rmse"]); err.append(0); tm.append(base[m]["fit_time"])
        else:
            v = [r["test"]["rmse"] for r in runs if r["method"] == m]
            rmse.append(np.mean(v)); err.append(np.std(v))
            tm.append(np.mean([r["time"] for r in runs if r["method"] == m]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = [m.replace(" ", "\n", 1) for m in order]
    for ax, vals, title, fmt in [(axes[0], rmse, "Test RMSE ($100k, lower is better)", "{:.3f}"),
                                 (axes[1], tm, "Search / fit time (seconds)", "{:.0f}")]:
        bars = ax.bar(labels, vals, color=[COL[m] for m in order], width=0.62,
                      edgecolor="white", linewidth=2,
                      yerr=err if ax is axes[0] else None, ecolor=INK2, capsize=3)
        for b, v in zip(bars, vals):
            ax.annotate("<1" if fmt == "{:.0f}" and v < 1 else fmt.format(v),(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout(); fig.savefig(F / "method_comparison.png"); plt.close(fig)

    # 3. Predicted vs actual for the deployed model
    pred = best["model"].predict(s.X_test[:, best["mask"]])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(s.y_test, pred, s=8, alpha=0.25, color=COL["Genetic algorithm"], lw=0)
    ax.plot([0, 5.2], [0, 5.2], color=INK2, lw=1.2, ls="--", label="Perfect prediction")
    ax.set_xlabel("Actual median value ($100k)"); ax.set_ylabel("Predicted ($100k)")
    ax.set_title(f"GA-tuned MLP on test set (R² = {best['test']['r2']:.3f})",
                 loc="left", color=INK, fontsize=11)
    ax.set_xlim(0, 5.3); ax.set_ylim(0, 5.3); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(F / "pred_vs_actual.png"); plt.close(fig)

    # 4. Pareto front (NSGA-II)
    fig, ax = plt.subplots(figsize=(7, 4))
    a = mo["all"]
    ax.scatter([p["weights"] for p in a], [p["rmse"] for p in a], s=14,
               color="#b5b5b5", lw=0, label="All models evaluated")
    fr = mo["front"]
    ax.plot([p["weights"] for p in fr], [p["rmse"] for p in fr], "-o",
            color=COL["Genetic algorithm"], lw=2, ms=6, mec="white", mew=1.5,
            label="Pareto front")
    ax.set_xscale("log")
    ax.set_ylim(top=min(1.0, max(p["rmse"] for p in a) + 0.02))
    ax.set_xlabel("Trainable weights (log scale) - proxy for compute / energy")
    ax.set_ylabel("Validation RMSE ($100k)")
    ax.set_title("NSGA-II: accuracy vs model size trade-off", loc="left",
                 color=INK, fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(F / "pareto_front.png"); plt.close(fig)

    # 5-7. SHAP plots
    plt.figure()
    shap.plots.bar(sv, show=False)
    plt.title("Global feature importance (mean |SHAP|)", loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(F / "shap_bar.png"); plt.close("all")
    plt.figure()
    shap.plots.beeswarm(sv, show=False)
    plt.title("SHAP value per house and feature", loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(F / "shap_beeswarm.png"); plt.close("all")
    plt.figure()
    shap.plots.waterfall(sv[0], show=False)
    plt.title("Why this house got its price (one prediction)", loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(F / "shap_waterfall.png"); plt.close("all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny budget smoke test")
    main(ap.parse_args().quick)
