"""Grid search and random search, used as benchmarks for the GA.

Both use exactly the same fitness function (search_space.evaluate), data
and parallel workers as the GA, so differences are due to the search
strategy alone.
"""
import itertools
import random
import time

import numpy as np

from search_space import N_FEATURES, N_GENES, decode, evaluate


def _best_so_far(results, t0_times):
    hist, best = [], np.inf
    for i, (f, t) in enumerate(zip(results, t0_times), start=1):
        best = min(best, f)
        hist.append((i, best, t))
    return hist


def grid_search(pool=None) -> dict:
    """Classic grid over the most common settings, all features included.

    2 depths x 4 widths x 3 learning rates x 2 alphas x 2 activations = 96.
    Feature selection is impractical in a grid (2^8 = 256 masks would multiply
    the grid 256-fold), which is one of the GA's advantages.
    """
    grid = []
    for depth, width, lr, alpha, act in itertools.product(
            [1, 2], [32, 64, 128, 256], [1e-3, 3e-3, 1e-2], [1e-4, 1e-2], ["relu", "tanh"]):
        grid.append({"hidden_layer_sizes": (width,) * depth, "learning_rate_init": lr,
                     "alpha": alpha, "activation": act, "batch_size": 64,
                     "feature_mask": (True,) * N_FEATURES})
    return _run("Grid search", grid, pool, seed=None)


def random_search(budget: int, seed: int, pool=None) -> dict:
    """Sample chromosomes uniformly from the SAME space the GA searches."""
    rng = random.Random(seed)
    cands = [decode([rng.random() for _ in range(N_GENES)]) for _ in range(budget)]
    return _run("Random search", cands, pool, seed)


def _run(name, candidates, pool, seed):
    t0 = time.perf_counter()
    mapper = pool.imap if pool else map     # imap keeps order, lets us time progress
    fits, times = [], []
    for f in mapper(evaluate, candidates):
        fits.append(f)
        times.append(time.perf_counter() - t0)
    best_i = int(np.argmin(fits))
    print(f"  [{name}{'' if seed is None else f' seed {seed}'}] best RMSE "
          f"{fits[best_i]:.4f}  evals {len(fits)}  {times[-1]:.0f}s")
    return {"method": name, "seed": seed, "best_params": candidates[best_i],
            "best_val_rmse": fits[best_i], "n_evals": len(fits), "time": times[-1],
            "history": _best_so_far(fits, times)}
