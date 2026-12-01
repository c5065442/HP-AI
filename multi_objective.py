"""ADVANCED ELEMENT - multi-objective evolution with NSGA-II.

The single-objective GA only cares about accuracy, so it happily picks a
large network. In practice a business also cares about cost: bigger models
take more energy to train and run, and are slower to serve.

NSGA-II (Deb et al., 2002) evolves a population against TWO objectives at
once and returns a *Pareto front*: the set of models where you cannot make
one objective better without making the other worse.

    objective 1: validation RMSE            (accuracy, minimise)
    objective 2: number of trainable weights (size / compute proxy, minimise)

Weight count is used rather than wall-clock time because it is
deterministic - timings measured on busy parallel workers are noisy.
The decision maker (e.g. IntelliGen's client) then picks the trade-off.
"""
import random
import time

import numpy as np
from deap import base, creator, tools

import config
from search_space import N_GENES, decode, evaluate, params_key

if not hasattr(creator, "FitnessMulti"):
    creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0))
if not hasattr(creator, "IndividualMO"):
    creator.create("IndividualMO", list, fitness=creator.FitnessMulti)


def n_weights(params: dict) -> int:
    """Trainable parameters (weights + biases) of the MLP these settings build."""
    sizes = [sum(params["feature_mask"]), *params["hidden_layer_sizes"], 1]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def run_nsga2(seed: int, pool=None, pop_size: int = 24, generations: int = 8) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    tb = base.Toolbox()
    tb.register("individual", tools.initRepeat, creator.IndividualMO, random.random, N_GENES)
    tb.register("population", tools.initRepeat, list, tb.individual)
    # Simulated binary crossover + polynomial mutation: the standard NSGA-II
    # operators for real-valued genes bounded in [0, 1].
    tb.register("mate", tools.cxSimulatedBinaryBounded, low=0.0, up=1.0, eta=15.0)
    tb.register("mutate", tools.mutPolynomialBounded, low=0.0, up=1.0, eta=20.0,
                indpb=1.0 / N_GENES)
    tb.register("select", tools.selNSGA2)
    mapper = pool.map if pool else map
    cache, n_evals, t0 = {}, 0, time.perf_counter()

    def evaluate_all(inds):
        nonlocal n_evals
        decoded = [decode(i) for i in inds]
        todo = {params_key(p): p for p in decoded if params_key(p) not in cache}
        for k, f in zip(todo, mapper(evaluate, list(todo.values()))):
            cache[k] = f
        n_evals += len(todo)
        for ind, p in zip(inds, decoded):
            ind.fitness.values = (cache[params_key(p)], n_weights(p))

    pop = tb.population(n=pop_size)
    evaluate_all(pop)
    pop = tb.select(pop, pop_size)          # assigns crowding distance
    for gen in range(1, generations + 1):
        offspring = [tb.clone(i) for i in tools.selTournamentDCD(pop, pop_size)]
        for a, b in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.9:
                tb.mate(a, b)
            tb.mutate(a)
            tb.mutate(b)
            del a.fitness.values, b.fitness.values
        evaluate_all(offspring)
        pop = tb.select(pop + offspring, pop_size)   # elitist (mu + lambda)
        front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
        print(f"  [NSGA-II] gen {gen}  Pareto front size {len(front)}  evals {n_evals}")

    # Pareto front over EVERY model evaluated, not just the final population
    all_points = {}
    for k, rmse in cache.items():
        p = dict(k)
        all_points[k] = (rmse, n_weights(p), p)
    pts = sorted(v for v in all_points.values() if v[0] < 99)
    front, best_rmse = [], np.inf
    for rmse, w, p in sorted(pts, key=lambda t: (t[1], t[0])):
        if rmse < best_rmse:
            front.append({"rmse": rmse, "weights": w, "params": p})
            best_rmse = rmse
    return {"front": front,
            "all": [{"rmse": r, "weights": w} for r, w, _ in pts],
            "n_evals": n_evals, "time": time.perf_counter() - t0}
