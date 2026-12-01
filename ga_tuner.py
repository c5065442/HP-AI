"""Genetic algorithm hyperparameter + feature tuner built with DEAP.

Evolutionary loop
-----------------
1. Create a random population of chromosomes (see search_space.py).
2. Evaluate fitness = validation RMSE of an MLP trained with those settings.
3. Repeat until the evaluation budget is spent:
     a. Tournament selection - pick parents, favouring low RMSE.
     b. Two-point crossover   - swap blocks of genes between two parents.
     c. Gaussian mutation     - nudge random genes, clipped back into [0, 1].
     d. Random immigrants     - a few brand-new individuals keep diversity.
     e. Elitism               - the best individual so far always survives.
4. Return the best individual found (the "hall of fame").
"""
import random
import time

import numpy as np
from deap import base, creator, tools

import config
from search_space import N_GENES, decode, evaluate, params_key

# DEAP creates classes dynamically; guard so re-importing does not warn.
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # minimise RMSE
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMin)


def _clip(ind):
    for i, v in enumerate(ind):
        ind[i] = min(1.0, max(0.0, v))
    return ind


def build_toolbox(pool=None):
    tb = base.Toolbox()
    tb.register("attr", random.random)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.attr, N_GENES)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("mate", tools.cxTwoPoint)
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=config.GA_MUT_SIGMA,
                indpb=config.GA_MUT_INDPB)
    tb.register("select", tools.selTournament, tournsize=config.GA_TOURNAMENT)
    tb.register("map", pool.map if pool else map)
    return tb


def run_ga(seed: int, pool=None, verbose: bool = True) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    tb = build_toolbox(pool)
    cache = {}                   # decoded params -> RMSE
    history = []                 # best-so-far after every evaluation batch
    n_evals = 0
    t0 = time.perf_counter()

    def evaluate_population(individuals):
        nonlocal n_evals
        decoded = [decode(ind) for ind in individuals]
        todo = {}
        for p in decoded:
            k = params_key(p)
            if k not in cache and k not in todo:
                todo[k] = p
        if todo:
            for k, f in zip(todo.keys(), tb.map(evaluate, list(todo.values()))):
                cache[k] = f
            n_evals += len(todo)
        for ind, p in zip(individuals, decoded):
            ind.fitness.values = (cache[params_key(p)],)

    pop = tb.population(n=config.GA_POP_SIZE)
    hof = tools.HallOfFame(1)
    evaluate_population(pop)
    hof.update(pop)
    stats = []

    def log(gen):
        fits = [ind.fitness.values[0] for ind in pop if ind.fitness.values[0] < 99]
        rec = {"gen": gen, "best": hof[0].fitness.values[0],
               "mean": float(np.mean(fits)), "n_evals": n_evals,
               "time": time.perf_counter() - t0}
        stats.append(rec)
        history.append((n_evals, rec["best"], rec["time"]))
        if verbose:
            print(f"  [GA seed {seed}] gen {gen:2d}  best RMSE {rec['best']:.4f}  "
                  f"mean {rec['mean']:.4f}  evals {n_evals:3d}  {rec['time']:.0f}s")

    log(0)
    gen = 0
    # v2: run until the evaluation budget is spent (fair vs random search),
    # rather than for a fixed number of generations.
    while n_evals < config.GA_EVAL_BUDGET and gen < config.GA_MAX_GENERATIONS:
        gen += 1
        offspring = [tb.clone(i) for i in tb.select(pop, len(pop))]
        for a, b in zip(offspring[::2], offspring[1::2]):
            if random.random() < config.GA_CX_PROB:
                tb.mate(a, b)
                del a.fitness.values, b.fitness.values
        for ind in offspring:
            if random.random() < config.GA_MUT_PROB:
                tb.mutate(ind)
                del ind.fitness.values
            _clip(ind)
        # v2: random immigrants replace a few offspring so the population
        # cannot collapse onto one solution (premature convergence).
        for k in range(config.GA_IMMIGRANTS):
            offspring[-(k + 1)] = tb.individual()
        invalid = [i for i in offspring if not i.fitness.valid]
        evaluate_population(invalid)
        # elitism: replace the worst offspring with the best-ever individual
        offspring.sort(key=lambda i: i.fitness.values[0])
        offspring[-1] = tb.clone(hof[0])
        pop[:] = offspring
        hof.update(pop)
        log(gen)

    best = hof[0]
    return {"method": "Genetic algorithm", "seed": seed,
            "best_params": decode(best), "best_val_rmse": best.fitness.values[0],
            "n_evals": n_evals, "time": time.perf_counter() - t0,
            "history": history, "generations": stats}
