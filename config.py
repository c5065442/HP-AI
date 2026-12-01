"""Central configuration for the Property Price Predictor experiments.

Change values here rather than editing the individual modules, so every
experiment (GA, grid search, random search) uses exactly the same settings.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# ---- Data -------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20        # held-out test set, never seen during tuning
VAL_SIZE = 0.20         # validation set used as the fitness signal
TUNING_SUBSET = 4000    # rows of the training set used while searching
                        # (keeps each fitness evaluation to a few seconds)

# ---- Neural network training -----------------------------------------------
SEARCH_MAX_ITER = 120   # epochs allowed during the search
FINAL_MAX_ITER = 400    # epochs allowed when retraining the winner on all data

# ---- Search budgets (kept roughly equal for a fair comparison) --------------
GA_POP_SIZE = 16
GA_GENERATIONS = 8
GA_CX_PROB = 0.7        # crossover probability
GA_MUT_PROB = 0.3       # probability an individual is mutated
GA_MUT_SIGMA = 0.15     # std-dev of Gaussian mutation (genes live in [0, 1])
GA_MUT_INDPB = 0.2      # per-gene mutation probability
GA_TOURNAMENT = 3
RANDOM_SEARCH_BUDGET = 112   # unique models trained by random search
# v2 GA fixes (v1 converged prematurely on seed 2 and used only ~69 evals):
GA_EVAL_BUDGET = RANDOM_SEARCH_BUDGET  # evolve until the SAME number of models is trained
GA_MAX_GENERATIONS = 40      # safety cap on the budget-driven loop
GA_IMMIGRANTS = 2            # fresh random individuals per generation (keeps diversity)

SEEDS = [0, 1, 2]       # repeated runs so results are not down to luck
N_JOBS = 8              # parallel worker processes

# ---- Explainability ----------------------------------------------------------
SHAP_BACKGROUND = 200
SHAP_EXPLAIN = 500
