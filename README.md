# Property Price Predictor with Evolutionary Hyperparameter Tuning

Predicts California house values with a neural network whose settings
(layers, neurons, learning rate, regularisation, activation, batch size **and
which input features to use**) are chosen by a genetic algorithm (DEAP)
instead of grid search. Predictions are explained with SHAP.

| Module element | Where |
|---|---|
| Regression (3) | `baselines.py` - Linear Regression; MLP regressor throughout |
| Neural networks (6) | `search_space.py` - scikit-learn `MLPRegressor` |
| Evolutionary algorithms (9) | `ga_tuner.py` - DEAP genetic algorithm |
| Explainable AI (10) | `explain.py`, `predict.py`, `app.py` - SHAP |
| **Advanced element** | `multi_objective.py` - NSGA-II multi-objective search (accuracy vs model size) |

## Run it (no IDE needed)

```bash
pip install -r requirements.txt
python run_experiments.py --quick   # ~5 min smoke test
python run_experiments.py           # full experiment (~30 min on 8 workers); writes outputs/
python figures_from_results.py      # re-draw report figures from saved results
python report/build_report.py       # rebuild the Word report from results.json
python predict.py --MedInc 8.3 --Latitude 37.88 --Longitude -122.23
streamlit run app.py                # interactive web demo
```

All settings (budgets, seeds, worker count) live in `config.py`.

## File map

| File | Purpose |
|---|---|
| `config.py` | every tunable setting in one place |
| `data.py` | load, split (60/20/20) and scale data without leakage |
| `search_space.py` | chromosome definition, decoding, fitness = validation RMSE |
| `ga_tuner.py` | genetic algorithm: tournament selection, two-point crossover, Gaussian mutation, elitism, fitness cache |
| `baseline_search.py` | grid search and random search with the same fitness function |
| `baselines.py` | Linear Regression and untuned MLP |
| `multi_objective.py` | NSGA-II Pareto search (advanced element) |
| `explain.py` | SHAP permutation explainer |
| `run_experiments.py` | runs everything, saves `outputs/results.json`, figures and `model.joblib` |
| `predict.py` | command-line predictor with per-prediction explanation |
| `app.py` | Streamlit web app |

## Fair comparison

GA, grid and random search share one fitness function, the same data, the
same worker pool and a similar budget (~100 models each); GA and random
search are repeated over 3 seeds. The test set is used only once, after the
search, to score each method's winner.
