# Property Price Predictor

An AI/ML tool that values residential property, gives a price range with a statistical guarantee, places each home in
a price band, segments the market and explains every valuation.

## The four techniques

| # | Technique | What it does | Code |
|---|---|---|---|
| 1 | **Regression** | Predicts sale price; ridge, random forest and gradient boosting compared on the same test set | `core/ml.py` |
| 2 | **Classification** | Predicts the price band (Budget / Mid-market / Premium); logistic regression vs random forest | `core/ml.py` |
| 3 | **Clustering** | K-means market segments, with silhouette analysis and a PCA plot | `core/ml.py` |
| 4 | **Explainable AI** | SHAP explanations: why one home got its value, and which features matter overall | `core/explain.py` |

**Advanced element:** *conformal prediction*, part of the regression model. It turns the single price into a range
that contains the true price at least 90% of the time (or 80% / 95%).

**Responsible AI:** a fairness audit (`core/fairness.py`), a model card and an energy estimate on the *Responsible AI*
page.

## Quick start

```bash
pip install -r requirements.txt
python cli.py train        # generates data/properties.csv, trains, saves artifacts/models.joblib (~7 s)
streamlit run app.py       # opens the web app at http://localhost:8501
```

The app also trains automatically on first launch if no saved model exists.

## Using it without an IDE or browser

```bash
python cli.py value --area Hillcrest --type Detached --beds 4 --sqm 160 --epc C
python cli.py segments --k 4
python -m unittest discover tests -v
```

Example output from `value`:

```text
Estimated value  £727,562
90% range        £587,276 - £901,358
Price band       Premium
Main reasons (SHAP):
  floor_area_sqm           160.0           +41.0%
  area                     Hillcrest       +29.7%
  property_type            Detached        +21.4%
  distance_to_centre_km    3.0              +4.5%
```

## Project layout

```text
app.py               Streamlit entry point
app_pages/           overview, valuation, model_lab, segments, responsible
ui.py                cached loaders and the shared property form
cli.py               command-line interface
core/
  config.py          constants, fictional neighbourhoods
  data.py            synthetic data generator
  ml.py              preprocessing, regression, classification, clustering, conformal prediction, training
  explain.py         SHAP explanations
  fairness.py        bias audit
tests/test_core.py   unit tests + headless test of every app page
REPORT.md            write-up: results, business case, ethics, legal, environment, tooling
```

## Data

`core/data.py` generates 3,000 sales across eight **fictional** neighbourhoods with a known pricing process. No
personal data is used. See `REPORT.md` for why synthetic data was chosen.
