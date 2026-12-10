"""Explainable AI with SHAP.

SHAP (Lundberg & Lee, 2017) splits one prediction into additive contributions
from each feature, using Shapley values from cooperative game theory. The
model predicts log(price), so contributions add in log space; each is shown as
a percentage effect on price ("EPC rating: +4%").

One-hot columns are summed back to their original feature, so explanations
say "area" rather than "area_Hillcrest".

Local view    ``explain``     why this home got this value
Global view   ``importance``  which features matter most across many homes
"""

import numpy as np
import pandas as pd
import shap

from .ml import group_feature


class Explainer:
    def __init__(self, pipeline, background: pd.DataFrame):
        self.prep = pipeline.named_steps["prep"]
        self.names = list(self.prep.get_feature_names_out())
        bg = self.prep.transform(background.sample(min(len(background), 100), random_state=0))
        self.tree = shap.TreeExplainer(pipeline.named_steps["model"], data=bg,
                                       feature_perturbation="interventional")
        self.base = float(np.ravel(self.tree.expected_value)[0])

    def values(self, X: pd.DataFrame) -> pd.DataFrame:
        sv = self.tree.shap_values(self.prep.transform(X), check_additivity=False)
        return pd.DataFrame(sv, columns=self.names, index=X.index).T.groupby(group_feature).sum().T

    def explain(self, home: pd.DataFrame) -> pd.DataFrame:
        c = self.values(home).iloc[0]
        row = home.iloc[0]
        t = pd.DataFrame({"feature": c.index, "value": [str(row[f])[:50] for f in c.index], "log_effect": c.values})
        t["effect_pct"] = (np.exp(t["log_effect"]) - 1) * 100
        return t.reindex(t["log_effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def importance(self, X: pd.DataFrame) -> pd.Series:
        return self.values(X).abs().mean().sort_values(ascending=False)
