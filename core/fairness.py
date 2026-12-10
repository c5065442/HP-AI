"""Bias audit for valuations.

If a model under-values homes in poorer areas, owners there get smaller
mortgages or sell for less, which deepens inequality. The model never sees
``deprived_area``, but area, crime and school ratings correlate with it (they
are proxies), so removing the column does not guarantee fairness. We measure
outcomes per group instead.

MAPE            average size of error (%)
bias            mean signed error (%); negative = under-valued
within 10%      share of valuations within 10% of the true price
disparity       worst-group MAPE / best-group MAPE; > 1.25 is flagged
"""

import pandas as pd

THRESHOLD = 1.25


def group_table(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    err = (df["predicted"] - df["price"]) / df["price"] * 100
    f = pd.DataFrame({"group": by.to_numpy(), "err": err.to_numpy()})
    return f.groupby("group").agg(
        homes=("err", "size"), MAPE=("err", lambda s: s.abs().mean()), bias=("err", "mean"),
        within_10=("err", lambda s: (s.abs() <= 10).mean() * 100)).sort_values("MAPE", ascending=False)


def audit(df: pd.DataFrame) -> dict:
    groupings = {
        "Deprivation": df["deprived_area"].map({1: "Higher deprivation", 0: "Lower deprivation"}),
        "Area": df["area"],
        "Property type": df["property_type"],
    }
    out = {}
    for name, by in groupings.items():
        t = group_table(df, by)
        ratio = float(t["MAPE"].max() / t["MAPE"].min())
        out[name] = {"table": t, "disparity": ratio, "flagged": ratio > THRESHOLD}
    return out
