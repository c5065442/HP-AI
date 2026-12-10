"""Command-line interface: the whole tool works without an IDE or browser.

    python cli.py train
    python cli.py value --area Hillcrest --type Detached --beds 4 --sqm 160 --epc C
    python cli.py segments --k 4
"""

import argparse
import sys

from core import config, data, ml


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Property Price Predictor")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="generate data (if needed), train, evaluate and save")
    s = sub.add_parser("segments", help="K-means market segments")
    s.add_argument("--k", type=int, default=4)
    v = sub.add_parser("value", help="value one property and explain it")
    v.add_argument("--area", default="Riverside", choices=list(config.AREAS))
    v.add_argument("--type", default="Semi-detached", choices=config.PROPERTY_TYPES)
    v.add_argument("--beds", type=int, default=3)
    v.add_argument("--baths", type=int, default=1)
    v.add_argument("--sqm", type=float, default=95)
    v.add_argument("--age", type=int, default=40)
    v.add_argument("--epc", default="D", choices=config.EPC_RATINGS)
    v.add_argument("--centre-km", type=float, default=3.0)
    v.add_argument("--schools", type=int, default=3)
    v.add_argument("--no-garden", action="store_true")
    v.add_argument("--no-parking", action="store_true")
    a = p.parse_args()

    if a.cmd == "train":
        t = ml.train()
        ml.save(t)
        print(f"Saved {config.MODEL_PATH} ({t.seconds:.1f}s)")

    elif a.cmd == "segments":
        seg = ml.segment(data.load(), a.k)
        print(f"Silhouette by k: " + ", ".join(f"{k}: {v:.3f}" for k, v in seg["silhouette"].items()))
        print(seg["profiles"][["homes", "avg_price", "floor_area", "km_to_centre", "flats"]].round(0).to_string())

    elif a.cmd == "value":
        from core.explain import Explainer
        if not config.MODEL_PATH.exists():
            sys.exit("No saved model. Run:  python cli.py train")
        t = ml.load_trained()
        home = data.one_home(area=a.area, property_type=a.type, bedrooms=a.beds, bathrooms=a.baths,
                             floor_area_sqm=a.sqm, age_years=a.age, epc_rating=a.epc,
                             distance_to_centre_km=a.centre_km, school_rating=a.schools,
                             has_garden=0 if a.no_garden else 1, has_parking=0 if a.no_parking else 1)
        lo, mid, hi = t.conformal.interval(t.model.predict(home), home["property_type"], alpha=0.1)
        print(f"Estimated value  £{mid[0]:,.0f}")
        print(f"90% range        £{lo[0]:,.0f} - £{hi[0]:,.0f}")
        print(f"Price band       {t.classifier.predict(home)[0]}")
        exp = Explainer(t.model, data.load()[config.FEATURES].iloc[t.split["train"]])
        print("Main reasons (SHAP):")
        for _, r in exp.explain(home).head(6).iterrows():
            print(f"  {r['feature']:<24} {r['value']:<14} {r['effect_pct']:+6.1f}%")


if __name__ == "__main__":
    main()
