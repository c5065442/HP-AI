"""Synthetic housing data.

Real UK price data (HM Land Registry) has prices and addresses but no floor
area or bedrooms, and linking it to other sources brings personal-data
obligations. A generator with a known pricing process avoids both problems and
lets us check that the models learn the right things.

The pricing process includes realistic interactions, so models that capture
non-linear effects have something to find:
  * families value good schools more than flat buyers do
  * flats close to the city centre carry a premium
  * crime has a threshold effect
  * gardens are worth more in the suburbs
  * older period houses carry a premium
Each home also has an unrecorded "condition" (±6% per level) and random noise,
as real sales do. No model can see these, so they set a floor on the error.
"""

import numpy as np
import pandas as pd

from . import config

TYPE_MULT = {"Detached": 1.15, "Semi-detached": 1.00, "Terraced": 0.90, "Flat": 0.85}
TYPE_P = [0.18, 0.32, 0.30, 0.20]
EPC_MULT = {"A": 1.06, "B": 1.04, "C": 1.02, "D": 1.00, "E": 0.97, "F": 0.94, "G": 0.90}


def generate(n: int = 3000, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        area = str(rng.choice(list(config.AREAS)))
        a = config.AREAS[area]
        ptype = str(rng.choice(config.PROPERTY_TYPES, p=TYPE_P))
        if ptype == "Flat":
            beds = int(rng.choice([1, 2, 3], p=[0.4, 0.5, 0.1]))
            sqm = 30 + 22 * beds + rng.normal(0, 8)
        else:
            beds = int(rng.choice([2, 3, 4, 5], p=[0.2, 0.45, 0.25, 0.1]))
            beds = max(beds, 3) if ptype == "Detached" else beds
            sqm = 45 + 26 * beds + rng.normal(0, 12)
        sqm = float(np.clip(sqm, 28, 400))
        baths = int(min(4, 1 + (beds >= 3) * rng.integers(0, 2) + (beds >= 4) * rng.integers(0, 2)))
        lat, lon = a["lat"] + rng.normal(0, 0.006), a["lon"] + rng.normal(0, 0.009)
        centre = float(np.hypot((lat - config.CITY_CENTRE[0]) * 111, (lon - config.CITY_CENTRE[1]) * 66))
        station = float(np.clip(rng.gamma(2, 0.7), 0.1, 8))
        age = float(np.clip(rng.gamma(2.2, 25), 0, 180))
        epc_p = [0.03, 0.15, 0.30, 0.30, 0.14, 0.06, 0.02] if age < 30 else [0, 0.03, 0.15, 0.37, 0.27, 0.12, 0.06]
        epc = str(rng.choice(config.EPC_RATINGS, p=epc_p))
        school = int(np.clip(round(rng.normal(2.6 if a["deprived"] else 3.2, 0.9)), 1, 5))
        crime = float(np.clip(rng.normal(55 if a["deprived"] else 32, 12), 0, 100))
        garden = int(rng.random() < (0.1 if ptype == "Flat" else 0.9))
        parking = int(rng.random() < (0.75 if ptype in ("Detached", "Semi-detached") else 0.35))
        condition = int(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.2, 0.4, 0.22, 0.1]))  # not recorded

        # Pricing process on the log scale.
        lp = np.log(a["ppsqm"] * sqm) + np.log(TYPE_MULT[ptype]) + np.log(EPC_MULT[epc])
        lp += -0.035 * centre - 0.02 * max(station - 1, 0)
        lp += -0.003 * (crime - 40) - 0.08 * (crime > 65)                     # threshold
        lp += (0.06 if ptype != "Flat" and beds >= 3 else 0.01) * (school - 3)  # families value schools
        lp += 0.12 * np.exp(-centre / 1.5) if ptype == "Flat" else 0.0        # city-centre flats
        lp += (0.02 + 0.015 * min(centre, 6)) * garden + 0.04 * parking + 0.03 * (baths - 1)
        lp += -0.0008 * age + (0.06 if age > 100 and ptype != "Flat" else 0)   # period premium
        lp += 0.06 * (condition - 3) + rng.normal(0, 0.07)                    # unobserved

        rows.append({"area": area, "property_type": ptype, "bedrooms": beds, "bathrooms": baths,
                     "floor_area_sqm": round(sqm, 1), "age_years": round(age), "epc_rating": epc,
                     "distance_to_centre_km": round(centre, 2), "distance_to_station_km": round(station, 2),
                     "school_rating": school, "crime_index": round(crime, 1), "has_garden": garden,
                     "has_parking": parking, "latitude": round(lat, 5), "longitude": round(lon, 5),
                     "deprived_area": a["deprived"], "price": float(round(np.exp(lp), -3))})
    return pd.DataFrame(rows)


def load(regenerate: bool = False) -> pd.DataFrame:
    if regenerate or not config.DATA_PATH.exists():
        config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(config.DATA_PATH, index=False)
    return pd.read_csv(config.DATA_PATH)


def one_home(**values) -> pd.DataFrame:
    """A one-row frame for a single property, with sensible defaults."""
    home = {"area": "Riverside", "property_type": "Semi-detached", "bedrooms": 3, "bathrooms": 1,
            "floor_area_sqm": 95.0, "age_years": 40, "epc_rating": "D", "distance_to_centre_km": 3.0,
            "distance_to_station_km": 1.0, "school_rating": 3, "crime_index": 40.0, "has_garden": 1,
            "has_parking": 1}
    home.update({k: v for k, v in values.items() if v is not None})
    return pd.DataFrame([home])[config.FEATURES]
