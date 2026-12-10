"""Shared constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "properties.csv"
MODEL_PATH = ROOT / "artifacts" / "models.joblib"

SEED = 42
TARGET = "price"

# Fictional neighbourhoods: base price per m² (GBP), map position, and a
# deprivation flag. The flag is never a model input; the fairness audit uses it
# to check whether errors differ between richer and poorer areas.
AREAS = {
    "Hillcrest":       {"ppsqm": 4100, "lat": 53.360, "lon": -1.520, "deprived": 0},
    "Parkview":        {"ppsqm": 3600, "lat": 53.368, "lon": -1.495, "deprived": 0},
    "Riverside":       {"ppsqm": 3200, "lat": 53.385, "lon": -1.470, "deprived": 0},
    "Canal Wharf":     {"ppsqm": 3000, "lat": 53.392, "lon": -1.455, "deprived": 0},
    "Old Town":        {"ppsqm": 2900, "lat": 53.378, "lon": -1.468, "deprived": 0},
    "Station Quarter": {"ppsqm": 2700, "lat": 53.380, "lon": -1.462, "deprived": 1},
    "Meadowbank":      {"ppsqm": 2300, "lat": 53.405, "lon": -1.430, "deprived": 1},
    "Northfield":      {"ppsqm": 1900, "lat": 53.420, "lon": -1.475, "deprived": 1},
}
CITY_CENTRE = (53.381, -1.466)

PROPERTY_TYPES = ["Detached", "Semi-detached", "Terraced", "Flat"]
EPC_RATINGS = ["A", "B", "C", "D", "E", "F", "G"]
PRICE_BANDS = ["Budget", "Mid-market", "Premium"]

NUMERIC = ["bedrooms", "bathrooms", "floor_area_sqm", "age_years", "distance_to_centre_km",
           "distance_to_station_km", "school_rating", "crime_index", "has_garden", "has_parking"]
CATEGORICAL = ["area", "property_type"]
ORDINAL = "epc_rating"
FEATURES = NUMERIC + CATEGORICAL + [ORDINAL]
