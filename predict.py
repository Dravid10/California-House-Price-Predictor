"""Predict the median house value for one district.

    python predict.py --lat 37.88 --lon -122.23 --income 8.3 --age 41 \
        --rooms 880 --bedrooms 129 --population 322 --households 126 --ocean "NEAR BAY"

median_income is in units of $10,000 (so 8.3 = $83k), like in the dataset.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "house_price_model.joblib"
OCEAN_OPTIONS = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]


def predict_price(model, **district):
    row = pd.DataFrame([{
        "longitude": district["lon"],
        "latitude": district["lat"],
        "housing_median_age": district["age"],
        "total_rooms": district["rooms"],
        "total_bedrooms": district["bedrooms"],
        "population": district["population"],
        "households": district["households"],
        "median_income": district["income"],
        "ocean_proximity": district["ocean"],
    }])
    return float(model.predict(row)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--income", type=float, required=True, help="median income in $10k units")
    p.add_argument("--age", type=float, default=29, help="median house age in years")
    p.add_argument("--rooms", type=float, default=2100)
    p.add_argument("--bedrooms", type=float, default=430)
    p.add_argument("--population", type=float, default=1160)
    p.add_argument("--households", type=float, default=410)
    p.add_argument("--ocean", choices=OCEAN_OPTIONS, default="<1H OCEAN")
    args = p.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("model not found - run `python train.py` first")
    model = joblib.load(MODEL_PATH)
    price = predict_price(model, **vars(args))
    print(f"Estimated median house value: ${price:,.0f}")


if __name__ == "__main__":
    main()
