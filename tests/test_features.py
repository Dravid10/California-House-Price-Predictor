import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features import (NUM_COLS, HousingFeatures, build_preprocessor,  # noqa: E402
                      haversine_km, to_price)


def sample_df(n=5):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "longitude": rng.uniform(-124, -114, n),
        "latitude": rng.uniform(32, 42, n),
        "housing_median_age": rng.integers(1, 52, n),
        "total_rooms": rng.integers(500, 5000, n),
        "total_bedrooms": rng.integers(100, 1000, n),
        "population": rng.integers(300, 3000, n),
        "households": rng.integers(100, 1000, n),
        "median_income": rng.uniform(0.5, 15, n),
        "ocean_proximity": ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"][:n],
    })


def test_haversine_la_to_sf():
    # real distance is ~559 km
    d = haversine_km(34.05, -118.24, 37.77, -122.42)
    assert 550 < d < 570


def test_feature_transformer_adds_columns():
    out = HousingFeatures().transform(sample_df()[NUM_COLS].values)
    assert list(out.columns) == list(HousingFeatures().get_feature_names_out())
    assert not out.isna().any().any()


def test_preprocessor_handles_missing_bedrooms():
    df = sample_df()
    df.loc[0, "total_bedrooms"] = np.nan
    out = build_preprocessor().fit_transform(df)
    assert np.isfinite(out).all()
    # 8 numeric + 6 engineered + 5 one-hot
    assert out.shape == (5, 19)


def test_to_price_clips_extremes():
    assert to_price(np.array([50.0]))[0] == pytest.approx(600_000, rel=1e-6)
    assert to_price(np.array([np.log1p(200_000)]))[0] == pytest.approx(200_000)


@pytest.mark.skipif(not (ROOT / "models" / "house_price_model.joblib").exists(),
                    reason="model not trained")
def test_richer_area_predicts_higher():
    import joblib
    from predict import predict_price
    model = joblib.load(ROOT / "models" / "house_price_model.joblib")
    base = dict(lat=37.5, lon=-122.2, age=30, rooms=2000, bedrooms=400,
                population=1100, households=400, ocean="NEAR BAY")
    low = predict_price(model, income=2.0, **base)
    high = predict_price(model, income=10.0, **base)
    assert high > low > 0
