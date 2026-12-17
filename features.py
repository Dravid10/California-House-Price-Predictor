import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
            "population", "households", "median_income"]
CAT_COLS = ["ocean_proximity"]
TARGET = "median_house_value"

# (lat, lon) of the two big job centres. Raw lat/lon only helps a model that
# can carve up the map (trees); "how far from LA/SF" is usable by any model.
CITIES = {"la": (34.05, -118.24), "sf": (37.77, -122.42)}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def to_price(log_pred):
    # the dataset's prices sit between ~$15k and $500k (it's capped). Clipping in
    # log space stops the linear model from extrapolating to billion-dollar
    # predictions on a few weird districts, which happened before I added this
    return np.expm1(np.clip(log_pred, np.log1p(10_000), np.log1p(600_000)))


class HousingFeatures(BaseEstimator, TransformerMixin):
    """Adds per-household ratios and distance-to-city features.

    The raw columns are totals for a whole district (e.g. total_rooms = 3000)
    which mostly measure how big the district is, not how nice the houses are.
    Ratios fix that.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=NUM_COLS).copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_ratio"] = X["total_bedrooms"] / X["total_rooms"]
        X["people_per_household"] = X["population"] / X["households"]
        for name, (lat, lon) in CITIES.items():
            X[f"dist_{name}_km"] = haversine_km(X["latitude"], X["longitude"], lat, lon)
        X["dist_nearest_city_km"] = X[[f"dist_{c}_km" for c in CITIES]].min(axis=1)
        # heavy right tails -> log. The ratios have some crazy outliers too
        # (a district with 1243 people per household...) which wrecked the
        # linear model until I logged them as well
        for col in ["total_rooms", "total_bedrooms", "population", "households", "median_income",
                    "rooms_per_household", "people_per_household"]:
            X[col] = np.log1p(X[col])
        return X

    def get_feature_names_out(self, input_features=None):
        extra = ["rooms_per_household", "bedrooms_ratio", "people_per_household",
                 *[f"dist_{c}_km" for c in CITIES], "dist_nearest_city_km"]
        return np.array(NUM_COLS + extra)


def build_preprocessor():
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # total_bedrooms has ~200 NaNs
        ("features", HousingFeatures()),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
