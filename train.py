"""Train and evaluate house price models on the California housing data.

    python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from features import CAT_COLS, NUM_COLS, TARGET, build_preprocessor, to_price

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "housing.csv"
IMG = ROOT / "images"
SEED = 42


def load_split():
    if not DATA.exists():
        raise SystemExit("data/housing.csv not found - run `python download_data.py`")
    df = pd.read_csv(DATA)
    # stratify on income buckets so train/test have the same income mix -
    # income is by far the strongest predictor so this matters
    income_cat = pd.cut(df["median_income"], bins=[0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    train, test = train_test_split(df, test_size=0.2, stratify=income_cat, random_state=SEED)
    return train, test


def make_model(regressor):
    # predicting log(price) and converting back works better: errors become
    # relative instead of being dominated by the expensive districts
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", build_preprocessor()), ("model", regressor)]),
        func=np.log1p, inverse_func=to_price, check_inverse=False)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def main():
    train, test = load_split()
    X_train, y_train = train[NUM_COLS + CAT_COLS], train[TARGET]
    X_test, y_test = test[NUM_COLS + CAT_COLS], test[TARGET]
    print(f"train: {len(train)}  test: {len(test)}")

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=SEED),
    }
    cv = KFold(5, shuffle=True, random_state=SEED)
    cv_rmse = {}
    for name, reg in candidates.items():
        scores = -cross_val_score(make_model(reg), X_train, y_train, cv=cv,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
        cv_rmse[name] = float(scores.mean())
        print(f"  {name:<24} CV RMSE = ${scores.mean():>9,.0f}  (+/- {scores.std():,.0f})")

    # gradient boosting usually wins here, tune it a bit
    print("\ntuning HistGradientBoosting...")
    search = RandomizedSearchCV(
        make_model(HistGradientBoostingRegressor(random_state=SEED)),
        param_distributions={
            "regressor__model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "regressor__model__max_iter": [300, 500, 800],
            "regressor__model__max_leaf_nodes": [15, 31, 63],
            "regressor__model__min_samples_leaf": [10, 20, 40],
            "regressor__model__l2_regularization": [0.0, 0.1, 1.0],
        },
        n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=SEED)
    search.fit(X_train, y_train)
    best_params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    cv_rmse["hgb_tuned"] = float(-search.best_score_)
    print(f"  best CV RMSE = ${-search.best_score_:,.0f}  params: {best_params}")

    model = search.best_estimator_
    pred = model.predict(X_test)
    metrics = {
        "cv_rmse": {k: round(v) for k, v in cv_rmse.items()},
        "best_params": best_params,
        "test_rmse": round(rmse(y_test, pred)),
        "test_mae": round(mean_absolute_error(y_test, pred)),
        "test_r2": round(r2_score(y_test, pred), 4),
        "test_median_abs_pct_error": round(float(np.median(np.abs(pred - y_test) / y_test)) * 100, 2),
    }
    print("\ntest set:", json.dumps({k: v for k, v in metrics.items() if k.startswith("test")}, indent=2))

    make_plots(model, X_test, y_test, pred, train)

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "house_price_model.joblib")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved model + metrics")


def make_plots(model, X_test, y_test, pred, train):
    IMG.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test / 1000, pred / 1000, s=4, alpha=0.3)
    lim = [0, 520]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="actual ($1000s)", ylabel="predicted ($1000s)",
           title="Predicted vs actual (test set)")
    fig.tight_layout()
    fig.savefig(IMG / "pred_vs_actual.png", dpi=120)

    # permutation importance on the raw input columns, so it's easy to read
    sample = X_test.sample(2000, random_state=SEED)
    imp = permutation_importance(model, sample, y_test.loc[sample.index], n_repeats=5,
                                 random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(np.array(sample.columns)[order], imp.importances_mean[order] / 1000, color="#4a7ebb")
    ax.set(xlabel="RMSE increase when shuffled ($1000s)", title="Permutation importance")
    fig.tight_layout()
    fig.savefig(IMG / "feature_importance.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    sc = ax.scatter(train["longitude"], train["latitude"], c=train[TARGET] / 1000, s=train["population"] / 300,
                    cmap="viridis", alpha=0.4)
    fig.colorbar(sc, label="median house value ($1000s)")
    ax.set(xlabel="longitude", ylabel="latitude", title="California districts (training data)")
    fig.tight_layout()
    fig.savefig(IMG / "price_map.png", dpi=120)
    plt.close("all")


if __name__ == "__main__":
    main()
