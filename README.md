# California House Price Predictor

A regression model that predicts the median house value of a California district (1990 census data) from location, income and housing stats. The focus is on a clean scikit-learn pipeline: custom feature engineering, a log-transformed target, model comparison with cross-validation, and hyperparameter tuning.

**Final model: tuned HistGradientBoosting with test R² = 0.851, RMSE ≈ $44k, median error ≈ 10%.**

![price map](images/price_map.png)

## Results

20,640 districts. The split is 80/20, stratified by income bracket.

| Model | 5-fold CV RMSE |
|---|---|
| Ridge regression (baseline) | $63,192 |
| Random forest (200 trees) | $48,741 |
| HistGradientBoosting (default) | $47,779 |
| **HistGradientBoosting (tuned)** | **$45,948** |

Tuned model on the held-out test set (4,128 districts):

| RMSE | MAE | R² | Median abs % error |
|---|---|---|---|
| $44,094 | $28,334 | 0.851 | 10.3% |

<p float="left">
  <img src="images/pred_vs_actual.png" width="360">
  <img src="images/feature_importance.png" width="420">
</p>

The flat line at the top of the left plot comes from the dataset: prices are **capped at $500,001**. About 4.4% of the test districts sit at the cap. For those the true value is unknown (it could be $2M), and the RMSE on them is ~$89k. On the rest it's ~$41k.

## What I did

**Feature engineering** (`features.py`, a custom sklearn transformer so it runs inside the pipeline):
- Per-household ratios: `rooms_per_household`, `bedrooms_ratio`, `people_per_household`. The raw columns are district totals, so they mostly measure district size.
- Distance (haversine) to Los Angeles and San Francisco, plus distance to the nearer of the two.
- Log transform for the heavy-tailed columns. The ratios had extreme outliers (one district has 1,243 people per household 🤔) that broke the linear model until I logged them.
- Median imputation for the ~200 missing `total_bedrooms` values, and one-hot encoding for `ocean_proximity`.

**Target**: the model predicts `log(price)` and converts back (`TransformedTargetRegressor`). This makes the errors relative: being off by $50k on a $100k house is much worse than on a $450k one. Predictions are clipped to a sane range in log space, because Ridge occasionally extrapolated to absurd values on outlier districts.

**Tuning**: `RandomizedSearchCV` with 20 iterations over learning rate, number of iterations, leaf count, min samples per leaf and L2. Best: `learning_rate=0.03, max_iter=500, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.1`.

**Takeaways**
- Median income is by far the most important feature, followed by location.
- Trees beat Ridge by a lot ($46k vs $63k). Price depends on location in a very non-linear way (coast vs inland, Bay Area vs Central Valley), and a linear model can't capture that even with the distance features.

## Running it

```bash
pip install -r requirements.txt
python download_data.py
python train.py          # ~2 min (includes the hyperparameter search)
python predict.py --lat 37.88 --lon -122.23 --income 8.3 --age 41 \
    --rooms 880 --bedrooms 129 --population 322 --households 126 --ocean "NEAR BAY"
# Estimated median house value: $429,037
pytest tests
```

## Files

```
house-price-predictor/
|-- download_data.py
|-- features.py        # custom transformer + preprocessing pipeline
|-- train.py           # CV comparison, tuning, evaluation, plots
|-- predict.py         # CLI for a single district
|-- metrics.json       # numbers from the last run
|-- images/
`-- tests/
```

## Limitations

- The data is from 1990, so the dollar values are from 1990 too. This is a modelling exercise, not a price estimator for today.
- The $500k cap makes the top end unreliable. One fix would be to treat it as censored data, or drop those rows when training.
- Hyperparameter search was small (20 configs). Optuna, or a proper LightGBM/XGBoost setup, would probably get a bit more.
