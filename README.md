# Gridlock: Geohash-Level Traffic Demand Forecasting

Predicts normalised traffic demand for a geohash cell at a 15-minute time slot, given road and weather context. The repo contains the exploratory notebook, a training script that benchmarks seven regressors, an inference script that writes `submission.csv`, and the trained XGBoost artifacts.

The main result is the effect of feature engineering, and how much of it survives honest validation. On a random 80/20 split, XGBoost goes from R² 0.739 to 0.943 with the engineered features. Validated the way the model would be used, predicting later time slots from earlier ones, it scores **0.81 ± 0.08** in 5-fold expanding-window CV (baseline 0.70 ± 0.07) and 0.742 on the last 20% of time slots. The time-based numbers are the ones to quote.

## Data

Competition-style CSVs, all included in the repo:

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 77,299 | `geohash`, `day`, `timestamp` (`H:M`, 15-min slots), `demand`, `RoadType`, `NumberofLanes`, `LargeVehicles`, `Landmarks`, `Temperature`, `Weather` |
| `test.csv` | 41,778 | Same columns without `demand` |
| `sample_submission.csv` | 5 | `Index,demand` format |

Some facts from the notebook:
- `demand` lies in (0, 1] with skew 3.73, so the models are trained on `log1p(demand)`.
- Missing values in train: `Temperature` 2,495, `Weather` 797, `RoadType` 600.
- The data has 1,249 unique geohashes in train and 1,190 in test. Ten test geohashes never appear in train.
- Train covers day 48 and day 49 up to 02:00. Test covers day 49 from 02:15 onward, so the real task is predicting the next time window.

## Pipeline

```
train.csv ──(notebook: one-hot RoadType/LargeVehicles/Weather,
             Landmarks->0/1, Temperature mean-fill)──> encoded_df.csv
                                                           │
                                                      train.py
     ┌─────────────────────────────────────────────────────┤
     │ feature engineering                                  │
     │  time: hour, day_of_week, month, is_weekend,         │
     │        is_peak (7-9, 17-19), sin/cos of hour/dow/month│
     │  space: geohash -> lat/lon (pygeohash.decode)        │
     │  interactions: temp x peak, lanes x highway,         │
     │        temp x rainy/snowy/foggy                      │
     │  target encoding: geohash -> mean demand (train only)│
     ├──────────────────────────────────────────────────────┤
     │ 80/20 random split, 7 models, metrics + plots        │
     │ retrain XGBoost on all rows                          │
     └──> xgb_model.pkl, gh_map.pkl, feature_cols.pkl
                                                           │
test.csv ──> test.py (same imputation, one-hot and features,
                      column alignment to feature_cols.pkl)
                      ──> expm1(model.predict) ──> submission.csv
```

Details worth noting:
- **Log target.** Models fit `log1p(demand)` and predictions are inverted with `expm1`.
- **Cyclical time encoding.** sin/cos pairs keep 23:45 next to 00:00 for the linear and distance-based models.
- **Leak-aware target encoding.** During evaluation, `geohash_mean_demand` is computed from the training split only. Unseen geohashes get the global mean. The final model recomputes the map on all training rows and pickles it with the fallback in `gh_map.pkl`.
- **Scaled vs unscaled.** Ridge, Lasso, KNN, SVR and the MLP use `StandardScaler` inputs. The decision tree and XGBoost use raw features.
- **Train/serve alignment.** `test.py` builds timestamps with the same `build_datetime` as training, adds any column missing from `feature_cols.pkl` as zeros and orders columns to match, so the pickled model always gets its 32 features. Predictions are clipped at 0.

## Results

### Honest validation (`evaluate.py`)

`python evaluate.py` (about 75 s on 2 CPU cores) writes `results/eval_results.json`. XGBoost with `train.py`'s hyperparameters; the geohash target encoding is always fitted on the training rows of each split or fold. R² is on the `log1p` scale; MAE and RMSE on the original scale.

| Validation | Baseline R² (14 raw features) | Engineered R² (32 features) | Engineered MAE |
|---|---:|---:|---:|
| Random 80/20 split | 0.7393 | 0.9435 | 0.0212 |
| Time-ordered hold-out (last 20% of slots) | 0.7132 | 0.7424 | 0.0386 |
| Expanding-window CV, 5 folds (mean ± std) | 0.7015 ± 0.0709 | 0.8135 ± 0.0827 | 0.0333 |
| Naive per-geohash mean (time hold-out) | | 0.4156 | 0.0556 |

Feature-group ablation, R² (`results/eval_results.json` → `ablation`):

| Feature set | Random split | Time hold-out |
|---|---:|---:|
| all engineered | 0.9435 | 0.7424 |
| baseline | 0.7393 | 0.7132 |
| baseline + location (lat/lon) | 0.8565 | 0.7848 |
| baseline + target encoding | 0.8691 | 0.7864 |
| baseline + time | 0.7409 | 0.6910 |
| all minus time | 0.8805 | 0.7827 |
| all minus interactions | 0.9445 | 0.7399 |
| all + Index (old feature set) | 0.9452 | 0.6789 |

What this shows:
- **Location identity carries the model.** Adding just lat/lon or the per-geohash target encoding to the baseline gets most of the gain; the interaction features add nothing.
- **Calendar features hurt forecasting.** The data covers about two days, so `day_of_week`/`month` can't generalise to a new time window: dropping the time group raises time-hold-out R² from 0.742 to 0.783. Hour-of-day would be worth keeping on its own; that split hasn't been tested.
- **`Index` was a leak-like feature.** It's a row id that rises with time. Keeping it barely changes the random split but drops the time hold-out to 0.679. `train.py` now drops it.

### Model comparison (random split)

The split is a random 80/20 split (`random_state=42`, 61,839 / 15,460 rows). RMSE and MAE are measured on the original demand scale after `expm1`. R² is computed on the `log1p` scale. The "before" table comes from the notebook (`flipkart_gridlock2.ipynb`); the "after" table is from `train.py` with the fixed features.

**Before feature engineering** (raw encoded columns only, no time-of-day features):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| XGBoost | 0.0706 | 0.0473 | 0.7502 |
| ANN (MLP) | 0.0701 | 0.0482 | 0.7497 |
| Ridge | 0.0707 | 0.0484 | 0.7447 |
| Lasso | 0.0707 | 0.0485 | 0.7443 |
| Decision Tree | 0.0730 | 0.0481 | 0.7369 |
| KNN | 0.0730 | 0.0492 | 0.7271 |
| SVR | 0.0833 | 0.0675 | 0.5989 |

**After feature engineering** (`train.py`, 32 features, `Index` dropped, deterministic timestamps):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **XGBoost** | **0.0318** | **0.0212** | **0.9435** |
| ANN (MLP 256-128-64) | 0.0380 | 0.0244 | 0.9243 |
| Decision Tree | 0.0384 | 0.0238 | 0.9231 |
| SVR | 0.0427 | 0.0284 | 0.9045 |
| KNN | 0.0455 | 0.0299 | 0.8907 |
| Ridge | 0.0529 | 0.0347 | 0.8560 |
| Lasso | 0.0532 | 0.0349 | 0.8546 |

On the random split every model gains 0.11–0.31 R² from the features. The time-based table above shows how much of that is real.

| Baseline comparison | With feature engineering |
|---|---|
| ![Baseline model comparison](model_comparison.png) | ![Model comparison with FE](model_comparison_fe.png) |

![XGBoost feature importance](xgb_feature_importance.png)

The road-type one-hots account for about 95% of the XGBoost gain importance (Highway 46%, Residential 40%, Street 9%). `geohash_mean_demand` and `lanes_x_highway` come next at about 1% each. Gain importance and the ablation answer different questions: road type splits the trees, but the ablation shows location identity is what generalises to new time slots.

![XGBoost residuals](residuals.png)

## How to run

```bash
pip install -r requirements.txt     # numpy pandas matplotlib seaborn scikit-learn xgboost pygeohash

python train.py    # reads encoded_df.csv; prints the 7-model table, saves the PNGs
                   # and xgb_model.pkl, gh_map.pkl, feature_cols.pkl (SVR makes this take ~20 min)
python test.py     # reads test.csv + the pickles; writes submission.csv (Index, demand)
python evaluate.py # random vs time-based validation and ablation -> results/eval_results.json
```

The scripts use relative paths, so run them from the repo root. `encoded_df.csv` is produced by the notebook (cells 33–42) and is already committed. The pickles, plots and `submission.csv` in the repo come from `train.py` / `test.py` with the current feature code.

## Limitations / next steps

- **Short history.** Training data covers about two days, so calendar features can't generalise, and the time-based scores vary a lot by fold (0.71–0.93). Dropping `day_of_week`/`month` while keeping hour-of-day is the next experiment.
- **Imputation mismatch.** In training, rows with missing `RoadType` became all-zero one-hots. `test.py` fills them with the test-set mode instead, which is also fitted on test data.
- No hyperparameter search. The XGBoost settings were chosen by hand; any tuning should use the time-based CV.
- `technical_documentation.docx` reports numbers from an earlier run (XGBoost R² 0.9436, RMSE 0.0318). The tables above are current.

Fixed: random-only validation (now also time-ordered hold-out and CV), timestamps parsed relative to the run date in `train.py`/`test.py` (now `2023-01-01 + day` + slot, as in the notebook), `Index` used as a feature, negative predictions.
