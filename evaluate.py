"""
evaluate.py — Honest evaluation of the XGBoost demand model.

Reports, with fixed seeds and the exact feature code / hyper-parameters of
train.py (imported, not copied):

  1. random 80/20 split (what the README headline used)  — baseline vs engineered
  2. time-ordered hold-out (train on the earliest 80% of rows, test on the rest)
  3. expanding-window time-series CV (5 folds, mean ± std)
  4. feature-group ablation (time / location / interactions / target encoding)
     on both the random split and the time-ordered hold-out

The geohash target encoding is always fitted on the training rows of the
split/fold being evaluated and only then applied to its test rows.

R² is computed on the log1p scale (the scale the model is trained on, and the
convention used in the README); MAE and RMSE are on the original demand scale.

Usage (from the repo root):
    python evaluate.py                       # writes results/eval_results.json
    python evaluate.py --n-jobs 4 --out results/eval_results.json
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from train import (DROP_COLS, FEATURE_GROUPS, TARGET_ENC_COL,
                   apply_target_encoding, engineer_features,
                   fit_target_encoding, make_xgb)

SEED = 42
TEST_FRACTION = 0.2
N_CV_FOLDS = 5


def metrics(y_log, pred_log):
    y_orig, p_orig = np.expm1(y_log), np.expm1(pred_log)
    return {
        "R2": float(r2_score(y_log, pred_log)),
        "MAE": float(mean_absolute_error(y_orig, p_orig)),
        "RMSE": float(np.sqrt(mean_squared_error(y_orig, p_orig))),
    }


class Evaluator:
    def __init__(self, fe_df, n_jobs):
        self.fe = fe_df.reset_index(drop=True)
        self.y = np.log1p(self.fe['demand'].values)
        self.n_jobs = n_jobs

    def run(self, cols, tr, te):
        """Fit XGBoost (train.py hyper-parameters) on rows `tr`, score rows `te`."""
        X_tr = self.fe.loc[tr, cols].copy()
        X_te = self.fe.loc[te, cols].copy()
        if TARGET_ENC_COL in cols:
            # fitted on the training rows of this split only
            gh_map, fallback = fit_target_encoding(self.fe.loc[tr])
            X_tr[TARGET_ENC_COL] = apply_target_encoding(self.fe.loc[tr, 'geohash'], gh_map, fallback)
            X_te[TARGET_ENC_COL] = apply_target_encoding(self.fe.loc[te, 'geohash'], gh_map, fallback)
        assert not X_tr.isnull().any().any() and not X_te.isnull().any().any()
        model = make_xgb(random_state=SEED, n_jobs=self.n_jobs)
        model.fit(X_tr, self.y[tr])
        out = metrics(self.y[te], model.predict(X_te))
        out["n_features"] = len(cols)
        return out

    def naive_geohash_mean(self, tr, te):
        """Reference: predict each cell's mean training demand (no model)."""
        gh_map, fallback = fit_target_encoding(self.fe.loc[tr])
        pred = apply_target_encoding(self.fe.loc[te, 'geohash'], gh_map, fallback)
        return metrics(self.y[te], np.log1p(pred))


def ablation(ev, base_cols, full_cols, tr, te):
    engineered = [c for g in FEATURE_GROUPS.values() for c in g]
    out = {
        "baseline": ev.run(base_cols, tr, te),
        "all_engineered": ev.run(full_cols, tr, te),
    }
    for name, group in FEATURE_GROUPS.items():
        out[f"baseline_plus_{name}"] = ev.run(base_cols + group, tr, te)
        out[f"all_minus_{name}"] = ev.run([c for c in full_cols if c not in group], tr, te)
    # location identity = lat/lon + per-geohash target encoding
    ident = FEATURE_GROUPS['location'] + FEATURE_GROUPS['target_encoding']
    out["baseline_plus_location_and_target_encoding"] = ev.run(base_cols + ident, tr, te)
    out["all_minus_location_and_target_encoding"] = ev.run(
        [c for c in full_cols if c not in ident], tr, te)
    # `Index` is a row id that increases with time; train.py now drops it.
    # Adding it back shows what it did to the old model.
    out["all_plus_Index"] = ev.run(full_cols + ['Index'], tr, te)
    assert set(full_cols) == set(base_cols) | set(engineered)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='encoded_df.csv')
    ap.add_argument('--out', default=os.path.join('results', 'eval_results.json'))
    ap.add_argument('--n-jobs', type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    encoded = pd.read_csv(args.data)
    fe = engineer_features(encoded)
    full_cols = [c for c in fe.columns if c not in DROP_COLS]
    base_cols = [c for c in encoded.columns if c not in DROP_COLS]
    ev = Evaluator(fe, args.n_jobs)
    idx = np.arange(len(fe))
    # minutes since the first slot; rows of one 15-min slot always stay together
    tmin = ((fe['timestamp'] - fe['timestamp'].min()).dt.total_seconds() / 60).values

    res = {
        "config": {
            "seed": SEED, "test_fraction": TEST_FRACTION, "n_cv_folds": N_CV_FOLDS,
            "model": "XGBRegressor, hyper-parameters from train.make_xgb()",
            "metric_scales": "R2 on log1p(demand); MAE and RMSE on original demand scale",
            "n_rows": int(len(fe)), "n_time_slots": int(len(np.unique(tmin))),
            "n_features_baseline": len(base_cols), "n_features_engineered": len(full_cols),
            "feature_groups": FEATURE_GROUPS,
        }
    }

    # 1 ── random split (same split as train.py) ───────────────────────────────
    tr_r, te_r = train_test_split(idx, test_size=TEST_FRACTION, random_state=SEED)
    print(f"[1/4] random split  train={len(tr_r)} test={len(te_r)}", flush=True)
    abl_random = ablation(ev, base_cols, full_cols, tr_r, te_r)
    res["random_split"] = {
        "n_train": int(len(tr_r)), "n_test": int(len(te_r)),
        "baseline": abl_random["baseline"], "engineered": abl_random["all_engineered"],
        "naive_geohash_mean": ev.naive_geohash_mean(tr_r, te_r),
    }

    # 2 ── time-ordered hold-out: last 20% of rows by time ─────────────────────
    cut = np.sort(tmin, kind='stable')[int((1 - TEST_FRACTION) * len(tmin))]
    tr_t, te_t = idx[tmin < cut], idx[tmin >= cut]
    assert tmin[tr_t].max() < tmin[te_t].min()
    print(f"[2/4] time hold-out train={len(tr_t)} test={len(te_t)}", flush=True)
    abl_time = ablation(ev, base_cols, full_cols, tr_t, te_t)
    res["time_holdout"] = {
        "n_train": int(len(tr_t)), "n_test": int(len(te_t)),
        "train_until": str(fe['timestamp'][tr_t].max()), "test_from": str(fe['timestamp'][te_t].min()),
        "n_test_geohashes_unseen_in_train": int(
            (~pd.Series(fe.loc[te_t, 'geohash'].unique()).isin(fe.loc[tr_t, 'geohash'].unique())).sum()),
        "baseline": abl_time["baseline"], "engineered": abl_time["all_engineered"],
        "engineered_plus_Index": abl_time["all_plus_Index"],
        "naive_geohash_mean": ev.naive_geohash_mean(tr_t, te_t),
    }

    # 3 ── expanding-window CV over sorted unique time slots ───────────────────
    print("[3/4] expanding-window time CV", flush=True)
    blocks = np.array_split(np.sort(np.unique(tmin)), N_CV_FOLDS + 1)
    folds = []
    for i in range(1, N_CV_FOLDS + 1):
        tr = idx[tmin <= blocks[i - 1][-1]]
        te = idx[np.isin(tmin, blocks[i])]
        assert tmin[tr].max() < tmin[te].min()
        folds.append({
            "fold": i, "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_until": str(fe['timestamp'][tr].max()), "test_from": str(fe['timestamp'][te].min()),
            "baseline": ev.run(base_cols, tr, te), "engineered": ev.run(full_cols, tr, te),
        })
        print(f"   fold {i}: engineered R2={folds[-1]['engineered']['R2']:.4f} "
              f"baseline R2={folds[-1]['baseline']['R2']:.4f}", flush=True)
    cv = {"folds": folds}
    for key in ("baseline", "engineered"):
        cv[key] = {}
        for m in ("R2", "MAE", "RMSE"):
            v = np.array([f[key][m] for f in folds])
            cv[key][m] = {"mean": float(v.mean()), "std": float(v.std())}
    res["time_cv_expanding"] = cv

    # 4 ── ablation ────────────────────────────────────────────────────────────
    res["ablation"] = {"random_split": abl_random, "time_holdout": abl_time}
    res["runtime_seconds"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)

    # ── console summary ───────────────────────────────────────────────────────
    def row(name, m):
        print(f"  {name:<46} R2={m['R2']:.4f}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}")

    print("\nRandom 80/20 split")
    row("baseline", res["random_split"]["baseline"]); row("engineered", res["random_split"]["engineered"])
    print("Time-ordered hold-out (last 20%)")
    row("baseline", res["time_holdout"]["baseline"]); row("engineered", res["time_holdout"]["engineered"])
    print(f"Expanding-window CV ({N_CV_FOLDS} folds, mean ± std)")
    for key in ("baseline", "engineered"):
        c = cv[key]
        print(f"  {key:<46} " + "  ".join(f"{m}={c[m]['mean']:.4f}±{c[m]['std']:.4f}" for m in ("R2", "MAE", "RMSE")))
    for split in ("random_split", "time_holdout"):
        print(f"Ablation — {split}")
        for k, v in res["ablation"][split].items():
            row(k, v)
    print(f"\nWrote {args.out}  ({res['runtime_seconds']}s)")


if __name__ == '__main__':
    main()
