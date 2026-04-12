"""Cross-validation with LightGBM's built-in cv function on the Wine dataset."""

import argparse

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_wine


def parse_args():
    parser = argparse.ArgumentParser(description="LightGBM cross-validation on the Wine dataset")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of boosting rounds")
    parser.add_argument("--max-depth", type=int, default=-1, help="Max tree depth (-1 for no limit)")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--num-leaves", type=int, default=31, help="Max number of leaves per tree")
    parser.add_argument("--nfold", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data
    data = load_wine()
    X, y = data.data, data.target

    # Create LightGBM dataset
    lgb_data = lgb.Dataset(X, label=y)

    # Parameters
    params = {
        "objective": "multiclass",
        "num_class": len(np.unique(y)),
        "metric": "multi_logloss",
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "verbosity": -1,
        "seed": args.seed,
    }

    # Run cross-validation
    cv_results = lgb.cv(
        params,
        lgb_data,
        num_boost_round=args.n_estimators,
        nfold=args.nfold,
        seed=args.seed,
        return_cvbooster=False,
    )

    # Print results
    metric_key = "valid multi_logloss-mean"
    if metric_key not in cv_results:
        # Older LightGBM versions use a different key format
        possible_keys = [k for k in cv_results.keys() if "multi_logloss" in k and "mean" in k]
        metric_key = possible_keys[0] if possible_keys else list(cv_results.keys())[0]

    best_iteration = np.argmin(cv_results[metric_key]) + 1
    best_score = np.min(cv_results[metric_key])

    print(f"Best iteration: {best_iteration}")
    print(f"Best CV multi_logloss: {best_score:.4f}")

    stddev_key = metric_key.replace("mean", "stdv")
    if stddev_key in cv_results:
        stddev_at_best = cv_results[stddev_key][best_iteration - 1]
        print(f"Stddev at best iteration: {stddev_at_best:.4f}")


if __name__ == "__main__":
    main()
