"""Cross-validate a LightGBM model on the Wine dataset using lgb.cv()."""
import argparse

import lightgbm as lgb
from sklearn.datasets import load_wine


def main():
    parser = argparse.ArgumentParser(description="LightGBM cross-validation on Wine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nfold", type=int, default=5)
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    dataset = lgb.Dataset(X, label=y)

    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "verbosity": -1,
        "seed": args.seed,
    }

    result = lgb.cv(
        params, dataset, num_boost_round=100, nfold=args.nfold, seed=args.seed
    )

    key = "valid multi_logloss-mean"
    best_score = min(result[key])
    best_round = result[key].index(best_score) + 1
    print(f"Best multi_logloss: {best_score:.4f} at round {best_round}")


if __name__ == "__main__":
    main()
