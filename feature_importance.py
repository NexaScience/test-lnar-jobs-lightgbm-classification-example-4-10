"""Train a LightGBM model and display feature importance for the Wine dataset."""

import argparse

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.datasets import load_wine


def parse_args():
    parser = argparse.ArgumentParser(description="Feature importance analysis with LightGBM on Wine dataset")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of boosting rounds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data
    data = load_wine()
    X, y = data.data, data.target

    # Train
    model = LGBMClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        verbosity=-1,
    )
    model.fit(X, y)

    # Feature importance
    importance_df = pd.DataFrame({
        "feature": data.feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print("Feature Importance:")
    print(importance_df.to_string(index=False))

    # Save to CSV
    output_path = "feature_importance.csv"
    importance_df.to_csv(output_path, index=False)
    print(f"\nFeature importance saved to {output_path}")


if __name__ == "__main__":
    main()
