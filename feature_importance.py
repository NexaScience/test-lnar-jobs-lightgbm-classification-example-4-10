"""Train a LightGBM model and display feature importances for the Wine dataset."""
import argparse

from lightgbm import LGBMClassifier
from sklearn.datasets import load_wine


def main():
    parser = argparse.ArgumentParser(description="LightGBM feature importance on Wine")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_wine()
    model = LGBMClassifier(n_estimators=100, random_state=args.seed, verbosity=-1)
    model.fit(data.data, data.target)

    importances = sorted(
        zip(data.feature_names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )

    print("Feature importances:")
    for name, score in importances:
        print(f"  {name}: {score}")


if __name__ == "__main__":
    main()
