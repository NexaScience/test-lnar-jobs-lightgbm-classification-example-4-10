"""Grid search for best LightGBM hyperparameters on the Wine dataset."""

import argparse

from lightgbm import LGBMClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter grid search for LightGBM on Wine dataset")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data
    data = load_wine()
    X, y = data.data, data.target

    # Base model
    model = LGBMClassifier(random_state=args.seed, verbosity=-1)

    # Parameter grid
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [-1, 5, 10],
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.01, 0.05, 0.1],
    }

    # Grid search
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=args.cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X, y)

    # Results
    print(f"Best score: {grid_search.best_score_:.4f}")
    print(f"Best params: {grid_search.best_params_}")


if __name__ == "__main__":
    main()
