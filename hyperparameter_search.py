"""Grid search over LightGBM hyperparameters on the Wine dataset."""
import argparse

from lightgbm import LGBMClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV


def main():
    parser = argparse.ArgumentParser(description="LightGBM grid search on Wine")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)

    model = LGBMClassifier(random_state=args.seed, verbosity=-1)
    param_grid = {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31],
    }

    search = GridSearchCV(model, param_grid, cv=3, scoring="accuracy")
    search.fit(X, y)

    print(f"Best params: {search.best_params_}")
    print(f"Best accuracy: {search.best_score_:.4f}")


if __name__ == "__main__":
    main()
