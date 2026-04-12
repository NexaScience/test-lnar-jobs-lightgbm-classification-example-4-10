"""Train a LightGBM classifier on the Wine dataset."""
import argparse

from lightgbm import LGBMClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
    parser = argparse.ArgumentParser(description="Train LGBMClassifier on Wine")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed
    )

    model = LGBMClassifier(n_estimators=100, random_state=args.seed, verbosity=-1)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
