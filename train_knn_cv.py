import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="KNN Cross-Validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--n_neighbors", type=int, default=5)
    parser.add_argument("--weights", type=str, default="uniform", choices=["uniform", "distance"])
    args = parser.parse_args()

    print("=" * 60)
    print("K-Nearest Neighbors Cross-Validation - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")
    print(f"[ENV] Platform: {platform.platform()}")

    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.datasets import load_wine
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        import numpy as np
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    print(f"\n[TRAIN] CV: nfold={args.nfold}, n_neighbors={args.n_neighbors}, weights={args.weights}")
    start = time.time()
    try:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=args.n_neighbors, weights=args.weights)),
        ])
        scores = cross_val_score(pipeline, wine.data, wine.target, cv=args.nfold, scoring="accuracy")
        print(f"\n[TRAIN] Completed in {time.time()-start:.2f}s")
        print(f"[RESULT] Fold accuracies: {[f'{s:.4f}' for s in scores]}")
        print(f"[RESULT] Mean accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    except Exception as e:
        print(f"[ERROR] CV failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"[DONE] Completed (seed={args.seed}, nfold={args.nfold})")

if __name__ == "__main__":
    main()
