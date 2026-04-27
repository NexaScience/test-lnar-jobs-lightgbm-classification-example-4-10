import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="Logistic Regression Hyperparameter Search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nfold", type=int, default=5)
    args = parser.parse_args()

    print("=" * 60)
    print("Logistic Regression Hyperparameter Search - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")
    print(f"[ENV] Platform: {platform.platform()}")

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.datasets import load_wine
        from sklearn.model_selection import GridSearchCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    param_grid = {
        "lr__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "lr__penalty": ["l1", "l2"],
        "lr__solver": ["liblinear"],
    }
    print(f"\n[SEARCH] GridSearchCV: nfold={args.nfold}")
    print(f"[SEARCH] param_grid: {param_grid}")

    start = time.time()
    try:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, random_state=args.seed)),
        ])
        search = GridSearchCV(pipeline, param_grid, cv=args.nfold, scoring="accuracy", n_jobs=-1)
        search.fit(wine.data, wine.target)
        print(f"\n[SEARCH] Completed in {time.time()-start:.2f}s")
        print(f"[RESULT] Best params: {search.best_params_}")
        print(f"[RESULT] Best CV accuracy: {search.best_score_:.4f}")

        print(f"\n[RESULT] Top 5 parameter combinations:")
        results = sorted(
            zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]),
            key=lambda x: -x[1],
        )
        for i, (params, score) in enumerate(results[:5], 1):
            print(f"[RESULT]   {i}. accuracy={score:.4f}  {params}")
    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"\n[DONE] Completed (seed={args.seed}, nfold={args.nfold})")

if __name__ == "__main__":
    main()
