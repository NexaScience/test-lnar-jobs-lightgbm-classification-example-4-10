import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("LightGBM Hyperparameter Search - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")

    try:
        import lightgbm as lgb
        from sklearn.datasets import load_wine
        from sklearn.model_selection import GridSearchCV
        print(f"[ENV] LightGBM: {lgb.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[DEVICE] CPU")

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples")

    param_grid = {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "num_leaves": [15, 31]}
    total_combos = 1
    for v in param_grid.values():
        total_combos *= len(v)
    print(f"\n[SEARCH] Grid: {param_grid}")
    print(f"[SEARCH] Total combinations: {total_combos}, cv=3 -> {total_combos*3} fits")

    start = time.time()
    try:
        model = lgb.LGBMClassifier(random_state=args.seed, verbosity=-1)
        grid = GridSearchCV(model, param_grid, cv=3, scoring="accuracy", verbose=1)
        grid.fit(wine.data, wine.target)
        print(f"\n[SEARCH] Completed in {time.time()-start:.2f}s")
        print(f"[RESULT] Best params: {grid.best_params_}")
        print(f"[RESULT] Best accuracy: {grid.best_score_:.4f}")
    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"[DONE] Completed (seed={args.seed})")

if __name__ == "__main__":
    main()
