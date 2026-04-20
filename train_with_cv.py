import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nfold", type=int, default=5)
    args = parser.parse_args()

    print("=" * 60)
    print("LightGBM Cross-Validation - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")
    print(f"[ENV] Platform: {platform.platform()}")

    try:
        import lightgbm as lgb
        import numpy as np
        from sklearn.datasets import load_wine
        print(f"[ENV] LightGBM: {lgb.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[DEVICE] CPU")

    wine = load_wine()
    dtrain = lgb.Dataset(wine.data, label=wine.target)
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    params = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
              "verbosity": -1, "seed": args.seed}
    print(f"\n[TRAIN] CV: nfold={args.nfold}, num_boost_round=100")
    print(f"[TRAIN] Params: {params}")

    start = time.time()
    try:
        cv = lgb.cv(params, dtrain, num_boost_round=100, nfold=args.nfold, seed=args.seed,
                    callbacks=[lgb.log_evaluation(10)])
        best = min(cv["valid multi_logloss-mean"])
        best_round = cv["valid multi_logloss-mean"].index(best)
        print(f"\n[TRAIN] Completed in {time.time()-start:.2f}s")
        print(f"[RESULT] Best multi_logloss: {best:.4f} at round {best_round}")
    except Exception as e:
        print(f"[ERROR] CV failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"[DONE] Completed (seed={args.seed}, nfold={args.nfold})")

if __name__ == "__main__":
    main()
