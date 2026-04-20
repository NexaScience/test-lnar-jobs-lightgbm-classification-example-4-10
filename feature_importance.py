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
    print("LightGBM Feature Importance - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")

    try:
        import lightgbm as lgb
        from sklearn.datasets import load_wine
        print(f"[ENV] LightGBM: {lgb.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[DEVICE] CPU")

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    print(f"\n[TRAIN] LGBMClassifier(n_estimators=100, seed={args.seed})...")
    start = time.time()
    try:
        model = lgb.LGBMClassifier(n_estimators=100, random_state=args.seed, verbosity=-1)
        model.fit(wine.data, wine.target)
        print(f"[TRAIN] Completed in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[RESULT] Feature Importances:")
    imps = sorted(zip(wine.feature_names, model.feature_importances_), key=lambda x: -x[1])
    for name, imp in imps:
        bar = "█" * int(imp / max(model.feature_importances_) * 30)
        print(f"[RESULT]   {name:25s}: {imp:4d} {bar}")

    print(f"\n[DONE] Completed (seed={args.seed})")

if __name__ == "__main__":
    main()
