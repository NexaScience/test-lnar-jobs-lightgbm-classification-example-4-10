import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="Random Forest Feature Importance")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_estimators", type=int, default=100)
    args = parser.parse_args()

    print("=" * 60)
    print("Random Forest Feature Importance - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import load_wine
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    print(f"\n[TRAIN] RandomForestClassifier(n_estimators={args.n_estimators}, seed={args.seed})...")
    start = time.time()
    try:
        model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.seed)
        model.fit(wine.data, wine.target)
        print(f"[TRAIN] Completed in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[RESULT] Feature Importances (Gini impurity):")
    imps = sorted(zip(wine.feature_names, model.feature_importances_), key=lambda x: -x[1])
    max_imp = max(model.feature_importances_)
    for name, imp in imps:
        bar = "█" * int(imp / max_imp * 30)
        print(f"[RESULT]   {name:25s}: {imp:.4f} {bar}")

    print(f"\n[DONE] Completed (seed={args.seed})")

if __name__ == "__main__":
    main()
