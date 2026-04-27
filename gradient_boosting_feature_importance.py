import argparse
import sys
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="Gradient Boosting Feature Importance")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("Gradient Boosting Feature Importance - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")

    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.datasets import load_wine
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    print(f"\n[TRAIN] GradientBoostingClassifier(n_estimators=100, seed={args.seed})...")
    start = time.time()
    try:
        model = GradientBoostingClassifier(n_estimators=100, random_state=args.seed)
        model.fit(wine.data, wine.target)
        print(f"[TRAIN] Completed in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[RESULT] Feature Importances:")
    importances = model.feature_importances_
    imps = sorted(zip(wine.feature_names, importances), key=lambda x: -x[1])
    max_imp = max(importances)
    for name, imp in imps:
        bar = "█" * int(imp / max_imp * 30)
        print(f"[RESULT]   {name:25s}: {imp:.4f} {bar}")

    print(f"\n[DONE] Completed (seed={args.seed})")

if __name__ == "__main__":
    main()
