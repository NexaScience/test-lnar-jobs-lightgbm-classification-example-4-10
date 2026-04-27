import argparse
import sys
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="KNN Feature Importance (permutation)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_neighbors", type=int, default=5)
    args = parser.parse_args()

    print("=" * 60)
    print("KNN Feature Importance - Verbose Mode")
    print("=" * 60)
    print(f"\n[ENV] Python: {sys.version}")

    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.datasets import load_wine
        from sklearn.model_selection import train_test_split
        from sklearn.inspection import permutation_importance
        from sklearn.preprocessing import StandardScaler
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    wine = load_wine()
    print(f"[DATA] Wine: {wine.data.shape[0]} samples, {wine.data.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.2, random_state=args.seed
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"\n[TRAIN] KNeighborsClassifier(n_neighbors={args.n_neighbors})...")
    start = time.time()
    try:
        model = KNeighborsClassifier(n_neighbors=args.n_neighbors)
        model.fit(X_train, y_train)
        print(f"[TRAIN] Completed in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[RESULT] Feature Importances (permutation, mean decrease in accuracy):")
    try:
        result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=args.seed)
        importances = result.importances_mean
        imps = sorted(zip(wine.feature_names, importances), key=lambda x: -x[1])
        max_imp = max(importances) if max(importances) > 0 else 1.0
        for name, imp in imps:
            bar = "█" * max(0, int(imp / max_imp * 30))
            print(f"[RESULT]   {name:25s}: {imp:.4f} {bar}")
    except Exception as e:
        print(f"[ERROR] {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"\n[DONE] Completed (seed={args.seed})")

if __name__ == "__main__":
    main()
