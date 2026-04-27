import argparse
import sys
import platform
import time
import traceback

def main():
    parser = argparse.ArgumentParser(description="Logistic Regression Classification")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max_iter", type=int, default=1000)
    args = parser.parse_args()

    print("=" * 60)
    print("Logistic Regression Classification - Verbose Mode")
    print("=" * 60)
    print("\n[ENV] Python:", sys.version)
    print("[ENV] Platform:", platform.platform())

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.datasets import load_wine
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.preprocessing import StandardScaler
        import sklearn
        print(f"[ENV] sklearn: {sklearn.__version__}")
    except ImportError as e:
        print(f"[ERROR] Import failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[DATA] Loading Wine dataset...")
    try:
        wine = load_wine()
        X, y = wine.data, wine.target
        print(f"[DATA] Samples: {X.shape[0]}, Features: {X.shape[1]}, Classes: {len(set(y))}")
    except Exception as e:
        print(f"[ERROR] Data loading failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"\n[SPLIT] test_size=0.2, seed={args.seed}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    print(f"[SPLIT] Train: {len(X_train)}, Test: {len(X_test)}")

    print("\n[PREPROCESS] Applying StandardScaler...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"\n[TRAIN] LogisticRegression(C={args.C}, max_iter={args.max_iter}, seed={args.seed})...")
    start_time = time.time()
    try:
        model = LogisticRegression(C=args.C, max_iter=args.max_iter, random_state=args.seed)
        model.fit(X_train, y_train)
        print(f"[TRAIN] Completed in {time.time()-start_time:.2f}s")
    except Exception as e:
        print(f"[ERROR] Training failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n[EVAL] Evaluating...")
    try:
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"[EVAL] Accuracy: {acc:.4f}")
        print(f"\n[EVAL] Classification Report:")
        print(classification_report(y_test, y_pred, target_names=wine.target_names))
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"[DONE] Experiment completed (seed={args.seed})")

if __name__ == "__main__":
    main()
