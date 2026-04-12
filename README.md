# LightGBM Classification Example

Minimal LightGBM classification scripts using the Wine dataset from scikit-learn.

## Setup

```bash
pip install -r requirements.txt
```

## Scripts

| Script | Description |
|---|---|
| `train.py` | Train/test split, print accuracy |
| `train_with_cv.py` | Cross-validation via `lgb.cv()` |
| `hyperparameter_search.py` | Grid search over a small param grid |
| `feature_importance.py` | Print sorted feature importances |

All scripts accept `--seed` (default 42). `train_with_cv.py` also accepts `--nfold` (default 5).

## Dataset

The Wine dataset contains 178 samples with 13 chemical features from three wine cultivars, loaded directly from scikit-learn.
