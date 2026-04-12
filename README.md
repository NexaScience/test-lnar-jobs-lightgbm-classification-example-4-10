# LightGBM Classification Example

A minimal example of training LightGBM classifiers on the Wine dataset from scikit-learn.

## Setup

```bash
pip install -r requirements.txt
```

## Scripts

### train.py

Train a LightGBM classifier with a train/test split. Prints accuracy and classification report, saves the model to `model.joblib`.

```bash
python train.py
python train.py --n-estimators 200 --learning-rate 0.05 --test-size 0.3
```

### train_with_cv.py

Run cross-validation using LightGBM's built-in `lgb.cv()` with multi-class log loss.

```bash
python train_with_cv.py
python train_with_cv.py --nfold 10 --n-estimators 300
```

### hyperparameter_search.py

Grid search over key hyperparameters using scikit-learn's `GridSearchCV`.

```bash
python hyperparameter_search.py
python hyperparameter_search.py --cv 3
```

### feature_importance.py

Train a model and print feature importance scores sorted by importance. Saves results to `feature_importance.csv`.

```bash
python feature_importance.py
python feature_importance.py --n-estimators 200
```

## Dataset

The Wine dataset contains 178 samples of 13 chemical features from three wine cultivars. It is loaded directly from scikit-learn.
