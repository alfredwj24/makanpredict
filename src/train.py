"""Training pipeline for MakanPredict — trains, evaluates and saves a price-tier classifier.

The reusable functions here (`load_dataset`, `split_and_featurize`, `build_pipeline`,
`evaluate`) are shared by `notebooks/03_modelling.ipynb` so the notebook and the CLI use one
source of truth.

Usage:
    python -m src.train --data data/processed/foodprice_clean.parquet --model xgboost
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# Allow `python -m src.train` and `python src/train.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET, TIERS,
    add_target, build_features, fit_feature_reference,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_DATA = "data/processed/foodprice_clean.parquet"
DEFAULT_OUTPUT = "models/price_classifier.pkl"
DEFAULT_MODEL = "xgboost"
TIER_TO_CODE = {tier: i for i, tier in enumerate(TIERS)}


def load_dataset(path: str) -> pd.DataFrame:
    """Load the processed dataset (parquet or csv); add the target label if absent."""
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    if TARGET not in df.columns:
        df = add_target(df)
    return df


def split_and_featurize(df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_STATE):
    """Stratified split, fit the feature reference on TRAIN only, build features for both splits."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=seed
    )
    reference = fit_feature_reference(train_df)
    X_train = build_features(train_df, reference)
    X_test = build_features(test_df, reference)
    y_train = np.array([TIER_TO_CODE[t] for t in train_df[TARGET]])
    y_test = np.array([TIER_TO_CODE[t] for t in test_df[TARGET]])
    return X_train, X_test, y_train, y_test, reference


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """One-hot the categorical features; scale (LogReg) or pass through (trees) the numerics."""
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("num", numeric, NUMERIC_FEATURES),
    ])


def build_pipeline(name: str) -> Pipeline:
    """Return an unfitted Pipeline (preprocessor + estimator) for the named model."""
    name = name.lower()
    if name in ("logreg", "logistic", "logisticregression"):
        return Pipeline([
            ("pre", _make_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=4000, n_jobs=-1, random_state=RANDOM_STATE)),
        ])
    if name in ("rf", "randomforest"):
        return Pipeline([
            ("pre", _make_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=22, min_samples_leaf=4,
                                             n_jobs=-1, random_state=RANDOM_STATE)),
        ])
    if name in ("xgb", "xgboost"):
        return Pipeline([
            ("pre", _make_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(n_estimators=700, max_depth=8, learning_rate=0.05,
                                    subsample=0.9, colsample_bytree=0.8, min_child_weight=3,
                                    reg_lambda=1.0, tree_method="hist", eval_metric="mlogloss",
                                    n_jobs=-1, random_state=RANDOM_STATE)),
        ])
    raise ValueError(f"Unknown model {name!r}; choose 'logreg', 'rf' or 'xgboost'.")


def evaluate(pipeline: Pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Print and return weighted F1 (train+test), the per-class report and confusion matrix."""
    train_f1 = f1_score(y_train, pipeline.predict(X_train), average="weighted")
    y_pred = pipeline.predict(X_test)
    test_f1 = f1_score(y_test, y_pred, average="weighted")
    baseline = f1_score(y_test, np.full_like(y_test, TIER_TO_CODE["fair"]), average="weighted")

    print(f"\nWeighted F1  ->  train: {train_f1:.3f} | test: {test_f1:.3f} "
          f"(majority-class baseline: {baseline:.3f})")
    print("\nPer-class report (test):")
    print(classification_report(y_test, y_pred, target_names=list(TIERS), digits=3))
    return {"train_f1": float(train_f1), "test_f1": float(test_f1), "baseline_f1": float(baseline),
            "confusion_matrix": confusion_matrix(y_test, y_pred), "y_pred": y_pred, "y_test": y_test}


def train(data: str = DEFAULT_DATA, output: str = DEFAULT_OUTPUT,
          model: str = DEFAULT_MODEL, seed: int = RANDOM_STATE) -> dict:
    """Full pipeline: load -> split/featurize -> fit -> evaluate -> save the model artifact."""
    df = load_dataset(data)
    X_train, X_test, y_train, y_test, reference = split_and_featurize(df, seed=seed)
    print(f"Training '{model}' on {len(X_train):,} rows "
          f"({len(X_test):,} test) with {len(FEATURE_COLUMNS)} features...")
    pipeline = build_pipeline(model)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_train, y_train, X_test, y_test)

    # Item catalog lets predict.py resolve an item name -> its category/group/unit/code.
    item_catalog = (df[["item", "item_code", "item_category", "item_group", "unit"]]
                    .drop_duplicates("item_code").reset_index(drop=True))

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "reference": reference,
        "item_catalog": item_catalog,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "classes": list(TIERS),
        "model_name": model,
        "metrics": {k: metrics[k] for k in ("train_f1", "test_f1", "baseline_f1")},
    }
    joblib.dump(artifact, out)
    print(f"Saved model artifact -> {out}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="logreg | rf | xgboost")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    train(args.data, args.output, args.model, args.seed)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
