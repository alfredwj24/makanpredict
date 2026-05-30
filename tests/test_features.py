"""Unit tests for target labelling and feature engineering (src/features.py)."""
import pandas as pd

from src.features import (
    HIGH_RATIO, LOW_RATIO, TARGET, FEATURE_COLUMNS,
    add_target, assign_tier, build_features, fit_feature_reference,
)


def _toy_df() -> pd.DataFrame:
    """Two items: item 1 national median = 10, item 2 national median = 4."""
    return pd.DataFrame({
        "item_code": [1, 1, 1, 2, 2, 2],
        "item": ["A"] * 3 + ["B"] * 3,
        "item_category": ["rice"] * 3 + ["egg"] * 3,
        "item_group": ["g1"] * 6,
        "unit": ["kg"] * 6,
        "premise_type": ["Hypermarket", "Pasar Basah", "Pasar Mini"] * 2,
        "state": ["Kedah", "Sabah", "Selangor"] * 2,
        "district": ["d1", "d2", "d3"] * 2,
        "price": [8.0, 10.0, 12.0, 3.0, 4.0, 5.0],
    })


def test_assign_tier_thresholds():
    assert assign_tier(0.50) == "budget"
    assert assign_tier(LOW_RATIO - 0.01) == "budget"
    assert assign_tier(LOW_RATIO) == "fair"        # 0.90 boundary is inclusive in 'fair'
    assert assign_tier(1.00) == "fair"
    assert assign_tier(HIGH_RATIO) == "fair"        # 1.10 boundary is inclusive in 'fair'
    assert assign_tier(HIGH_RATIO + 0.01) == "premium"


def test_add_target_labels_relative_to_item_median():
    df = add_target(_toy_df())
    assert TARGET in df.columns
    # item 1: prices 8/10/12 vs median 10 -> 0.8 / 1.0 / 1.2
    a = df[df["item_code"] == 1].sort_values("price")[TARGET].tolist()
    assert a == ["budget", "fair", "premium"]
    # item 2: prices 3/4/5 vs median 4 -> 0.75 / 1.0 / 1.25
    b = df[df["item_code"] == 2].sort_values("price")[TARGET].tolist()
    assert b == ["budget", "fair", "premium"]


def test_build_features_schema_and_no_leakage():
    df = add_target(_toy_df())
    reference = fit_feature_reference(df)
    X = build_features(df, reference)
    assert list(X.columns) == FEATURE_COLUMNS
    assert X.isna().sum().sum() == 0
    # the raw price and the label-defining ratio must never become features
    for leaky in ("price", "price_vs_item_median", "item_national_median"):
        assert leaky not in X.columns


def test_build_features_handles_unseen_values():
    reference = fit_feature_reference(add_target(_toy_df()))
    unseen = pd.DataFrame([{
        "item_code": -99, "item_category": "???", "item_group": "???",
        "unit": "???", "premise_type": "???", "state": "Atlantis", "district": "???",
    }])
    X = build_features(unseen, reference)
    assert len(X) == 1
    assert X.isna().sum().sum() == 0  # every unknown falls back to a global average


def test_feature_reference_has_expected_keys():
    reference = fit_feature_reference(add_target(_toy_df()))
    for key in ("global_ratio", "item_median_price", "item_price_dispersion",
                "premise_type_price_level", "state_price_level", "district_price_level"):
        assert key in reference
