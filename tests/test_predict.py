"""Tests for the single-item prediction interface (src/predict.py).

A small model is trained once (module-scoped fixture) from the committed sample CSV, so the
tests are self-contained on a fresh clone where the .pkl is git-ignored.
"""
from pathlib import Path

import pytest

from src.features import TIERS
from src.predict import predict_price_tier

ROOT = Path(__file__).resolve().parents[1]
PRICEY = {"item": "AYAM BERSIH - STANDARD", "premise_type": "Pasar Basah", "state": "Sabah"}
CHEAP = {"item": "AYAM BERSIH - STANDARD", "premise_type": "Hypermarket", "state": "Kedah"}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory) -> str:
    """Train a model from the sample CSV to a temp path for the prediction tests."""
    from src.train import train
    out = tmp_path_factory.mktemp("model") / "test_model.pkl"
    train(data=str(ROOT / "data" / "processed" / "foodprice_sample.csv"),
          output=str(out), model="xgboost")
    return str(out)


def test_output_shape_and_consistency(model_path):
    result = predict_price_tier(PRICEY, model_path=model_path)
    assert set(result) == {"prediction", "confidence", "probabilities"}
    assert result["prediction"] in TIERS
    assert set(result["probabilities"]) == set(TIERS)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
    assert result["confidence"] == max(result["probabilities"].values())


def test_accepts_item_category_instead_of_item(model_path):
    result = predict_price_tier(
        {"item_category": "BERAS", "premise_type": "Pasar Mini", "state": "W.P. Kuala Lumpur"},
        model_path=model_path,
    )
    assert result["prediction"] in TIERS


def test_missing_premise_type_raises(model_path):
    with pytest.raises(ValueError, match="premise_type"):
        predict_price_tier({"item": "X", "state": "Sabah"}, model_path=model_path)


def test_missing_item_and_category_raises(model_path):
    with pytest.raises(ValueError, match="item"):
        predict_price_tier({"premise_type": "Pasar Basah", "state": "Sabah"}, model_path=model_path)


def test_context_shifts_prediction(model_path):
    """Same item is likelier 'premium' at a Sabah wet market than a Kedah hypermarket."""
    pricey = predict_price_tier(PRICEY, model_path=model_path)
    cheap = predict_price_tier(CHEAP, model_path=model_path)
    assert pricey["probabilities"]["premium"] > cheap["probabilities"]["premium"]
