"""Build the cleaned, labelled food-price dataset from the raw DOSM files.

Writes two artifacts to data/processed/:
  - foodprice_clean.parquet : the full cleaned + labelled dataset (one row per store-item-month)
  - foodprice_sample.csv     : a stratified sample for fast modelling, notebooks and tests

Usage:
    python -m src.make_dataset --raw-dir data/raw --out-dir data/processed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running both as `python -m src.make_dataset` and `python src/make_dataset.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.data_loader import load_clean  # noqa: E402
from src.features import TARGET, add_target  # noqa: E402

DEFAULT_SAMPLE_SIZE = 25_000
RANDOM_STATE = 42

# Columns persisted to the processed dataset (context + reference + label).
OUTPUT_COLUMNS = [
    "month", "item_code", "item", "item_group", "item_category", "unit",
    "premise_code", "premise", "premise_type", "state", "district",
    "n_obs", "price", "item_national_median", "price_vs_item_median", TARGET,
]


def build(raw_dir: str, out_dir: str, sample_size: int = DEFAULT_SAMPLE_SIZE,
          seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Produce the labelled dataset + stratified sample and write them to out_dir."""
    labelled = add_target(load_clean(raw_dir))[OUTPUT_COLUMNS]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labelled.to_parquet(out / "foodprice_clean.parquet", index=False)

    if sample_size < len(labelled):
        sample, _ = train_test_split(
            labelled, train_size=sample_size, stratify=labelled[TARGET], random_state=seed
        )
        sample = sample.sort_index()
    else:
        sample = labelled
    sample.to_csv(out / "foodprice_sample.csv", index=False)

    _print_summary(labelled, sample, out)
    return labelled


def _print_summary(labelled: pd.DataFrame, sample: pd.DataFrame, out: Path) -> None:
    """Print a short provenance/quality summary to stdout."""
    print("=" * 60)
    print("MakanPredict — processed dataset built")
    print("=" * 60)
    print(f"Full dataset : {len(labelled):,} rows  -> {out / 'foodprice_clean.parquet'}")
    print(f"Model sample : {len(sample):,} rows  -> {out / 'foodprice_sample.csv'}")
    print(f"Items        : {labelled['item_code'].nunique()}")
    print(f"Premises     : {labelled['premise_code'].nunique()}")
    print(f"States       : {labelled['state'].nunique()}")
    print(f"Months       : {sorted(labelled['month'].unique())}")
    print("\nTier distribution (full):")
    counts = labelled[TARGET].value_counts()
    pct = labelled[TARGET].value_counts(normalize=True)
    for tier in ("budget", "fair", "premium"):
        print(f"  {tier:8s}: {counts.get(tier, 0):>8,}  ({pct.get(tier, 0) * 100:5.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    build(args.raw_dir, args.out_dir, args.sample_size, args.seed)


if __name__ == "__main__":
    main()
