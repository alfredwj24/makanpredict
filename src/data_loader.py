"""Load, validate, join and filter raw DOSM PriceCatcher data into a clean food-price table.

The raw monthly PriceCatcher files contain only grocery prices (DOSM does not publish
prepared-dish prices in the open data). This loader keeps the edible item groups, joins the
item and premise lookup tables, and collapses the daily observations into one monthly price
per store-item — the unit of prediction for MakanPredict.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# --- Raw filenames staged in data/raw/ ---
ITEM_LOOKUP_FILE = "lookup_item.csv"
PREMISE_LOOKUP_FILE = "lookup_premise.csv"
TRANSACTION_GLOB = "pricecatcher_*.parquet"

# Only edible item groups are kept (PriceCatcher also tracks hygiene/household products).
FOOD_GROUPS = (
    "BARANGAN SEGAR",          # fresh goods (vegetables, meat, fish, eggs, fruit)
    "BARANGAN BERBUNGKUS",     # packaged goods
    "BARANGAN KERING",         # dry goods (rice, flour, sugar, cooking oil)
    "MINUMAN",                 # beverages (packaged)
    "SUSU DAN BARANGAN BAYI",  # milk & baby products
)

# Attribute columns pulled from each lookup table.
ITEM_ATTRS = ["item_code", "item", "unit", "item_group", "item_category"]
PREMISE_ATTRS = ["premise_code", "premise", "premise_type", "state", "district"]

# Text columns needing whitespace normalisation (raw data has stray spaces, e.g. "Pasar Basah ").
_TEXT_COLUMNS = ["item", "unit", "item_group", "item_category",
                 "premise", "premise_type", "state", "district"]

# Context that must be present for a row to be usable.
_REQUIRED_CONTEXT = ["premise_type", "state", "item_category"]


def load_lookups(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (item_lookup, premise_lookup) DataFrames from the raw directory."""
    raw = Path(raw_dir)
    item = pd.read_csv(raw / ITEM_LOOKUP_FILE)
    premise = pd.read_csv(raw / PREMISE_LOOKUP_FILE)
    return item, premise


def load_transactions(raw_dir: str | Path) -> pd.DataFrame:
    """Concatenate all monthly PriceCatcher parquet files found in the raw directory."""
    raw = Path(raw_dir)
    files = sorted(raw.glob(TRANSACTION_GLOB))
    if not files:
        raise FileNotFoundError(
            f"No transaction files matching {TRANSACTION_GLOB!r} in {raw}. "
            "Run `python -m src.download_data` first."
        )
    tx = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    tx["date"] = pd.to_datetime(tx["date"])
    tx["month"] = tx["date"].dt.to_period("M").astype(str)
    return tx


def load_clean(raw_dir: str | Path) -> pd.DataFrame:
    """Load raw PriceCatcher data and return a clean, food-only monthly store-item price table.

    Returns one row per (month, premise, item) with the mean recorded price for that month
    and the joined item/premise attributes.
    """
    item, premise = load_lookups(raw_dir)
    tx = load_transactions(raw_dir)

    # Keep only edible items (filter before the join for speed).
    food_codes = item.loc[item["item_group"].isin(FOOD_GROUPS), "item_code"].unique()
    tx = tx[tx["item_code"].isin(food_codes)]
    tx = tx[(tx["price"] > 0) & tx["price"].notna()]

    # Collapse daily observations to one monthly price per store-item.
    monthly = (
        tx.groupby(["month", "premise_code", "item_code"], as_index=False)
        .agg(price=("price", "mean"), n_obs=("price", "size"))
    )

    # Attach item and premise attributes.
    monthly = monthly.merge(item[ITEM_ATTRS], on="item_code", how="left")
    monthly = monthly.merge(premise[PREMISE_ATTRS], on="premise_code", how="left")

    # Normalise text and drop rows missing essential context.
    for col in _TEXT_COLUMNS:
        monthly[col] = monthly[col].astype("string").str.strip()
    monthly = monthly.dropna(subset=_REQUIRED_CONTEXT)

    monthly["price"] = monthly["price"].round(2)
    return monthly.reset_index(drop=True)
