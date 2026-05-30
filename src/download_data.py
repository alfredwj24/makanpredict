"""Download the raw DOSM PriceCatcher files into data/raw/.

The raw data is git-ignored, so this script makes the dataset reproducible.
Source: https://open.dosm.gov.my/data-catalogue/pricecatcher (CC BY 4.0).

Usage:
    python -m src.download_data --months 2026-05
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE_URL = "https://storage.data.gov.my/pricecatcher"
LOOKUP_FILES = ["lookup_item.csv", "lookup_premise.csv"]
DEFAULT_MONTHS = ["2026-05"]


def _download(url: str, dest: Path) -> None:
    """Fetch a single URL to a local path."""
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    """Download lookup tables and the requested monthly transaction files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=DEFAULT_MONTHS,
                        help="YYYY-MM months of PriceCatcher data to fetch")
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename in LOOKUP_FILES:
        _download(f"{BASE_URL}/{filename}", raw_dir / filename)
    for month in args.months:
        filename = f"pricecatcher_{month}.parquet"
        _download(f"{BASE_URL}/{filename}", raw_dir / filename)

    print(f"Done. Raw files saved to {raw_dir}/")


if __name__ == "__main__":
    main()
