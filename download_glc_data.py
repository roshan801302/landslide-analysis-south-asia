#!/usr/bin/env python3
"""
Download or verify the NASA Global Landslide Catalog (GLC) Export CSV.

Source listing:
  https://catalog.data.gov/dataset/global-landslide-catalog-export
"""

import argparse
import hashlib
from pathlib import Path
import urllib.request

DATA_GOV_URL = "https://catalog.data.gov/dataset/global-landslide-catalog-export"
NASA_PORTAL_CSV_URL = "https://data.nasa.gov/api/views/dd9e-wu2v/rows.csv?accessType=DOWNLOAD"
DEFAULT_FILENAME = "Global_Landslide_Catalog_Export_rows.csv"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or verify the NASA GLC CSV export.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / DEFAULT_FILENAME,
        help="Destination path for the CSV export.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists locally.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        print(f"Found existing dataset at: {args.output}")
        print(f"Size: {args.output.stat().st_size:,} bytes")
        print(f"SHA-256: {sha256_file(args.output)}")
        return

    print(f"Downloading NASA Global Landslide Catalog Export from:\n  {NASA_PORTAL_CSV_URL}")
    print(f"Dataset catalog page: {DATA_GOV_URL}")
    urllib.request.urlretrieve(NASA_PORTAL_CSV_URL, args.output)
    print(f"Saved to {args.output} ({args.output.stat().st_size:,} bytes)")
    print(f"SHA-256: {sha256_file(args.output)}")


if __name__ == "__main__":
    main()
