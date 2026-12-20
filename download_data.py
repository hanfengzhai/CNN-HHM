#!/usr/bin/env python3
"""Assemble and unpack CNN-HHM assets shipped in anonymous_assets/."""
from __future__ import annotations

import argparse
from pathlib import Path

from cnnhhm.assets import AssetUnpacker
from cnnhhm.config import ROCK_TYPES


def run_cli() -> None:
    """Parse CLI arguments and unpack requested archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        nargs="+",
        default=["models"],
        help="models | figures | size75 | all | size75_B1 | ...",
    )
    parser.add_argument(
        "--rocks",
        nargs="+",
        default=list(ROCK_TYPES),
        help="Rocks to unpack when --assets includes size75 or all",
    )
    parser.add_argument("--list", action="store_true", help="List available asset keys")
    args = parser.parse_args()

    unpacker = AssetUnpacker(Path(__file__).resolve().parent)
    if args.list:
        for key, stem, status in unpacker.list_status():
            print(f"{key:12s}  {stem:28s}  {status}")
        return

    if not unpacker.asset_dir.is_dir():
        raise SystemExit(f"Missing {unpacker.asset_dir}. Full repository clone required.")

    for key in unpacker.resolve_keys(args.assets, args.rocks):
        unpacker.unpack(key)


if __name__ == "__main__":
    run_cli()
