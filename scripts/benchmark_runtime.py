#!/usr/bin/env python3
"""Benchmark CNN-HHM wall-clock runtime (t_tot = t_CNN + t_prep + t_HHM) for one large rock crop."""
from __future__ import annotations

import argparse

from cnnhhm.config import ROCK_TYPES
from cnnhhm.evaluation import RuntimeBenchmarker


def parse_args() -> argparse.Namespace:
    """Parse runtime benchmark CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rock_type", type=str, default="B1", choices=list(ROCK_TYPES))
    parser.add_argument("--largecube_size", type=int, default=300, choices=[300, 600])
    parser.add_argument("--scan_shape", type=int, nargs=3, default=[75, 75, 75])
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--scan_dir", type=str, default=None)
    parser.add_argument("--dat_file", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--keep_temp", action="store_true")
    return parser.parse_args()


def run_cli() -> None:
    """Execute runtime benchmark and print Markdown summary table."""
    args = parse_args()
    bench = RuntimeBenchmarker(
        rock_type=args.rock_type,
        largecube_size=args.largecube_size,
        scan_shape=tuple(args.scan_shape),
        model_dir=args.model_dir,
        scan_dir=args.scan_dir,
        dat_file=args.dat_file,
        batch_size=args.batch_size,
    )
    rows = bench.run(keep_temp=args.keep_temp)
    print("| Approach | t_CNN [s] | t_prep [s] | t_HHM [s] | t_tot [s] |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for item in rows.values():
        print(
            f"| {item['label']} | {item['t_cnn']:.3e} | {item['t_prep']:.3e} | "
            f"{item['t_hhm']:.3e} | {item['t_tot']:.3e} |"
        )


if __name__ == "__main__":
    run_cli()
