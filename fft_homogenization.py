#!/usr/bin/env python3
"""Coarse-scale FFT linear-elasticity homogenization of tabulated subcube stiffness fields."""
from __future__ import annotations

import argparse
from pathlib import Path

from cnnhhm.homogenize import compute_homogenized_stiffness


def parse_args() -> argparse.Namespace:
    """Parse FFT homogenization CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a voxel stiffness .dat file (overrides -m/-S/-s/-o lookup under data/)",
    )
    parser.add_argument("--output", type=str, default=None, help="Output file for homogenized stiffness")
    parser.add_argument("-r", "--rock", type=str, default="B1", help="Rock label")
    parser.add_argument("-m", "--method", type=str, default="OT", help="Stiffness table tag under data/")
    parser.add_argument("-S", "--size_big", type=int, default=800, help="Coarse volume edge length")
    parser.add_argument("-s", "--size_small", type=int, default=100, help="Subcube edge length")
    parser.add_argument("-p", "--padding", type=int, default=0, help="Subcube padding (0 in manuscript)")
    parser.add_argument("-o", "--filling", type=str, default="dry", help="Pore filling label")
    parser.add_argument(
        "--mat_type",
        type=str,
        default="anisotropic",
        choices=["anisotropic", "isotropic"],
    )
    parser.add_argument(
        "-a",
        "--avg_scheme",
        type=str,
        default="Hill",
        choices=["Hill", "Voigt", "Reuss"],
    )
    return parser.parse_args()


def run_cli() -> None:
    """Solve coarse-scale FFT homogenization and print effective bulk and shear moduli."""
    args = parse_args()
    if args.input:
        in_path = Path(args.input)
        out_path = Path(args.output) if args.output else in_path.with_suffix(".homog.dat")
    else:
        in_path = Path("data") / f"stiffness_{args.method}_{args.size_big}_{args.size_small}_{args.filling}.dat"
        out_dir = Path("results_hhm") / f"results_{args.size_big}_{args.size_small}"
        out_path = (
            Path(args.output)
            if args.output
            else out_dir / f"stiffness_{args.method}_{args.size_big}_{args.size_small}_{args.mat_type}_{args.filling}.dat"
        )

    bulk, shear = compute_homogenized_stiffness(
        in_path,
        out_path,
        mat_type=args.mat_type,
        avg_scheme=args.avg_scheme,
        return_moduli=True,
    )
    print(f"Homogenized ({args.mat_type}, {args.avg_scheme}) -> K = {bulk:.4f} GPa, G = {shear:.4f} GPa")
    print(f"Saved result to {out_path}")


if __name__ == "__main__":
    run_cli()
