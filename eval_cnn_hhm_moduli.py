#!/usr/bin/env python3
"""Evaluate CNN-HHM effective elastic moduli on 300^3 or 600^3 rock crops."""
from __future__ import annotations

import argparse

from cnnhhm.config import EvalConfig, PhaseProperties, ROCK_TYPES
from cnnhhm.data import RockDataIO
from cnnhhm.evaluation import HhmEvaluator

split_stiffness_file = RockDataIO.split_stiffness_file
homogenize_fullcube_stiffness = HhmEvaluator.homogenize_crop


def parse_args() -> argparse.Namespace:
    """Parse CNN-HHM evaluation CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rock_type", type=str, default="B1", choices=list(ROCK_TYPES))
    parser.add_argument("--largecube_size", type=int, default=300, choices=[300, 600])
    parser.add_argument("--fullrock_size", type=int, default=900, choices=[900, 1200])
    parser.add_argument("--scan_shape", type=int, nargs=3, default=[75, 75, 75])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--homogenization", action="store_true", help="Evaluate Model 2: direct (K, G)")
    parser.add_argument("--hs_bound", action="store_true", help="Evaluate Model 3: HS-normalized")
    parser.add_argument("--benchmark_model", action="store_true", help="Evaluate Benchmark 1 (use with --hs_bound)")
    parser.add_argument(
        "--mat_type",
        type=str,
        default="auto",
        choices=["auto", "anisotropic", "isotropic"],
        help="Coarse HHM voxel symmetry ('auto' uses anisotropic for Model 1 and isotropic otherwise)",
    )
    parser.add_argument("--avg_scheme", type=str, default="Hill", choices=["Hill", "Voigt", "Reuss"])
    parser.add_argument("--E1", type=float, default=PhaseProperties.pore_E)
    parser.add_argument("--nu1", type=float, default=PhaseProperties.pore_nu)
    parser.add_argument("--E2", type=float, default=PhaseProperties.mineral_E)
    parser.add_argument("--nu2", type=float, default=PhaseProperties.mineral_nu)
    parser.add_argument("--scan_dir", type=str, default=None)
    parser.add_argument("--dat_file", type=str, default=None)
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--model_name", type=str, default="cnn3d_rock")
    parser.add_argument("--med_stiff_dir", type=str, default="data_hhm")
    parser.add_argument("--result_dir", type=str, default="data")
    parser.add_argument("--figures_dir", type=str, default="figures")
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def run_cli() -> None:
    """Run large-volume CNN-HHM evaluation from command-line arguments."""
    args = parse_args()
    config = EvalConfig(
        rock_type=args.rock_type,
        largecube_size=args.largecube_size,
        fullrock_size=args.fullrock_size,
        scan_shape=tuple(args.scan_shape),
        batch_size=args.batch_size,
        homogenization=args.homogenization,
        hs_bound=args.hs_bound,
        benchmark_model=args.benchmark_model,
        mat_type=args.mat_type,
        avg_scheme=args.avg_scheme,
        phases=PhaseProperties(
            pore_E=args.E1,
            pore_nu=args.nu1,
            mineral_E=args.E2,
            mineral_nu=args.nu2,
        ),
        scan_dir=args.scan_dir,
        dat_file=args.dat_file,
        model_dir=args.model_dir,
        model_name=args.model_name,
        med_stiff_dir=args.med_stiff_dir,
        result_dir=args.result_dir,
        figures_dir=args.figures_dir,
        seed=args.seed,
    )
    HhmEvaluator(config).run()


if __name__ == "__main__":
    run_cli()
