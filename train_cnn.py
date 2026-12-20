#!/usr/bin/env python3
"""Train or evaluate a 3D CNN surrogate on 75^3 digital-rock subcubes."""
from __future__ import annotations

import argparse
from pathlib import Path

from cnnhhm.config import PhaseProperties, ROCK_TYPES, TrainingConfig
from cnnhhm.trainer import CnnTrainer, set_deterministic_seed


def parse_args() -> argparse.Namespace:
    """Parse training hyperparameters matching manuscript defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rock_type", type=str, default="B1", choices=list(ROCK_TYPES))
    parser.add_argument("--scan_dir", type=str, default=None, help="Directory of .raw subcubes (default: size75/<rock>/images)")
    parser.add_argument("--dat_file", type=str, default=None, help="DNS stiffness table (default: size75/<rock>/stiffness.dat)")
    parser.add_argument("--scan_shape", type=int, nargs=3, default=[75, 75, 75])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--stop_option", type=str, default="test", choices=["test", "train"])
    parser.add_argument("-loss_avg_step", "--loss_avg_step", type=int, default=10)
    parser.add_argument("--early_stop", action="store_true", default=True)
    parser.add_argument("--no_early_stop", dest="early_stop", action="store_false")
    parser.add_argument("--homogenization", action="store_true", help="Model 2: direct (K, G) targets")
    parser.add_argument("--hs_bound", action="store_true", help="Model 3: Hashin-Shtrikman normalized targets")
    parser.add_argument("--benchmark_model", action="store_true", help="Benchmark 1 architecture (use with --hs_bound)")
    parser.add_argument("--E1", type=float, default=PhaseProperties.pore_E)
    parser.add_argument("--nu1", type=float, default=PhaseProperties.pore_nu)
    parser.add_argument("--E2", type=float, default=PhaseProperties.mineral_E)
    parser.add_argument("--nu2", type=float, default=PhaseProperties.mineral_nu)
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--model_name", type=str, default="cnn3d_rock")
    parser.add_argument("--figures_dir", type=str, default="figures")
    parser.add_argument("--key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--no_train", action="store_true", help="Load saved weights and evaluate only")
    parser.add_argument("--deploy_prefix", type=str, default=None, help="Optional output prefix for predicted stiffness .dat")
    return parser.parse_args()


def run_cli() -> None:
    """Execute training or evaluation from command-line arguments."""
    args = parse_args()
    set_deterministic_seed(args.seed)
    config = TrainingConfig(
        rock_type=args.rock_type,
        scan_dir=args.scan_dir,
        dat_file=args.dat_file,
        scan_shape=tuple(args.scan_shape),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_ratio=args.train_ratio,
        early_stop=args.early_stop,
        stop_option=args.stop_option,
        loss_avg_step=args.loss_avg_step,
        homogenization=args.homogenization,
        hs_bound=args.hs_bound,
        benchmark_model=args.benchmark_model,
        phases=PhaseProperties(
            pore_E=args.E1,
            pore_nu=args.nu1,
            mineral_E=args.E2,
            mineral_nu=args.nu2,
        ),
        model_dir=args.model_dir,
        model_name=args.model_name,
        figures_dir=str(Path(args.figures_dir).resolve()),
        key=args.key,
        seed=args.seed,
    )
    trainer = CnnTrainer(config)
    trainer.load_data()
    if args.no_train:
        trainer.load_checkpoint()
    trainer.prepare_train_test()
    if not args.no_train:
        trainer.train_model(save_model=True, plot_loss=True)
    trainer.eval_model(save_plots=True)
    trainer.plot_pred(save_moduli=True)
    if args.deploy_prefix:
        trainer.deploy_cnn_stiffness_pred(args.deploy_prefix)


if __name__ == "__main__":
    run_cli()
