"""Verify CPU training smoke tests, early stopping rule, and HS evaluation clipping."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cnnhhm.config import TrainingConfig
from cnnhhm.data import RockDataIO, RockDataset
from cnnhhm.elasticity import ElasticityCalculator
from cnnhhm.trainer import CnnTrainer, set_deterministic_seed


def test_early_stopping_ten_epoch_moving_average() -> None:
    decreasing = [1.0 - 0.02 * i for i in range(25)]
    assert not CnnTrainer.should_stop_early(decreasing, window=10)
    assert not CnnTrainer.should_stop_early([1.0] * 19, window=10)

    rising = [0.5] * 10 + [0.6] * 10
    assert CnnTrainer.should_stop_early(rising, window=10)


def test_cpu_one_epoch_smoke_models_1_2_3(tmp_path: Path) -> None:
    set_deterministic_seed(2025)
    rng = np.random.default_rng(7)
    n_samples = 6
    edge = 16
    scans = rng.integers(0, 2, size=(n_samples, 1, edge, edge, edge), dtype=np.int8)
    poros = np.linspace(0.10, 0.25, n_samples)
    k_vals = np.linspace(28.0, 16.0, n_samples)
    g_vals = np.linspace(22.0, 12.0, n_samples)
    y_kg = np.column_stack([k_vals, g_vals])
    y_stiff = ElasticityCalculator.isotropic_stiffness_batch(y_kg)

    for mode_flags, targets in [
        (dict(homogenization=False, hs_bound=False), y_stiff),
        (dict(homogenization=True, hs_bound=False), y_kg),
        (dict(homogenization=False, hs_bound=True), y_kg),
    ]:
        cfg = TrainingConfig(
            rock_type="B1",
            scan_shape=(edge, edge, edge),
            epochs=1,
            batch_size=2,
            train_ratio=0.67,
            early_stop=False,
            model_dir=str(tmp_path / "models"),
            figures_dir=str(tmp_path / "figs"),
            **mode_flags,
        )
        trainer = CnnTrainer(cfg)
        trainer.full_dataset = RockDataset(scans, poros, targets)
        trainer.build_model()
        trainer.prepare_train_test()
        tr_loss, te_loss = trainer.train_model(save_model=True, plot_loss=False)
        assert len(tr_loss) == 1 and len(te_loss) == 1
        assert np.isfinite(tr_loss[0]) and np.isfinite(te_loss[0])

        before = [p.detach().clone() for p in trainer.model.parameters()]
        metrics = trainer.eval_model(save_plots=False)
        after = [p.detach().clone() for p in trainer.model.parameters()]
        for b, a in zip(before, after):
            assert torch.equal(b, a)
        assert "r2_bulk_test" in metrics


def test_hs_clamping_only_in_eval_not_deploy(tmp_path: Path) -> None:
    edge = 16
    cfg = TrainingConfig(
        rock_type="B1",
        scan_shape=(edge, edge, edge),
        batch_size=2,
        hs_bound=True,
        figures_dir=str(tmp_path),
    )
    trainer = CnnTrainer(cfg)
    trainer.build_model()
    with torch.no_grad():
        trainer.model.fc3.weight.zero_()
        trainer.model.fc3.bias.fill_(5.0)

    scans = np.zeros((2, 1, edge, edge, edge), dtype=np.int8)
    poros = np.array([0.20, 0.25], dtype=np.float64)
    dummy = np.zeros((2, 2), dtype=np.float64)
    loader = DataLoader(RockDataset(scans, poros, dummy), batch_size=2, shuffle=False)

    eval_preds, _, _ = trainer._predict_loader(loader, apply_hs_clamp=True)
    _, k_hi, _, g_hi = ElasticityCalculator.hs_bounds_numpy(poros, cfg.phases)
    assert np.allclose(eval_preds[:, 0], k_hi, rtol=1e-5, atol=1e-5)
    assert np.allclose(eval_preds[:, 1], g_hi, rtol=1e-5, atol=1e-5)

    out_dat = trainer.deploy_cnn_stiffness_pred(
        tmp_path / "deploy",
        scans=scans,
        porosities=poros,
        filenames=["Rock_16_1.raw", "Rock_16_2.raw"],
    )
    mod_vals = np.loadtxt(tmp_path / "deploy_hs_bound_moduli.dat")
    assert out_dat.is_file()
    assert np.all(mod_vals[:, 0] > k_hi)
