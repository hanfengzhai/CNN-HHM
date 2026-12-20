"""Verify shipped evaluation arrays, manuscript tables, plotting rebuild, and asset CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cnnhhm.assets import AssetUnpacker
from cnnhhm.config import MODEL_KEYS
from cnnhhm.plotting import ManuscriptPlotter

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fig_b1_loss_arrays_and_rebuild(tmp_path: Path) -> None:
    fig_b1 = REPO_ROOT / "fig_B1"
    for key in MODEL_KEYS:
        arr = np.load(fig_b1 / f"loss_{key}.npy", allow_pickle=True)
        assert arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 20
        assert np.all(np.isfinite(arr))

    plotter = ManuscriptPlotter(figures_dir=tmp_path)
    out = plotter.plot_loss_summary_b1(fig_b1, out_path=tmp_path / "loss_summary_B1.png")
    assert out.is_file() and out.stat().st_size > 10000


def test_subcube_scatter_npz_schema_and_rebuild(tmp_path: Path) -> None:
    fig_dir = REPO_ROOT / "figures"
    required_keys = {
        "bulk_truth", "bulk_pred", "shear_truth", "shear_pred",
        "bulk_hs_lower_x", "bulk_hs_lower_y", "bulk_hs_upper_x", "bulk_hs_upper_y",
        "shear_hs_lower_x", "shear_hs_lower_y", "shear_hs_upper_x", "shear_hs_upper_y",
    }
    for key in MODEL_KEYS:
        data = np.load(fig_dir / f"cnn_moduli_scatter_{key}.npz")
        assert required_keys.issubset(set(data.keys()))
        assert data["bulk_truth"].shape == data["bulk_pred"].shape

    plotter = ManuscriptPlotter(figures_dir=tmp_path)
    out = plotter.plot_subcube_moduli_comparison(fig_dir, out_path=tmp_path / "parity.png")
    assert out.is_file() and out.stat().st_size > 10000


def test_cross_rock_metrics_match_manuscript_tables(tmp_path: Path) -> None:
    plotter = ManuscriptPlotter(figures_dir=tmp_path)
    metrics = plotter.compute_cross_rock_metrics(result_dir=REPO_ROOT / "data")

    # Exact spot-checks against Tables B.2 and B.4 (300^3)
    assert round(metrics[300]["B1"]["stiffness"]["r2_k"], 3) == 0.966
    assert round(metrics[300]["B1"]["moduli"]["r2_k"], 3) == 0.988
    assert round(metrics[300]["B1"]["hs_bound"]["r2_k"], 3) == 0.993
    assert round(metrics[300]["B1"]["benchmark_hs_bound"]["r2_k"], 3) == 0.957

    assert round(metrics[300]["B2"]["moduli"]["r2_k"], 3) == 0.997
    assert round(metrics[300]["CG"]["stiffness"]["r2_k"], 3) == 0.934
    assert round(metrics[300]["CG"]["benchmark_hs_bound"]["rmse_k"], 2) == 0.48
    assert round(metrics[300]["FB2"]["stiffness"]["r2_k"], 3) == 0.998

    out_grid = plotter.plot_hhm_parity_grid("B1", 300, result_dir=REPO_ROOT / "data", out_path=tmp_path / "hhm_b1_300.png")
    out_bar = plotter.plot_cross_rock_rmse(result_dir=REPO_ROOT / "data", out_path=tmp_path / "rmse_summary.png")
    assert out_grid.is_file() and out_grid.stat().st_size > 10000
    assert out_bar.is_file() and out_bar.stat().st_size > 10000


def test_asset_unpacker_keys() -> None:
    unpacker = AssetUnpacker(REPO_ROOT)
    keys = [row[0] for row in unpacker.list_status()]
    assert "models" in keys
    assert "figures" in keys
    assert "size75_B1" in keys
    assert unpacker.resolve_keys(["size75"], ["B1", "CG"]) == ["size75_B1", "size75_CG"]
