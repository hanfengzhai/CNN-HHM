"""Verify coarse-scale FFT homogenizer accuracy (SciPy >=1.12 safe) and stiffness .dat I/O."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cnnhhm.data import RockDataIO
from cnnhhm.elasticity import ElasticityCalculator
from cnnhhm.homogenize import FftHomogenizer, compute_homogenized_stiffness


def test_fft_homogenizer_homogeneous_exactness_iso_and_aniso() -> None:
    c_iso = ElasticityCalculator.isotropic_stiffness_matrix(24.0, 18.0)
    grid = np.repeat(c_iso[np.newaxis, ...], 64, axis=0)

    solver_aniso = FftHomogenizer(stiffness_set=grid)
    c_eff_aniso = solver_aniso.solve_elasticity(mat_type="anisotropic")
    assert np.allclose(c_eff_aniso, c_iso, atol=1e-10)

    solver_iso = FftHomogenizer(stiffness_set=grid)
    c_eff_iso = solver_iso.solve_elasticity(mat_type="isotropic")
    assert np.allclose(c_eff_iso, c_iso, atol=1e-10)


def test_fft_homogenizer_heterogeneous_bounds() -> None:
    c_soft = ElasticityCalculator.isotropic_stiffness_matrix(10.0, 6.0)
    c_stiff = ElasticityCalculator.isotropic_stiffness_matrix(30.0, 22.0)
    grid = np.array([c_soft if (i % 2 == 0) else c_stiff for i in range(64)], dtype=np.float64)

    solver = FftHomogenizer(stiffness_set=grid)
    c_eff = solver.solve_elasticity(mat_type="isotropic")
    k_eff, g_eff = ElasticityCalculator.effective_moduli(c_eff, avg_scheme="Hill")
    assert 10.0 < k_eff < 30.0
    assert 6.0 < g_eff < 22.0


def test_stiffness_dat_roundtrip_reorder_and_split(tmp_path: Path) -> None:
    c1 = ElasticityCalculator.isotropic_stiffness_matrix(15.0, 10.0)
    c2 = ElasticityCalculator.isotropic_stiffness_matrix(25.0, 18.0)
    arr = np.vstack([c2.reshape(1, 36), c1.reshape(1, 36)])

    dat_path = tmp_path / "stiffness.dat"
    RockDataIO.write_stiffness_dat(
        arr,
        dat_path,
        filenames=["Rock_75_2.raw", "Rock_75_1.raw"],
        porosities=[(0.12, 0.12), (0.20, 0.20)],
    )
    ordered = RockDataIO.read_ordered_stiffness_blocks(dat_path)
    assert list(ordered.keys()) == [1, 2]
    assert np.allclose(ordered[1]["stiffness_matrix"], c1, atol=1e-4)

    reordered_path = tmp_path / "reordered.dat"
    RockDataIO.write_ordered_stiffness_blocks(ordered, reordered_path)
    chunks = RockDataIO.split_stiffness_file(reordered_path, tmp_path / "chunks", chunk_size=1, target_size=75)
    assert len(chunks) == 2

    k_out, g_out = compute_homogenized_stiffness(
        chunks[0],
        tmp_path / "homog_1.dat",
        mat_type="anisotropic",
        avg_scheme="Hill",
        return_moduli=True,
    )
    assert abs(k_out - 15.0) < 1e-3
    assert abs(g_out - 10.0) < 1e-3
