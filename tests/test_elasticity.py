"""Verify Table 1 constants and Equations (2), (3), (4), and (A1)."""
from __future__ import annotations

import numpy as np
import torch

from cnnhhm.config import DEFAULT_PHASE_PROPERTIES
from cnnhhm.elasticity import ElasticityCalculator


def test_table1_phase_constants_and_isotropic_roundtrip() -> None:
    phases = DEFAULT_PHASE_PROPERTIES
    assert abs(phases.mineral_E - 95.29411764705883) < 1e-12
    assert abs(phases.mineral_nu - 0.058823529411764705) < 1e-12
    assert abs(phases.pore_E - 2.903225806452e-04) < 1e-15
    assert abs(phases.pore_nu - 0.4516129032258) < 1e-12

    k_m, g_m = phases.mineral_kg()
    c_iso = ElasticityCalculator.isotropic_stiffness_matrix(k_m, g_m)
    (k_v, g_v), (k_r, g_r), (k_h, g_h) = ElasticityCalculator.voigt_reuss_hill(c_iso)
    assert abs(k_v - k_m) < 1e-12
    assert abs(k_r - k_m) < 1e-12
    assert abs(k_h - k_m) < 1e-12
    assert abs(g_v - g_m) < 1e-12
    assert abs(g_r - g_m) < 1e-12
    assert abs(g_h - g_m) < 1e-12


def test_voigt_reuss_hill_ordering_for_anisotropic_crystal() -> None:
    c_cubic = np.array(
        [
            [168.0, 121.0, 121.0, 0.0, 0.0, 0.0],
            [121.0, 168.0, 121.0, 0.0, 0.0, 0.0],
            [121.0, 121.0, 168.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 75.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 75.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 75.0],
        ],
        dtype=np.float64,
    )
    (k_v, g_v), (k_r, g_r), (k_h, g_h) = ElasticityCalculator.voigt_reuss_hill(c_cubic)
    assert abs(k_v - k_r) < 1e-12
    assert g_v > g_h > g_r
    assert abs(g_h - 0.5 * (g_v + g_r)) < 1e-12


def test_hashin_shtrikman_limits_and_torch_parity() -> None:
    phases = DEFAULT_PHASE_PROPERTIES
    k_p, g_p = phases.pore_kg()
    k_m, g_m = phases.mineral_kg()

    phi = np.array([0.0, 0.1651, 0.2220, 1.0], dtype=np.float64)
    k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_numpy(phi, phases)

    # phi = 0 -> mineral; phi = 1 -> pore
    assert abs(k_lo[0] - k_m) < 1e-11 and abs(k_hi[0] - k_m) < 1e-11
    assert abs(g_lo[0] - g_m) < 1e-11 and abs(g_hi[0] - g_m) < 1e-11
    assert abs(k_lo[-1] - k_p) < 1e-11 and abs(k_hi[-1] - k_p) < 1e-11
    assert abs(g_lo[-1] - g_p) < 1e-11 and abs(g_hi[-1] - g_p) < 1e-11
    assert np.all(k_hi[1:-1] > k_lo[1:-1])
    assert np.all(g_hi[1:-1] > g_lo[1:-1])

    # Round-trip normalized factors Eq. (4)
    k_mid = 0.5 * (k_lo[1:-1] + k_hi[1:-1])
    g_mid = 0.25 * g_lo[1:-1] + 0.75 * g_hi[1:-1]
    fk, fg = ElasticityCalculator.hs_factors_from_moduli(k_mid, g_mid, phi[1:-1], phases)
    assert np.allclose(fk, 0.5, atol=1e-12)
    assert np.allclose(fg, 0.75, atol=1e-12)
    k_rec, g_rec = ElasticityCalculator.moduli_from_hs_factors(fk, fg, phi[1:-1], phases)
    assert np.allclose(k_rec, k_mid, atol=1e-12)
    assert np.allclose(g_rec, g_mid, atol=1e-12)

    # NumPy vs PyTorch HS parity
    phi_t = torch.tensor(phi, dtype=torch.float64)
    tk_lo, tk_hi, tg_lo, tg_hi = ElasticityCalculator.hs_bounds_torch(phi_t, phases)
    assert np.allclose(tk_lo.squeeze(1).numpy(), k_lo, atol=1e-12)
    assert np.allclose(tk_hi.squeeze(1).numpy(), k_hi, atol=1e-12)
    assert np.allclose(tg_lo.squeeze(1).numpy(), g_lo, atol=1e-12)
    assert np.allclose(tg_hi.squeeze(1).numpy(), g_hi, atol=1e-12)
