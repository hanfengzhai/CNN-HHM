"""Elasticity utilities: Voigt/Reuss/Hill averages, Hashin-Shtrikman bounds, and tensor maps."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from cnnhhm.config import DEFAULT_PHASE_PROPERTIES, PhaseProperties

_VOIGT_MAP: Tuple[Tuple[int, int, int], ...] = (
    (0, 5, 4),
    (5, 1, 3),
    (4, 3, 2),
)


class ElasticityCalculator:
    """Exact linear-elastic conversions implementing Equations (2), (3), (4), and (A1)."""

    @staticmethod
    def moduli_from_young_poisson(young_modulus: float, poisson_ratio: float) -> Tuple[float, float]:
        """Compute isotropic bulk (K) and shear (G) moduli from (E, nu)."""
        if poisson_ratio >= 0.5 or poisson_ratio <= -1.0:
            raise ValueError(f"Poisson ratio must lie in (-1, 0.5), got {poisson_ratio}.")
        bulk = young_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio))
        shear = young_modulus / (2.0 * (1.0 + poisson_ratio))
        return float(bulk), float(shear)

    @staticmethod
    def symmetrize_stiffness(stiffness: np.ndarray) -> np.ndarray:
        """Enforce Voigt symmetry C_ij = C_ji on (..., 36) or (..., 6, 6) stiffness arrays."""
        arr = np.asarray(stiffness, dtype=np.float64)
        was_flat = arr.ndim >= 1 and arr.shape[-1] == 36
        if was_flat:
            reshaped = arr.reshape(*arr.shape[:-1], 6, 6)
        elif arr.ndim >= 2 and arr.shape[-2:] == (6, 6):
            reshaped = arr
        else:
            raise ValueError(f"Expected stiffness shape (..., 36) or (..., 6, 6), got {arr.shape}.")
        sym = 0.5 * (reshaped + np.swapaxes(reshaped, -2, -1))
        return sym.reshape(*arr.shape) if was_flat else sym

    @staticmethod
    def upper_triangle_21(stiffness: np.ndarray) -> np.ndarray:
        """Extract the 21 independent upper-triangular Voigt stiffness components."""
        arr = ElasticityCalculator.symmetrize_stiffness(stiffness)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        elif arr.shape[-1] == 36:
            arr = arr.reshape(-1, 6, 6)
        rows, cols = np.triu_indices(6)
        return arr[:, rows, cols]

    @staticmethod
    def voigt_to_tensor4(stiffness_6x6: np.ndarray) -> np.ndarray:
        """Map a symmetric 6x6 Voigt stiffness matrix to its 3x3x3x3 elasticity tensor."""
        c_sym = ElasticityCalculator.symmetrize_stiffness(stiffness_6x6)
        if c_sym.shape != (6, 6):
            raise ValueError(f"Expected single (6, 6) stiffness matrix, got {c_sym.shape}.")
        c4 = np.empty((3, 3, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                vi = _VOIGT_MAP[i][j]
                for k in range(3):
                    for l in range(3):
                        vj = _VOIGT_MAP[k][l]
                        c4[i, j, k, l] = c_sym[vi, vj]
        return c4

    @staticmethod
    def voigt_reuss_hill(
        stiffness_6x6: np.ndarray,
    ) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Compute Voigt, Reuss, and Hill (K, G) pairs from a 6x6 stiffness matrix (Eq. 2)."""
        c = ElasticityCalculator.symmetrize_stiffness(stiffness_6x6)
        if c.shape != (6, 6):
            raise ValueError(f"Expected (6, 6) stiffness matrix, got {c.shape}.")

        c_diag = c[0, 0] + c[1, 1] + c[2, 2]
        c_off = c[0, 1] + c[0, 2] + c[1, 2]
        c_shear = c[3, 3] + c[4, 4] + c[5, 5]
        k_voigt = (c_diag + 2.0 * c_off) / 9.0
        g_voigt = (c_diag - c_off + 3.0 * c_shear) / 15.0

        s = np.linalg.inv(c)
        s_diag = s[0, 0] + s[1, 1] + s[2, 2]
        s_off = s[0, 1] + s[0, 2] + s[1, 2]
        s_shear = s[3, 3] + s[4, 4] + s[5, 5]
        k_reuss = 1.0 / (s_diag + 2.0 * s_off)
        g_reuss = 15.0 / (4.0 * s_diag - 4.0 * s_off + 3.0 * s_shear)

        k_hill = 0.5 * (k_voigt + k_reuss)
        g_hill = 0.5 * (g_voigt + g_reuss)
        return (
            (float(k_voigt), float(g_voigt)),
            (float(k_reuss), float(g_reuss)),
            (float(k_hill), float(g_hill)),
        )

    @staticmethod
    def effective_moduli(stiffness_6x6: np.ndarray, avg_scheme: str = "Hill") -> Tuple[float, float]:
        """Return effective (K, G) for the requested averaging scheme ('Hill', 'Voigt', or 'Reuss')."""
        voigt, reuss, hill = ElasticityCalculator.voigt_reuss_hill(stiffness_6x6)
        scheme = avg_scheme.strip().lower()
        if scheme == "hill":
            return hill
        if scheme == "voigt":
            return voigt
        if scheme == "reuss":
            return reuss
        raise ValueError(f"Unsupported avg_scheme {avg_scheme!r}; expected 'Hill', 'Voigt', or 'Reuss'.")

    @staticmethod
    def isotropic_stiffness_matrix(bulk_modulus: float, shear_modulus: float) -> np.ndarray:
        """Construct the isotropic 6x6 Voigt stiffness matrix from (K, G) (Eq. A1)."""
        lam = bulk_modulus - (2.0 / 3.0) * shear_modulus
        c11 = lam + 2.0 * shear_modulus
        c12 = lam
        c44 = shear_modulus
        return np.array(
            [
                [c11, c12, c12, 0.0, 0.0, 0.0],
                [c12, c11, c12, 0.0, 0.0, 0.0],
                [c12, c12, c11, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, c44, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, c44, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, c44],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def isotropic_stiffness_batch(moduli_kg: np.ndarray) -> np.ndarray:
        """Convert an (N, 2) array of (K, G) values into an (N, 36) flattened isotropic stiffness array."""
        arr = np.asarray(moduli_kg, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected moduli array of shape (N, 2), got {arr.shape}.")
        k_vals = arr[:, 0]
        g_vals = arr[:, 1]
        lam = k_vals - (2.0 / 3.0) * g_vals
        c11 = lam + 2.0 * g_vals
        c12 = lam
        c44 = g_vals
        out = np.zeros((arr.shape[0], 6, 6), dtype=np.float64)
        out[:, 0, 0] = c11
        out[:, 1, 1] = c11
        out[:, 2, 2] = c11
        out[:, 0, 1] = c12
        out[:, 0, 2] = c12
        out[:, 1, 0] = c12
        out[:, 1, 2] = c12
        out[:, 2, 0] = c12
        out[:, 2, 1] = c12
        out[:, 3, 3] = c44
        out[:, 4, 4] = c44
        out[:, 5, 5] = c44
        return out.reshape(arr.shape[0], 36)

    @staticmethod
    def hs_bounds_numpy(
        porosity: np.ndarray | float,
        phases: PhaseProperties = DEFAULT_PHASE_PROPERTIES,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Hashin-Shtrikman bounds (K_lower, K_upper, G_lower, G_upper) in NumPy (Eq. 3)."""
        phi = np.asarray(porosity, dtype=np.float64)
        f2 = 1.0 - phi
        k1, g1 = phases.pore_kg()
        k2, g2 = phases.mineral_kg()

        k_lower = k1 + f2 / (1.0 / (k2 - k1) + phi / (k1 + (4.0 / 3.0) * g1))
        k_upper = k2 + phi / (1.0 / (k1 - k2) + f2 / (k2 + (4.0 / 3.0) * g2))

        zeta1 = (5.0 * g1 * (k1 + (4.0 / 3.0) * g1)) / (2.0 * (k1 + 2.0 * g1))
        zeta2 = (5.0 * g2 * (k2 + (4.0 / 3.0) * g2)) / (2.0 * (k2 + 2.0 * g2))
        g_lower = g1 + f2 / (1.0 / (g2 - g1) + phi / zeta1)
        g_upper = g2 + phi / (1.0 / (g1 - g2) + f2 / zeta2)
        return k_lower, k_upper, g_lower, g_upper

    @staticmethod
    def hs_bounds_torch(
        porosity: torch.Tensor,
        phases: PhaseProperties = DEFAULT_PHASE_PROPERTIES,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable Hashin-Shtrikman bounds in PyTorch (Eq. 3)."""
        phi = porosity.unsqueeze(1) if porosity.ndim == 1 else porosity
        f2 = 1.0 - phi
        k1, g1 = phases.pore_kg()
        k2, g2 = phases.mineral_kg()

        k_lower = k1 + f2 / ((1.0 / (k2 - k1)) + (phi / (k1 + (4.0 / 3.0) * g1)))
        k_upper = k2 + phi / ((1.0 / (k1 - k2)) + (f2 / (k2 + (4.0 / 3.0) * g2)))

        zeta1 = (5.0 * g1 * (k1 + (4.0 / 3.0) * g1)) / (2.0 * (k1 + 2.0 * g1))
        zeta2 = (5.0 * g2 * (k2 + (4.0 / 3.0) * g2)) / (2.0 * (k2 + 2.0 * g2))
        g_lower = g1 + f2 / ((1.0 / (g2 - g1)) + (phi / zeta1))
        g_upper = g2 + phi / ((1.0 / (g1 - g2)) + (f2 / zeta2))
        return k_lower, k_upper, g_lower, g_upper

    @staticmethod
    def hs_factors_from_moduli(
        bulk_modulus: np.ndarray | float,
        shear_modulus: np.ndarray | float,
        porosity: np.ndarray | float,
        phases: PhaseProperties = DEFAULT_PHASE_PROPERTIES,
        eps: float = 1e-12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert (K, G) to HS-normalized factors (f_K, f_G) (Eq. 4)."""
        k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_numpy(porosity, phases)
        f_k = (np.asarray(bulk_modulus, dtype=np.float64) - k_lo) / np.maximum(k_hi - k_lo, eps)
        f_g = (np.asarray(shear_modulus, dtype=np.float64) - g_lo) / np.maximum(g_hi - g_lo, eps)
        return f_k, f_g

    @staticmethod
    def moduli_from_hs_factors(
        f_k: np.ndarray | float,
        f_g: np.ndarray | float,
        porosity: np.ndarray | float,
        phases: PhaseProperties = DEFAULT_PHASE_PROPERTIES,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map HS-normalized factors (f_K, f_G) back to physical moduli (K, G) (Eq. 4)."""
        k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_numpy(porosity, phases)
        bulk = k_lo + np.asarray(f_k, dtype=np.float64) * (k_hi - k_lo)
        shear = g_lo + np.asarray(f_g, dtype=np.float64) * (g_hi - g_lo)
        return bulk, shear

    @staticmethod
    def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute coefficient of determination R^2."""
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yp = np.asarray(y_pred, dtype=np.float64).ravel()
        if yt.size != yp.size or yt.size == 0:
            raise ValueError(f"Mismatched or empty arrays for R^2: {yt.shape} vs {yp.shape}.")
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else float("-inf")
        return 1.0 - ss_res / ss_tot

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute root mean square error in physical units."""
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yp = np.asarray(y_pred, dtype=np.float64).ravel()
        if yt.size != yp.size or yt.size == 0:
            raise ValueError(f"Mismatched or empty arrays for RMSE: {yt.shape} vs {yp.shape}.")
        return float(np.sqrt(np.mean((yt - yp) ** 2)))
