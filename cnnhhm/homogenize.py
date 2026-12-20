"""Coarse-scale FFT linear-elasticity homogenizer (GooseFFT formulation)."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import scipy.sparse.linalg as spla

from cnnhhm.elasticity import ElasticityCalculator


def _cg_solve(
    operator: spla.LinearOperator,
    rhs: np.ndarray,
    tol: float = 1.0e-4,
    maxiter: int = 100,
) -> Tuple[np.ndarray, int]:
    """Call scipy.sparse.linalg.cg cleanly across SciPy <1.12 and >=1.12."""
    params = inspect.signature(spla.cg).parameters
    if "rtol" in params:
        return spla.cg(A=operator, b=rhs, rtol=tol, atol=0.0, maxiter=maxiter)
    return spla.cg(A=operator, b=rhs, tol=tol, maxiter=maxiter)


class FftHomogenizer:
    """FFT-based periodic linear-elasticity solver on a 3D coarse grid of stiffness tensors."""

    def __init__(
        self,
        stiffness_voxel_file: Optional[Union[str, Path]] = None,
        stiffness_set: Optional[np.ndarray] = None,
        cg_tol: float = 1.0e-4,
        outer_tol: float = 1.0e-6,
        max_cg_iter: int = 100,
        max_outer_iter: int = 200,
    ) -> None:
        if stiffness_voxel_file is None and stiffness_set is None:
            raise ValueError("Provide either stiffness_voxel_file or stiffness_set.")
        self.ndim = 3
        self.stiffness_voxel_file = Path(stiffness_voxel_file) if stiffness_voxel_file is not None else None
        self.stiffness_set: Optional[np.ndarray] = (
            None
            if stiffness_set is None
            else np.asarray(stiffness_set, dtype=np.float64).reshape(-1, 6, 6)
        )
        self.cg_tol = float(cg_tol)
        self.outer_tol = float(outer_tol)
        self.max_cg_iter = int(max_cg_iter)
        self.max_outer_iter = int(max_outer_iter)

        self.grid_n: int = 0
        self.ndof: int = 0
        self.freq: np.ndarray = np.empty(0)
        self.k4: np.ndarray = np.empty(0)
        self.ghat4: np.ndarray = np.empty(0)

    def setup(self) -> None:
        """Load voxel stiffness tensors and construct grid geometry and frequencies."""
        if self.stiffness_set is None:
            if self.stiffness_voxel_file is None or not self.stiffness_voxel_file.is_file():
                raise FileNotFoundError(f"Voxel stiffness file not found: {self.stiffness_voxel_file}")
            raw = np.loadtxt(self.stiffness_voxel_file)
            self.stiffness_set = raw.reshape(-1, 6, 6)

        n_cubes = self.stiffness_set.shape[0]
        grid_n = int(round(n_cubes ** (1.0 / 3.0)))
        if grid_n ** 3 != n_cubes:
            raise ValueError(f"Expected a cubic number of subcubes N^3, got {n_cubes}.")
        self.grid_n = grid_n
        self.ndof = (self.ndim ** 2) * (grid_n ** 3)
        if grid_n % 2 == 0:
            self.freq = np.arange(-grid_n / 2.0, grid_n / 2.0, dtype=np.float64)
        else:
            self.freq = np.arange(-(grid_n - 1) / 2.0, (grid_n + 1) / 2.0, dtype=np.float64)

    def construct_voxel_stiffness(self, mat_type: str = "anisotropic", avg_scheme: str = "Hill") -> None:
        """Populate the 4th-order stiffness field K4 with shape (3, 3, 3, 3, N, N, N)."""
        if self.stiffness_set is None or self.grid_n == 0:
            self.setup()
        n = self.grid_n
        kind = mat_type.strip().lower()
        if kind == "anisotropic":
            tensors = np.empty((n ** 3, 3, 3, 3, 3), dtype=np.float64)
            for idx, c_mat in enumerate(self.stiffness_set):
                tensors[idx] = ElasticityCalculator.voigt_to_tensor4(c_mat)
            grid_c4 = tensors.reshape(n, n, n, 3, 3, 3, 3)
            self.k4 = np.moveaxis(grid_c4, [0, 1, 2, 3, 4, 5, 6], [4, 5, 6, 0, 1, 2, 3])
            return

        if kind == "isotropic":
            bulk = np.empty(n ** 3, dtype=np.float64)
            shear = np.empty(n ** 3, dtype=np.float64)
            for idx, c_mat in enumerate(self.stiffness_set):
                k_val, g_val = ElasticityCalculator.effective_moduli(c_mat, avg_scheme=avg_scheme)
                bulk[idx] = k_val
                shear[idx] = g_val
            bulk_grid = bulk.reshape(n, n, n)
            shear_grid = shear.reshape(n, n, n)

            eye = np.eye(self.ndim, dtype=np.float64)
            i2 = np.einsum("ij,xyz->ijxyz", eye, np.ones((n, n, n), dtype=np.float64))
            i4 = np.einsum("il,jk,xyz->ijklxyz", eye, eye, np.ones((n, n, n), dtype=np.float64))
            i4_rt = np.einsum("ik,jl,xyz->ijklxyz", eye, eye, np.ones((n, n, n), dtype=np.float64))
            i4_s = 0.5 * (i4 + i4_rt)
            ii = np.einsum("ijxyz,klxyz->ijklxyz", i2, i2)
            self.k4 = bulk_grid * ii + 2.0 * shear_grid * (i4_s - (1.0 / 3.0) * ii)
            return

        raise ValueError(f"Unsupported mat_type {mat_type!r}; expected 'anisotropic' or 'isotropic'.")

    def construct_projection_operator(self) -> None:
        """Build the Fourier-space compatible-strain projection tensor Ghat4."""
        n = self.grid_n
        self.ghat4 = np.zeros((3, 3, 3, 3, n, n, n), dtype=np.float64)
        if n <= 1:
            return

        start = 1 if (n % 2 == 0) else 0
        f_sub = self.freq[start:]
        qx, qy, qz = np.meshgrid(f_sub, f_sub, f_sub, indexing="ij")
        q_vec = np.stack([qx, qy, qz], axis=0)
        q2 = qx ** 2 + qy ** 2 + qz ** 2
        nonzero = q2 > 0.0
        inv_q2 = np.zeros_like(q2)
        inv_q4 = np.zeros_like(q2)
        inv_q2[nonzero] = 1.0 / q2[nonzero]
        inv_q4[nonzero] = inv_q2[nonzero] ** 2

        eye = np.eye(3, dtype=np.float64)
        for i in range(3):
            for j in range(3):
                for l in range(3):
                    for m in range(3):
                        term1 = -(q_vec[i] * q_vec[j] * q_vec[l] * q_vec[m]) * inv_q4
                        term2 = (
                            eye[j, l] * q_vec[i] * q_vec[m]
                            + eye[j, m] * q_vec[i] * q_vec[l]
                            + eye[i, l] * q_vec[j] * q_vec[m]
                            + eye[i, m] * q_vec[j] * q_vec[l]
                        ) * (0.5 * inv_q2)
                        self.ghat4[i, j, l, m, start:, start:, start:] = term1 + term2

    def _fft(self, field: np.ndarray) -> np.ndarray:
        n = self.grid_n
        spatial = (-3, -2, -1)
        return np.fft.fftshift(
            np.fft.fftn(np.fft.ifftshift(field, axes=spatial), s=(n, n, n), axes=spatial),
            axes=spatial,
        )

    def _ifft(self, field: np.ndarray) -> np.ndarray:
        n = self.grid_n
        spatial = (-3, -2, -1)
        return np.fft.fftshift(
            np.fft.ifftn(np.fft.ifftshift(field, axes=spatial), s=(n, n, n), axes=spatial),
            axes=spatial,
        )

    def _apply_projection(self, stress_grid: np.ndarray) -> np.ndarray:
        projected = np.einsum("ijklxyz,lkxyz->ijxyz", self.ghat4, self._fft(stress_grid))
        return np.real(self._ifft(projected)).reshape(-1)

    def _apply_stiffness(self, strain_flat: np.ndarray) -> np.ndarray:
        strain = strain_flat.reshape(self.ndim, self.ndim, self.grid_n, self.grid_n, self.grid_n)
        return np.einsum("ijklxyz,lkxyz->ijxyz", self.k4, strain)

    def _apply_operator(self, strain_flat: np.ndarray) -> np.ndarray:
        return self._apply_projection(self._apply_stiffness(strain_flat))

    def solve_elasticity(self, mat_type: str = "anisotropic", avg_scheme: str = "Hill") -> np.ndarray:
        """Solve six unit macroscopic strain load cases and return the effective 6x6 stiffness."""
        self.construct_voxel_stiffness(mat_type=mat_type, avg_scheme=avg_scheme)
        self.construct_projection_operator()

        n = self.grid_n
        stiffmat = np.zeros((6, 6), dtype=np.float64)
        lin_op = spla.LinearOperator(
            shape=(self.ndof, self.ndof),
            matvec=self._apply_operator,
            dtype=np.float64,
        )

        for load_idx in range(6):
            macro_strain = np.zeros((3, 3, n, n, n), dtype=np.float64)
            if load_idx == 0:
                macro_strain[0, 0] = 1.0
            elif load_idx == 1:
                macro_strain[1, 1] = 1.0
            elif load_idx == 2:
                macro_strain[2, 2] = 1.0
            elif load_idx == 3:
                macro_strain[1, 2] = 0.5
                macro_strain[2, 1] = 0.5
            elif load_idx == 4:
                macro_strain[0, 2] = 0.5
                macro_strain[2, 0] = 0.5
            else:
                macro_strain[0, 1] = 0.5
                macro_strain[1, 0] = 0.5

            eps = macro_strain.copy()
            sig = np.einsum("ijklxyz,lkxyz->ijxyz", self.k4, eps)
            rhs = -self._apply_projection(sig)
            eps_norm = float(np.linalg.norm(eps))

            if float(np.linalg.norm(rhs)) > 1e-14 * max(eps_norm, 1.0):
                for _ in range(self.max_outer_iter):
                    depsm, _ = _cg_solve(lin_op, rhs, tol=self.cg_tol, maxiter=self.max_cg_iter)
                    eps += depsm.reshape(3, 3, n, n, n)
                    sig = np.einsum("ijklxyz,lkxyz->ijxyz", self.k4, eps)
                    rhs = -self._apply_projection(sig)
                    if float(np.linalg.norm(depsm)) / eps_norm < self.outer_tol:
                        break

            mean_sig = sig.mean(axis=(2, 3, 4))
            stiffmat[:, load_idx] = mean_sig[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]

        return ElasticityCalculator.symmetrize_stiffness(stiffmat)


def compute_homogenized_stiffness(
    stiffness_voxel_file: str | Path,
    stiffness_save_file: Optional[str | Path] = None,
    mat_type: str = "anisotropic",
    avg_scheme: str = "Hill",
    return_moduli: bool = True,
) -> Union[Tuple[float, float], np.ndarray]:
    """Run coarse-scale FFT homogenization on a voxel stiffness file and optionally save results."""
    solver = FftHomogenizer(stiffness_voxel_file=stiffness_voxel_file)
    solver.setup()
    homog = solver.solve_elasticity(mat_type=mat_type, avg_scheme=avg_scheme)
    (k_v, g_v), (k_r, g_r), (k_h, g_h) = ElasticityCalculator.voigt_reuss_hill(homog)

    if stiffness_save_file is not None:
        save_path = Path(stiffness_save_file)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", encoding="utf-8") as fid:
            fid.write(f"# Using {avg_scheme} averaged stiffness for each voxel\n\n")
            np.savetxt(fid, homog, fmt="%12.4f %12.4f %12.4f %12.4f %12.4f %12.4f")
            fid.write("\n#         Voigt         Reuss          Hill\n")
            fid.write(f"Bulk     {k_v:0.4f}       {k_r:0.4f}       {k_h:0.4f}\n")
            fid.write(f"Shear    {g_v:0.4f}       {g_r:0.4f}       {g_h:0.4f}\n")

    if return_moduli:
        return ElasticityCalculator.effective_moduli(homog, avg_scheme=avg_scheme)
    return homog
