"""Large-volume CNN-HHM upscaling evaluation and wall-clock runtime benchmarking."""
from __future__ import annotations

from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from cnnhhm.config import (
    EvalConfig,
    MODEL_KEYS,
    MODEL_LABELS,
    TrainingConfig,
    resolve_checkpoint_path,
    resolve_rock_dataset_paths,
)
from cnnhhm.data import RockDataIO
from cnnhhm.elasticity import ElasticityCalculator
from cnnhhm.homogenize import compute_homogenized_stiffness
from cnnhhm.plotting import ManuscriptPlotter
from cnnhhm.trainer import CnnTrainer, set_deterministic_seed


class HhmEvaluator:
    """Evaluate CNN-HHM predictions against DNS-based HHM on 300^3 or 600^3 rock crops."""

    def __init__(self, config: EvalConfig) -> None:
        self.config = config
        self.plotter = ManuscriptPlotter(figures_dir=config.figures_dir)

    @staticmethod
    def homogenize_crop(
        subcube_stiff_file: Path,
        output_file: Path,
        mat_type: str = "isotropic",
        avg_scheme: str = "Hill",
    ) -> Optional[Tuple[float, float]]:
        """Run coarse-scale FFT homogenization for one large crop; return None on solver failure."""
        output_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            k_eff, g_eff = compute_homogenized_stiffness(
                subcube_stiff_file,
                output_file,
                mat_type=mat_type,
                avg_scheme=avg_scheme,
                return_moduli=True,
            )
            if not (np.isfinite(k_eff) and np.isfinite(g_eff)):
                return None
            return float(k_eff), float(g_eff)
        except Exception as exc:
            print(f"Warning: coarse FFT solve failed for {subcube_stiff_file}: {exc}")
            return None

    def _build_trainer(self) -> CnnTrainer:
        train_cfg = TrainingConfig(
            rock_type=self.config.rock_type,
            scan_dir=self.config.scan_dir,
            dat_file=self.config.dat_file,
            scan_shape=self.config.scan_shape,
            batch_size=self.config.batch_size,
            homogenization=self.config.homogenization,
            hs_bound=self.config.hs_bound,
            benchmark_model=self.config.benchmark_model,
            phases=self.config.phases,
            model_dir=self.config.model_dir,
            model_name=self.config.model_name,
            figures_dir=self.config.figures_dir,
            seed=self.config.seed,
        )
        return CnnTrainer(train_cfg)

    def run(self) -> Dict[str, object]:
        """Run CNN subcube inference, coarse HHM upscaling, and DNS-HHM comparison."""
        set_deterministic_seed(self.config.seed)
        sub_edge = self.config.scan_shape[0]
        if self.config.largecube_size % sub_edge != 0:
            raise ValueError(
                f"largecube_size ({self.config.largecube_size}) must be a multiple of subcube edge ({sub_edge})."
            )
        if self.config.fullrock_size % self.config.largecube_size != 0:
            raise ValueError(
                f"fullrock_size ({self.config.fullrock_size}) must be a multiple of largecube_size "
                f"({self.config.largecube_size})."
            )

        chunk_size = (self.config.largecube_size // sub_edge) ** 3
        max_crops = (self.config.fullrock_size // self.config.largecube_size) ** 3
        mat_type = self.config.resolved_mat_type
        model_key = self.config.model_key

        scan_dir, dat_file = resolve_rock_dataset_paths(
            self.config.rock_type,
            scan_dir=self.config.scan_dir,
            dat_file=self.config.dat_file,
        )
        trainer = self._build_trainer()
        trainer.build_model()
        ckpt = resolve_checkpoint_path(
            self.config.model_dir,
            self.config.rock_type,
            model_key,
            model_name=self.config.model_name,
        )
        trainer.load_checkpoint(ckpt)

        med_dir = Path(self.config.med_stiff_dir)
        med_dir.mkdir(parents=True, exist_ok=True)
        cnn_stiff_file = trainer.deploy_cnn_stiffness_pred(med_dir / "cnn_pred")
        ordered_cnn = RockDataIO.read_ordered_stiffness_blocks(cnn_stiff_file)
        RockDataIO.write_ordered_stiffness_blocks(ordered_cnn, cnn_stiff_file)

        cnn_chunks = RockDataIO.split_stiffness_file(
            cnn_stiff_file,
            med_dir / "CNN_small",
            chunk_size=chunk_size,
            target_size=sub_edge,
        )
        dns_chunks = RockDataIO.split_stiffness_file(
            dat_file,
            med_dir / "FFT_small",
            chunk_size=chunk_size,
            target_size=sub_edge,
        )
        n_crops = min(max_crops, len(cnn_chunks), len(dns_chunks))

        k_dns_list: List[float] = []
        g_dns_list: List[float] = []
        k_cnn_list: List[float] = []
        g_cnn_list: List[float] = []

        for crop_idx in tqdm(range(1, n_crops + 1), desc=f"HHM ({self.config.rock_type}, {model_key})"):
            cnn_res = self.homogenize_crop(
                med_dir / "CNN_small" / f"stiffness_{sub_edge}_{crop_idx}.dat",
                med_dir / "CNN_75_homog" / f"stiffness_homogenize_{self.config.largecube_size}_{crop_idx}.dat",
                mat_type=mat_type,
                avg_scheme=self.config.avg_scheme,
            )
            dns_res = self.homogenize_crop(
                med_dir / "FFT_small" / f"stiffness_{sub_edge}_{crop_idx}.dat",
                med_dir / "FFT_75_homog" / f"stiffness_homogenize_{self.config.largecube_size}_{crop_idx}.dat",
                mat_type=mat_type,
                avg_scheme=self.config.avg_scheme,
            )
            if cnn_res is None or dns_res is None:
                continue
            k_cnn_list.append(cnn_res[0])
            g_cnn_list.append(cnn_res[1])
            k_dns_list.append(dns_res[0])
            g_dns_list.append(dns_res[1])

        k_dns = np.asarray(k_dns_list, dtype=np.float64)
        k_cnn = np.asarray(k_cnn_list, dtype=np.float64)
        g_dns = np.asarray(g_dns_list, dtype=np.float64)
        g_cnn = np.asarray(g_cnn_list, dtype=np.float64)

        result_dir = Path(self.config.result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{self.config.rock_type}_{model_key}_large{self.config.largecube_size}_full{self.config.fullrock_size}"
        npy_path = result_dir / f"cnn_hhm_moduli_{tag}.npy"
        np.save(npy_path, np.asarray([k_dns, k_cnn, g_dns, g_cnn], dtype=np.float64))

        fig_path = Path(self.config.figures_dir) / f"cnn_hhm_moduli_{tag}.png"
        self.plotter.plot_single_hhm_parity(k_dns, k_cnn, g_dns, g_cnn, out_path=fig_path)

        r2_k = ElasticityCalculator.r2_score(k_dns, k_cnn)
        r2_g = ElasticityCalculator.r2_score(g_dns, g_cnn)
        rmse_k = ElasticityCalculator.rmse(k_dns, k_cnn)
        rmse_g = ElasticityCalculator.rmse(g_dns, g_cnn)
        print(
            f"Saved {npy_path} (n={len(k_dns)}, mat_type={mat_type}) | "
            f"R2 K/G: {r2_k:.3f}/{r2_g:.3f} | RMSE K/G: {rmse_k:.2f}/{rmse_g:.2f} GPa"
        )
        return {
            "npy_path": npy_path,
            "fig_path": fig_path,
            "n_crops": len(k_dns),
            "r2_k": r2_k,
            "r2_g": r2_g,
            "rmse_k": rmse_k,
            "rmse_g": rmse_g,
        }


class RuntimeBenchmarker:
    """Measure t_tot = t_CNN + t_prep + t_HHM for one large crop across all four models (Table 3)."""

    def __init__(
        self,
        rock_type: str = "B1",
        largecube_size: int = 300,
        scan_shape: Tuple[int, int, int] = (75, 75, 75),
        model_dir: str | Path = "model",
        scan_dir: Optional[str | Path] = None,
        dat_file: Optional[str | Path] = None,
        work_dir: str | Path = "data_hhm_time_compare",
        batch_size: int = 1,
        avg_scheme: str = "Hill",
    ) -> None:
        self.rock_type = rock_type
        self.largecube_size = int(largecube_size)
        self.scan_shape = tuple(scan_shape)
        self.model_dir = Path(model_dir)
        self.scan_dir = scan_dir
        self.dat_file = dat_file
        self.work_dir = Path(work_dir)
        self.batch_size = int(batch_size)
        self.avg_scheme = avg_scheme

    @staticmethod
    def _sync_device() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def run(self, keep_temp: bool = False) -> Dict[str, Dict[str, float]]:
        """Benchmark Models 1-3 and Benchmark 1 on one large crop and return timing dict (seconds)."""
        sub_edge = self.scan_shape[0]
        n_subcubes = (self.largecube_size // sub_edge) ** 3
        scan_dir, dat_file = resolve_rock_dataset_paths(
            self.rock_type,
            scan_dir=self.scan_dir,
            dat_file=self.dat_file,
        )
        x_all, _y_all, filenames, porosities = RockDataIO.load_scans_and_labels(
            scan_dir,
            dat_file,
            self.scan_shape,
        )
        x_crop = x_all[:n_subcubes]
        f_crop = filenames[:n_subcubes]
        p_crop = porosities[:n_subcubes]

        results: Dict[str, Dict[str, float]] = {}
        try:
            for model_key in MODEL_KEYS:
                ckpt = resolve_checkpoint_path(self.model_dir, self.rock_type, model_key)
                if not ckpt.is_file():
                    continue
                cfg = TrainingConfig(
                    rock_type=self.rock_type,
                    scan_shape=self.scan_shape,
                    batch_size=self.batch_size,
                    homogenization=(model_key == "moduli"),
                    hs_bound=(model_key in ("hs_bound", "benchmark_hs_bound")),
                    benchmark_model=(model_key == "benchmark_hs_bound"),
                    model_dir=str(self.model_dir),
                )
                trainer = CnnTrainer(cfg)
                trainer.build_model()
                trainer.load_checkpoint(ckpt)

                run_dir = self.work_dir / model_key
                run_dir.mkdir(parents=True, exist_ok=True)
                self._sync_device()
                t0 = time.perf_counter()
                stiff_file = trainer.deploy_cnn_stiffness_pred(
                    run_dir / "cnn_pred",
                    scans=x_crop,
                    porosities=p_crop,
                    filenames=f_crop,
                )
                self._sync_device()
                t_cnn = time.perf_counter() - t0

                t1 = time.perf_counter()
                ordered = RockDataIO.read_ordered_stiffness_blocks(stiff_file)
                RockDataIO.write_ordered_stiffness_blocks(ordered, stiff_file)
                chunks = RockDataIO.split_stiffness_file(
                    stiff_file,
                    run_dir / "chunks",
                    chunk_size=n_subcubes,
                    target_size=sub_edge,
                )
                t_prep = time.perf_counter() - t1

                mat_type = "anisotropic" if model_key == "stiffness" else "isotropic"
                t2 = time.perf_counter()
                compute_homogenized_stiffness(
                    chunks[0],
                    run_dir / f"homog_{self.largecube_size}.dat",
                    mat_type=mat_type,
                    avg_scheme=self.avg_scheme,
                    return_moduli=True,
                )
                self._sync_device()
                t_hhm = time.perf_counter() - t2

                results[model_key] = {
                    "label": MODEL_LABELS[model_key],
                    "t_cnn": t_cnn,
                    "t_prep": t_prep,
                    "t_hhm": t_hhm,
                    "t_tot": t_cnn + t_prep + t_hhm,
                }
        finally:
            if not keep_temp and self.work_dir.exists():
                shutil.rmtree(self.work_dir, ignore_errors=True)
        return results
