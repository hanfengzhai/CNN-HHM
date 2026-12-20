"""Training, evaluation, and deployment workflow for 3D CNN digital-rock surrogates."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from cnnhhm.config import (
    PhaseProperties,
    TrainingConfig,
    resolve_checkpoint_path,
    resolve_rock_dataset_paths,
)
from cnnhhm.data import RockDataIO, RockDataset
from cnnhhm.elasticity import ElasticityCalculator
from cnnhhm.models import CNN3D, CNN3D_BENCHMARK
from cnnhhm.plotting import ManuscriptPlotter


def set_deterministic_seed(seed: int = 2025) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CnnTrainer:
    """End-to-end trainer, evaluator, and subcube predictor for Models 1-3 and Benchmark 1."""

    def __init__(self, config: TrainingConfig | argparse.Namespace) -> None:
        self.config = self._coerce_config(config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.MSELoss()
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.full_dataset: Optional[RockDataset] = None
        self.train_dataset: Optional[Subset] = None
        self.test_dataset: Optional[Subset] = None
        self.train_loader: Optional[DataLoader] = None
        self.test_loader: Optional[DataLoader] = None
        self.file_list: List[str] = []
        self.porosity_array: np.ndarray = np.empty(0, dtype=np.float64)

        self.train_loss_list: List[float] = []
        self.test_loss_list: List[float] = []
        self.train_preds: Optional[np.ndarray] = None
        self.train_truth: Optional[np.ndarray] = None
        self.test_preds: Optional[np.ndarray] = None
        self.test_truth: Optional[np.ndarray] = None
        self.pred_moduli: Optional[np.ndarray] = None
        self.truth_moduli: Optional[np.ndarray] = None
        self.test_pred_moduli: Optional[np.ndarray] = None
        self.test_truth_moduli: Optional[np.ndarray] = None
        self.plotter = ManuscriptPlotter(figures_dir=self.config.figures_dir)

    @staticmethod
    def _coerce_config(config: TrainingConfig | argparse.Namespace) -> TrainingConfig:
        if isinstance(config, TrainingConfig):
            return config
        phases = PhaseProperties(
            pore_E=float(getattr(config, "E1", PhaseProperties.pore_E)),
            pore_nu=float(getattr(config, "nu1", PhaseProperties.pore_nu)),
            mineral_E=float(getattr(config, "E2", PhaseProperties.mineral_E)),
            mineral_nu=float(getattr(config, "nu2", PhaseProperties.mineral_nu)),
        )
        return TrainingConfig(
            rock_type=str(getattr(config, "rock_type", "B1")),
            scan_dir=getattr(config, "scan_dir", None),
            dat_file=getattr(config, "dat_file", None),
            scan_shape=tuple(getattr(config, "scan_shape", (75, 75, 75))),
            epochs=int(getattr(config, "epochs", 100)),
            batch_size=int(getattr(config, "batch_size", 8)),
            lr=float(getattr(config, "lr", 1e-3)),
            train_ratio=float(getattr(config, "train_ratio", 0.8)),
            early_stop=bool(getattr(config, "early_stop", True)),
            stop_option=str(getattr(config, "stop_option", "test")),
            loss_avg_step=int(getattr(config, "loss_avg_step", 10)),
            homogenization=bool(getattr(config, "homogenization", False)),
            hs_bound=bool(getattr(config, "hs_bound", False)),
            benchmark_model=bool(getattr(config, "benchmark_model", False)),
            phases=phases,
            model_dir=str(getattr(config, "model_dir", "model")),
            model_name=str(getattr(config, "model_name", "cnn3d_rock")),
            figures_dir=str(getattr(config, "figures_dir", "figures")),
            key=getattr(config, "key", None),
            seed=int(getattr(config, "seed", 2025)),
        )

    @property
    def key(self) -> str:
        """Canonical model key."""
        return self.config.model_key

    @property
    def checkpoint_path(self) -> Path:
        """Standard checkpoint file path for this configuration."""
        return resolve_checkpoint_path(
            self.config.model_dir,
            self.config.rock_type,
            self.key,
            model_name=self.config.model_name,
        )

    @staticmethod
    def should_stop_early(loss_history: Sequence[float], window: int = 10) -> bool:
        """Return True when the latest window mean loss exceeds the preceding window mean."""
        if window <= 0 or len(loss_history) < 2 * window:
            return False
        prev_avg = float(np.mean(loss_history[-(2 * window):-window]))
        curr_avg = float(np.mean(loss_history[-window:]))
        return curr_avg > prev_avg

    def build_model(self) -> nn.Module:
        """Instantiate the configured CNN architecture and optimizer over active parameters."""
        rock_size = self.config.scan_shape[0]
        phases = self.config.phases
        if self.config.hs_bound:
            if self.config.benchmark_model:
                model: nn.Module = CNN3D_BENCHMARK(
                    dropout_prob=0.5,
                    rock_size=rock_size,
                    mode="hs_bound",
                    E1=phases.pore_E,
                    nu1=phases.pore_nu,
                    E2=phases.mineral_E,
                    nu2=phases.mineral_nu,
                )
            else:
                model = CNN3D(
                    rock_size=rock_size,
                    mode="hs_bound",
                    E1=phases.pore_E,
                    nu1=phases.pore_nu,
                    E2=phases.mineral_E,
                    nu2=phases.mineral_nu,
                )
        elif self.config.homogenization:
            model = CNN3D(rock_size=rock_size, mode="moduli")
        else:
            model = CNN3D(rock_size=rock_size, mode="stiffness")

        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.active_parameters(), lr=self.config.lr)
        return self.model

    def init_model_from_args(self) -> nn.Module:
        """Alias for build_model() to support inference without dataset I/O."""
        return self.build_model()

    def load_data(self) -> None:
        """Load 75^3 scans and DNS stiffness labels and prepare target arrays."""
        scan_dir, dat_file = resolve_rock_dataset_paths(
            self.config.rock_type,
            scan_dir=self.config.scan_dir,
            dat_file=self.config.dat_file,
        )
        x_arr, y_stiff, file_list, poro_arr = RockDataIO.load_scans_and_labels(
            scan_dir,
            dat_file,
            self.config.scan_shape,
        )
        self.file_list = file_list
        self.porosity_array = poro_arr

        if self.config.hs_bound or self.config.homogenization:
            moduli = np.array(
                [ElasticityCalculator.effective_moduli(row.reshape(6, 6), "Hill") for row in y_stiff],
                dtype=np.float64,
            )
            y_targets = moduli
        else:
            y_targets = y_stiff

        self.full_dataset = RockDataset(x_arr, poro_arr, y_targets)
        self.build_model()

    def load_checkpoint(self, path: Optional[str | Path] = None) -> Path:
        """Load saved model weights with strict=True key verification."""
        if self.model is None:
            self.build_model()
        ckpt_path = Path(path) if path is not None else self.checkpoint_path
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device).eval()
        return ckpt_path

    def prepare_train_test(self) -> None:
        """Partition the full dataset into 80%/20% train and test loaders."""
        if self.full_dataset is None:
            raise RuntimeError("Call load_data() before prepare_train_test().")
        n_total = len(self.full_dataset)
        train_size = int(self.config.train_ratio * n_total)
        test_size = n_total - train_size
        if train_size <= 0 or test_size <= 0:
            raise ValueError(f"Invalid split sizes train={train_size}, test={test_size} from N={n_total}.")
        self.train_dataset, self.test_dataset = random_split(self.full_dataset, [train_size, test_size])
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.config.batch_size, shuffle=True)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.config.batch_size, shuffle=False)

    def _forward_batch(self, scans: torch.Tensor, porosities: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Model is not initialized.")
        if self.model.mode == "hs_bound":
            return self.model(scans, porosities)
        return self.model(scans)

    def _clamp_hs_predictions(self, outputs: torch.Tensor, porosities: torch.Tensor) -> torch.Tensor:
        """Clamp (K, G) outputs to Hashin-Shtrikman bounds for subcube-level evaluation."""
        k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_torch(porosities, self.config.phases)
        k_clamped = torch.clamp(outputs[:, 0:1], min=k_lo, max=k_hi)
        g_clamped = torch.clamp(outputs[:, 1:2], min=g_lo, max=g_hi)
        return torch.cat([k_clamped, g_clamped], dim=1)

    def train_model(self, save_model: bool = True, plot_loss: bool = True) -> Tuple[List[float], List[float]]:
        """Train the model with Adam + MSE and moving-average early stopping."""
        if self.model is None or self.optimizer is None:
            raise RuntimeError("Model and optimizer must be initialized before train_model().")
        if self.train_loader is None or self.test_loader is None:
            raise RuntimeError("Call prepare_train_test() before train_model().")

        self.train_loss_list = []
        self.test_loss_list = []
        for epoch in tqdm(range(self.config.epochs), desc=f"Training {self.key} ({self.config.rock_type})"):
            self.model.train()
            train_loss_sum = 0.0
            for scans, porosities, labels in self.train_loader:
                scans = scans.to(self.device)
                porosities = porosities.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self._forward_batch(scans, porosities)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                train_loss_sum += float(loss.item())
            avg_train = train_loss_sum / len(self.train_loader)
            self.train_loss_list.append(avg_train)

            self.model.eval()
            test_loss_sum = 0.0
            with torch.no_grad():
                for scans, porosities, labels in self.test_loader:
                    scans = scans.to(self.device)
                    porosities = porosities.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self._forward_batch(scans, porosities)
                    test_loss_sum += float(self.criterion(outputs, labels).item())
            avg_test = test_loss_sum / len(self.test_loader)
            self.test_loss_list.append(avg_test)

            if (epoch + 1) % 10 == 0:
                tqdm.write(
                    f"Epoch [{epoch + 1}/{self.config.epochs}] "
                    f"Train MSE: {avg_train:.6f} | Test MSE: {avg_test:.6f}"
                )

            monitored = self.test_loss_list if self.config.stop_option == "test" else self.train_loss_list
            if self.config.early_stop and self.should_stop_early(monitored, self.config.loss_avg_step):
                tqdm.write(
                    f"Early stopping at epoch {epoch + 1}: "
                    f"{self.config.loss_avg_step}-epoch mean {self.config.stop_option} loss increased."
                )
                break

        if save_model:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), self.checkpoint_path)
            print(f"Saved model weights to {self.checkpoint_path}")

        if plot_loss:
            fig_dir = Path(self.config.figures_dir)
            fig_dir.mkdir(parents=True, exist_ok=True)
            np.save(
                fig_dir / f"loss_{self.key}.npy",
                np.asarray([self.train_loss_list, self.test_loss_list], dtype=np.float64),
            )
            self.plotter.plot_single_loss_curve(
                np.asarray(self.train_loss_list),
                np.asarray(self.test_loss_list),
                out_path=fig_dir / f"loss_{self.key}.png",
            )
        return self.train_loss_list, self.test_loss_list

    def _predict_loader(self, loader: DataLoader, apply_hs_clamp: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model is not initialized.")
        self.model.eval()
        preds_list, truth_list, poro_list = [], [], []
        with torch.no_grad():
            for scans, porosities, labels in loader:
                scans = scans.to(self.device)
                porosities_dev = porosities.to(self.device)
                outputs = self._forward_batch(scans, porosities_dev)
                if apply_hs_clamp and self.config.hs_bound:
                    outputs = self._clamp_hs_predictions(outputs, porosities_dev)
                preds_list.append(outputs.cpu().numpy())
                truth_list.append(labels.numpy())
                poro_list.append(porosities.numpy())
        return (
            np.concatenate(preds_list, axis=0),
            np.concatenate(truth_list, axis=0),
            np.concatenate(poro_list, axis=0),
        )

    def eval_model(self, save_plots: bool = True) -> Dict[str, float]:
        """Evaluate subcube accuracy on train and test sets with HS clamping for Model 3/Benchmark 1."""
        if self.train_loader is None or self.test_loader is None:
            raise RuntimeError("Call prepare_train_test() before eval_model().")

        train_preds, train_truth, _ = self._predict_loader(self.train_loader, apply_hs_clamp=True)
        test_preds, test_truth, test_poros = self._predict_loader(self.test_loader, apply_hs_clamp=True)
        self.train_preds, self.train_truth = train_preds, train_truth
        self.test_preds, self.test_truth = test_preds, test_truth
        self._test_porosities = test_poros

        all_preds = np.concatenate([train_preds, test_preds], axis=0)
        all_truth = np.concatenate([train_truth, test_truth], axis=0)
        r2_train = ElasticityCalculator.r2_score(train_truth, train_preds)
        r2_test = ElasticityCalculator.r2_score(test_truth, test_preds)

        metrics: Dict[str, float] = {
            "r2_train": r2_train,
            "r2_test": r2_test,
        }

        if train_truth.shape[1] == 36:
            all_pred_c = ElasticityCalculator.symmetrize_stiffness(all_preds).reshape(-1, 6, 6)
            all_truth_c = ElasticityCalculator.symmetrize_stiffness(all_truth).reshape(-1, 6, 6)
            test_pred_c = ElasticityCalculator.symmetrize_stiffness(test_preds).reshape(-1, 6, 6)
            test_truth_c = ElasticityCalculator.symmetrize_stiffness(test_truth).reshape(-1, 6, 6)

            self.pred_moduli = np.array([ElasticityCalculator.effective_moduli(c, "Hill") for c in all_pred_c])
            self.truth_moduli = np.array([ElasticityCalculator.effective_moduli(c, "Hill") for c in all_truth_c])
            self.test_pred_moduli = np.array([ElasticityCalculator.effective_moduli(c, "Hill") for c in test_pred_c])
            self.test_truth_moduli = np.array([ElasticityCalculator.effective_moduli(c, "Hill") for c in test_truth_c])

            truth_21 = ElasticityCalculator.upper_triangle_21(all_truth_c).ravel()
            pred_21 = ElasticityCalculator.upper_triangle_21(all_pred_c).ravel()
            metrics["r2_stiffness_21"] = ElasticityCalculator.r2_score(truth_21, pred_21)
            if save_plots:
                self.plotter.plot_stiffness_21_parity(
                    truth_21,
                    pred_21,
                    out_path=Path(self.config.figures_dir) / f"cnn_train_test_{self.key}_21_parity.png",
                )
        else:
            self.pred_moduli = all_preds
            self.truth_moduli = all_truth
            self.test_pred_moduli = test_preds
            self.test_truth_moduli = test_truth

        metrics["r2_bulk_all"] = ElasticityCalculator.r2_score(self.truth_moduli[:, 0], self.pred_moduli[:, 0])
        metrics["r2_shear_all"] = ElasticityCalculator.r2_score(self.truth_moduli[:, 1], self.pred_moduli[:, 1])
        metrics["r2_bulk_test"] = ElasticityCalculator.r2_score(
            self.test_truth_moduli[:, 0],
            self.test_pred_moduli[:, 0],
        )
        metrics["r2_shear_test"] = ElasticityCalculator.r2_score(
            self.test_truth_moduli[:, 1],
            self.test_pred_moduli[:, 1],
        )
        print(
            f"Train R2: {metrics['r2_train']:.3f} | Test R2: {metrics['r2_test']:.3f} | "
            f"All K/G R2: {metrics['r2_bulk_all']:.3f}/{metrics['r2_shear_all']:.3f} | "
            f"Test K/G R2: {metrics['r2_bulk_test']:.3f}/{metrics['r2_shear_test']:.3f}"
        )
        return metrics

    def plot_pred(self, save_moduli: bool = True) -> Path:
        """Save subcube parity scatter plot with analytical HS bounds and companion .npz archive."""
        if self.test_pred_moduli is None or self.test_truth_moduli is None:
            raise RuntimeError("Call eval_model() before plot_pred().")
        fig_dir = Path(self.config.figures_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        out_png = fig_dir / f"cnn_moduli_scatter_{self.key}.png"

        k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_numpy(
            self._test_porosities,
            self.config.phases,
        )
        self.plotter.plot_subcube_parity_with_hs(
            bulk_truth=self.test_truth_moduli[:, 0],
            bulk_pred=self.test_pred_moduli[:, 0],
            shear_truth=self.test_truth_moduli[:, 1],
            shear_pred=self.test_pred_moduli[:, 1],
            bulk_hs_bounds=(k_lo, k_hi),
            shear_hs_bounds=(g_lo, g_hi),
            out_path=out_png,
            save_npz=True,
        )
        if save_moduli and self.pred_moduli is not None and self.truth_moduli is not None:
            np.save(fig_dir / f"cnn_pred_moduli_{self.key}.npy", self.pred_moduli)
            np.save(fig_dir / f"cnn_truth_moduli_{self.key}.npy", self.truth_moduli)
        return out_png

    def deploy_cnn_stiffness_pred(
        self,
        output_file: str | Path,
        scans: Optional[np.ndarray] = None,
        porosities: Optional[np.ndarray] = None,
        filenames: Optional[Sequence[str]] = None,
    ) -> Path:
        """Run unclipped CNN inference across subcubes and export 6x6 stiffness .dat table.

        Matches manuscript Section 3: no HS clipping is applied to predictions passed to HHM.
        """
        if self.model is None:
            raise RuntimeError("Model must be initialized before deploy_cnn_stiffness_pred().")

        if scans is None or porosities is None or filenames is None:
            scan_dir, dat_file = resolve_rock_dataset_paths(
                self.config.rock_type,
                scan_dir=self.config.scan_dir,
                dat_file=self.config.dat_file,
            )
            scans, y_dummy, filenames, porosities = RockDataIO.load_scans_and_labels(
                scan_dir,
                dat_file,
                self.config.scan_shape,
            )
        else:
            y_dummy = np.zeros((len(scans), 2), dtype=np.float32)

        dataset = RockDataset(scans, porosities, y_dummy)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        self.model.eval()

        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for batch_scans, batch_poros, _ in tqdm(loader, desc=f"Inferring {self.key}"):
                batch_scans = batch_scans.to(self.device)
                batch_poros = batch_poros.to(self.device)
                out = self._forward_batch(batch_scans, batch_poros)
                chunks.append(out.cpu().numpy())
        raw_preds = np.concatenate(chunks, axis=0)
        poro_tuples = [(float(p), float(p)) for p in porosities]

        prefix = str(output_file)
        if self.model.mode == "stiffness":
            stiff_path = Path(f"{prefix}_stiffness.dat")
            stiff_arr = ElasticityCalculator.symmetrize_stiffness(raw_preds)
            return RockDataIO.write_stiffness_dat(stiff_arr, stiff_path, filenames=filenames, porosities=poro_tuples)

        if self.model.mode == "moduli":
            stiff_path = Path(f"{prefix}_moduli.dat")
            stiff_arr = ElasticityCalculator.isotropic_stiffness_batch(raw_preds)
            return RockDataIO.write_stiffness_dat(stiff_arr, stiff_path, filenames=filenames, porosities=poro_tuples)

        if self.model.mode == "hs_bound":
            suffix = "benchmark_hs_bound" if self.config.benchmark_model else "hs_bound"
            mod_path = Path(f"{prefix}_{suffix}_moduli.dat")
            mod_path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(mod_path, raw_preds, fmt="%.6e")
            stiff_path = Path(f"{prefix}_{suffix}_stiffness.dat")
            stiff_arr = ElasticityCalculator.isotropic_stiffness_batch(raw_preds)
            return RockDataIO.write_stiffness_dat(stiff_arr, stiff_path, filenames=filenames, porosities=poro_tuples)

        raise ValueError(f"Unsupported model mode {self.model.mode!r}.")


MLDRP = CnnTrainer
