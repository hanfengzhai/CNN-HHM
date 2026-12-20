"""Configuration dataclasses and physical constants for CNN-HHM."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

ROCK_TYPES: Tuple[str, ...] = ("B1", "B2", "CG", "FB1", "FB2")

MODEL_KEYS: Tuple[str, ...] = (
    "stiffness",
    "moduli",
    "hs_bound",
    "benchmark_hs_bound",
)

MODEL_LABELS: Dict[str, str] = {
    "stiffness": "Model 1",
    "moduli": "Model 2",
    "hs_bound": "Model 3",
    "benchmark_hs_bound": "Benchmark 1",
}


@dataclass(frozen=True)
class PhaseProperties:
    """Two-phase elastic constants (pore air and quartz mineral, Table 1)."""

    pore_E: float = 2.903225806452e-04
    pore_nu: float = 0.4516129032258
    mineral_E: float = 95.29411764705883
    mineral_nu: float = 0.058823529411764705

    def pore_kg(self) -> Tuple[float, float]:
        """Return pore bulk and shear moduli (K_p, G_p) in GPa."""
        k_p = self.pore_E / (3.0 * (1.0 - 2.0 * self.pore_nu))
        g_p = self.pore_E / (2.0 * (1.0 + self.pore_nu))
        return k_p, g_p

    def mineral_kg(self) -> Tuple[float, float]:
        """Return mineral bulk and shear moduli (K_m, G_m) in GPa."""
        k_m = self.mineral_E / (3.0 * (1.0 - 2.0 * self.mineral_nu))
        g_m = self.mineral_E / (2.0 * (1.0 + self.mineral_nu))
        return k_m, g_m


DEFAULT_PHASE_PROPERTIES = PhaseProperties()


def resolve_model_key(
    homogenization: bool = False,
    hs_bound: bool = False,
    benchmark_model: bool = False,
) -> str:
    """Map CLI target flags to canonical model key."""
    if homogenization:
        return "moduli"
    if hs_bound:
        return "benchmark_hs_bound" if benchmark_model else "hs_bound"
    return "stiffness"


def resolve_checkpoint_path(
    model_dir: str | Path,
    rock_type: str,
    model_key: str,
    model_name: str = "cnn3d_rock",
) -> Path:
    """Return standard checkpoint path for a rock type and model key."""
    return Path(model_dir) / f"{model_name}_{model_key}_{rock_type}.pt"


def resolve_rock_dataset_paths(
    rock_type: str,
    scan_dir: Optional[str | Path] = None,
    dat_file: Optional[str | Path] = None,
    base_dir: str | Path = "size75",
) -> Tuple[Path, Path]:
    """Resolve subcube image directory and stiffness table path."""
    resolved_scan = Path(scan_dir) if scan_dir else Path(base_dir) / rock_type / "images"
    resolved_dat = Path(dat_file) if dat_file else Path(base_dir) / rock_type / "stiffness.dat"
    return resolved_scan, resolved_dat


@dataclass
class TrainingConfig:
    """Manuscript training hyperparameters and I/O paths for 3D CNN models."""

    rock_type: str = "B1"
    scan_dir: Optional[str] = None
    dat_file: Optional[str] = None
    scan_shape: Tuple[int, int, int] = (75, 75, 75)
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-3
    train_ratio: float = 0.8
    early_stop: bool = True
    stop_option: str = "test"
    loss_avg_step: int = 10
    homogenization: bool = False
    hs_bound: bool = False
    benchmark_model: bool = False
    phases: PhaseProperties = field(default_factory=PhaseProperties)
    model_dir: str = "model"
    model_name: str = "cnn3d_rock"
    figures_dir: str = "figures"
    key: Optional[str] = None
    seed: int = 2025

    @property
    def model_key(self) -> str:
        """Canonical key identifying the target formulation."""
        if self.key is not None:
            return self.key
        return resolve_model_key(
            homogenization=self.homogenization,
            hs_bound=self.hs_bound,
            benchmark_model=self.benchmark_model,
        )

    @property
    def mode(self) -> str:
        """Network mode ('stiffness', 'moduli', or 'hs_bound')."""
        if self.homogenization:
            return "moduli"
        if self.hs_bound:
            return "hs_bound"
        return "stiffness"


@dataclass
class EvalConfig:
    """Configuration for CNN-HHM large-volume upscaling evaluation."""

    rock_type: str = "B1"
    largecube_size: int = 300
    fullrock_size: int = 900
    scan_shape: Tuple[int, int, int] = (75, 75, 75)
    batch_size: int = 1
    homogenization: bool = False
    hs_bound: bool = False
    benchmark_model: bool = False
    mat_type: str = "auto"
    avg_scheme: str = "Hill"
    phases: PhaseProperties = field(default_factory=PhaseProperties)
    scan_dir: Optional[str] = None
    dat_file: Optional[str] = None
    model_dir: str = "model"
    model_name: str = "cnn3d_rock"
    med_stiff_dir: str = "data_hhm"
    result_dir: str = "data"
    figures_dir: str = "figures"
    seed: int = 2025

    @property
    def model_key(self) -> str:
        """Canonical model key matching checkpoint and output file names."""
        return resolve_model_key(
            homogenization=self.homogenization,
            hs_bound=self.hs_bound,
            benchmark_model=self.benchmark_model,
        )

    @property
    def resolved_mat_type(self) -> str:
        """Select anisotropic HHM for Model 1 and isotropic HHM for Models 2, 3, and Benchmark 1."""
        if self.mat_type != "auto":
            return self.mat_type
        return "anisotropic" if self.model_key == "stiffness" else "isotropic"
