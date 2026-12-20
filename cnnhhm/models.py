"""3D CNN architectures matching manuscript Table B.1 and shipped checkpoints."""
from __future__ import annotations

from typing import Iterator, Optional

import torch
import torch.nn as nn

from cnnhhm.config import DEFAULT_PHASE_PROPERTIES, PhaseProperties
from cnnhhm.elasticity import ElasticityCalculator


class CNN3D(nn.Module):
    """Lightweight 3D CNN shared across Models 1, 2, and 3.

    Layer attribute names (conv1..pool3, fc1, fc2, fc3) match the shipped
    pretrained checkpoints so every saved state_dict loads with strict=True.
    """

    def __init__(
        self,
        rock_size: int = 75,
        mode: str = "hs_bound",
        E1: Optional[float] = None,
        nu1: Optional[float] = None,
        E2: Optional[float] = None,
        nu2: Optional[float] = None,
        f1: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if mode not in ("stiffness", "moduli", "hs_bound"):
            raise ValueError(
                f"Invalid CNN3D mode {mode!r}; expected 'stiffness', 'moduli', or 'hs_bound'."
            )
        self.mode = mode
        self.E1 = DEFAULT_PHASE_PROPERTIES.pore_E if E1 is None else float(E1)
        self.nu1 = DEFAULT_PHASE_PROPERTIES.pore_nu if nu1 is None else float(nu1)
        self.E2 = DEFAULT_PHASE_PROPERTIES.mineral_E if E2 is None else float(E2)
        self.nu2 = DEFAULT_PHASE_PROPERTIES.mineral_nu if nu2 is None else float(nu2)
        self.f1 = f1
        self.input_shape = (int(rock_size), int(rock_size), int(rock_size))

        self.conv1 = nn.Conv3d(1, 8, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(8, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool3d(2)
        self.conv3 = nn.Conv3d(32, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool3d(2)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, *self.input_shape)
            feat = self._extract_features(dummy)
            self.flattened_size = feat.numel() // feat.shape[0]

        self.fc1 = nn.Linear(self.flattened_size, 256)
        self.fc2 = nn.Linear(256, 36)
        self.fc3 = nn.Linear(256, 2)

    @property
    def phases(self) -> PhaseProperties:
        """Return elastic phase properties used for Hashin-Shtrikman mapping."""
        return PhaseProperties(
            pore_E=self.E1,
            pore_nu=self.nu1,
            mineral_E=self.E2,
            mineral_nu=self.nu2,
        )

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run the three Conv3D + ReLU + MaxPool3D blocks."""
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.pool3(torch.relu(self.conv3(x)))
        return x

    def conv_parameter_count(self) -> int:
        """Count trainable parameters in the shared convolutional extractor."""
        conv_layers = (self.conv1, self.conv2, self.conv3)
        return sum(p.numel() for layer in conv_layers for p in layer.parameters())

    def active_parameters(self) -> Iterator[nn.Parameter]:
        """Yield trainable parameters belonging to the active mode head and shared trunk."""
        active_head = self.fc2 if self.mode == "stiffness" else self.fc3
        for module in (self.conv1, self.conv2, self.conv3, self.fc1, active_head):
            yield from module.parameters()

    def active_parameter_count(self) -> int:
        """Count active trainable parameters matching manuscript Table B.1."""
        return sum(p.numel() for p in self.active_parameters())

    def forward(self, x: torch.Tensor, f1: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict either 36 stiffness entries (Model 1) or (K, G) in GPa (Models 2 and 3)."""
        features = self._extract_features(x)
        hidden = torch.relu(self.fc1(features.reshape(features.size(0), -1)))

        if self.mode == "stiffness":
            return self.fc2(hidden)
        if self.mode == "moduli":
            return self.fc3(hidden)
        if self.mode == "hs_bound":
            if f1 is None:
                raise ValueError("hs_bound mode requires per-sample porosity tensor f1.")
            norm_k, norm_g = self.fc3(hidden).split(1, dim=1)
            k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_torch(f1, self.phases)
            k_final = k_lo + norm_k * (k_hi - k_lo + 1e-8)
            g_final = g_lo + norm_g * (g_hi - g_lo + 1e-8)
            return torch.cat([k_final, g_final], dim=1)
        raise ValueError(f"Invalid mode {self.mode!r}.")


class CNN3D_BENCHMARK(nn.Module):
    """Benchmark 1 architecture (BatchNorm/PReLU/Dropout/AvgPool backbone with Tanh HS head)."""

    def __init__(
        self,
        dropout_prob: float = 0.5,
        rock_size: int = 75,
        mode: str = "hs_bound",
        E1: Optional[float] = None,
        nu1: Optional[float] = None,
        E2: Optional[float] = None,
        nu2: Optional[float] = None,
        f1: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if mode != "hs_bound":
            raise ValueError("CNN3D_BENCHMARK only supports mode='hs_bound'.")
        self.mode = mode
        self.E1 = DEFAULT_PHASE_PROPERTIES.pore_E if E1 is None else float(E1)
        self.nu1 = DEFAULT_PHASE_PROPERTIES.pore_nu if nu1 is None else float(nu1)
        self.E2 = DEFAULT_PHASE_PROPERTIES.mineral_E if E2 is None else float(E2)
        self.nu2 = DEFAULT_PHASE_PROPERTIES.mineral_nu if nu2 is None else float(nu2)
        self.f1 = f1
        self.input_shape = (int(rock_size), int(rock_size), int(rock_size))

        self.conv = nn.Sequential(
            nn.BatchNorm3d(1),
            nn.Conv3d(1, 64, 3, padding=1),
            nn.PReLU(),
            nn.Dropout3d(dropout_prob),
            nn.BatchNorm3d(64),
            nn.Conv3d(64, 64, 5, padding=2),
            nn.PReLU(),
            nn.AvgPool3d(2),
            nn.BatchNorm3d(64),
            nn.Conv3d(64, 32, 3, padding=1),
            nn.PReLU(),
            nn.AvgPool3d(2),
            nn.BatchNorm3d(32),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.PReLU(),
            nn.Dropout3d(dropout_prob),
            nn.BatchNorm3d(32),
            nn.Conv3d(32, 16, 3, padding=1),
            nn.PReLU(),
            nn.AvgPool3d(2),
            nn.BatchNorm3d(16),
            nn.Conv3d(16, 8, 3, padding=1),
            nn.PReLU(),
            nn.Dropout3d(dropout_prob),
            nn.BatchNorm3d(8),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, *self.input_shape)
            out = self.conv(dummy)
            self._flatten_size = out.numel() // out.shape[0]

        self.fc = nn.Sequential(
            nn.Linear(self._flatten_size, 64),
            nn.PReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout_prob),
            nn.Linear(64, 32),
            nn.PReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 2),
            nn.Tanh(),
        )

    @property
    def phases(self) -> PhaseProperties:
        """Return elastic phase properties used for Hashin-Shtrikman mapping."""
        return PhaseProperties(
            pore_E=self.E1,
            pore_nu=self.nu1,
            mineral_E=self.E2,
            mineral_nu=self.nu2,
        )

    def active_parameters(self) -> Iterator[nn.Parameter]:
        """Yield all trainable parameters of Benchmark 1."""
        return self.parameters()

    def active_parameter_count(self) -> int:
        """Count total trainable parameters in Benchmark 1."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, f1: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict (K, G) in GPa via HS-bound interpolation."""
        if f1 is None:
            raise ValueError("hs_bound mode requires per-sample porosity tensor f1.")
        hidden = self.conv(x).flatten(start_dim=1)
        norm_k, norm_g = self.fc(hidden).split(1, dim=1)
        k_lo, k_hi, g_lo, g_hi = ElasticityCalculator.hs_bounds_torch(f1, self.phases)
        k_final = k_lo + norm_k * (k_hi - k_lo + 1e-8)
        g_final = g_lo + norm_g * (g_hi - g_lo + 1e-8)
        return torch.cat([k_final, g_final], dim=1)
