"""CNN-HHM: 3D CNN surrogates for hierarchical homogenization of digital rocks."""
from __future__ import annotations

import importlib
from typing import Any

from cnnhhm.config import (
    DEFAULT_PHASE_PROPERTIES,
    EvalConfig,
    MODEL_KEYS,
    MODEL_LABELS,
    PhaseProperties,
    ROCK_TYPES,
    TrainingConfig,
    resolve_checkpoint_path,
    resolve_model_key,
    resolve_rock_dataset_paths,
)

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "AssetUnpacker": ("cnnhhm.assets", "AssetUnpacker"),
    "CNN3D": ("cnnhhm.models", "CNN3D"),
    "CNN3D_BENCHMARK": ("cnnhhm.models", "CNN3D_BENCHMARK"),
    "CnnTrainer": ("cnnhhm.trainer", "CnnTrainer"),
    "ElasticityCalculator": ("cnnhhm.elasticity", "ElasticityCalculator"),
    "FftHomogenizer": ("cnnhhm.homogenize", "FftHomogenizer"),
    "HhmEvaluator": ("cnnhhm.evaluation", "HhmEvaluator"),
    "MLDRP": ("cnnhhm.trainer", "MLDRP"),
    "ManuscriptPlotter": ("cnnhhm.plotting", "ManuscriptPlotter"),
    "RockDataIO": ("cnnhhm.data", "RockDataIO"),
    "RockDataset": ("cnnhhm.data", "RockDataset"),
    "RuntimeBenchmarker": ("cnnhhm.evaluation", "RuntimeBenchmarker"),
    "compute_homogenized_stiffness": ("cnnhhm.homogenize", "compute_homogenized_stiffness"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'cnnhhm' has no attribute {name!r}")


__all__ = [
    "AssetUnpacker",
    "CNN3D",
    "CNN3D_BENCHMARK",
    "CnnTrainer",
    "DEFAULT_PHASE_PROPERTIES",
    "ElasticityCalculator",
    "EvalConfig",
    "FftHomogenizer",
    "HhmEvaluator",
    "MLDRP",
    "MODEL_KEYS",
    "MODEL_LABELS",
    "ManuscriptPlotter",
    "PhaseProperties",
    "ROCK_TYPES",
    "RockDataIO",
    "RockDataset",
    "RuntimeBenchmarker",
    "TrainingConfig",
    "__version__",
    "compute_homogenized_stiffness",
    "resolve_checkpoint_path",
    "resolve_model_key",
    "resolve_rock_dataset_paths",
]
