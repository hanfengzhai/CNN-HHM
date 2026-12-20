"""Verify CNN3D and CNN3D_BENCHMARK shapes, parameter counts, and checkpoint keys."""
from __future__ import annotations

import pytest
import torch

from cnnhhm.models import CNN3D, CNN3D_BENCHMARK


def test_cnn3d_feature_shapes_and_table_b1_parameter_counts() -> None:
    model_stiff = CNN3D(rock_size=75, mode="stiffness")
    model_moduli = CNN3D(rock_size=75, mode="moduli")
    model_hs = CNN3D(rock_size=75, mode="hs_bound")

    x = torch.zeros(2, 1, 75, 75, 75)
    with torch.no_grad():
        c1 = model_stiff.pool1(torch.relu(model_stiff.conv1(x)))
        c2 = model_stiff.pool2(torch.relu(model_stiff.conv2(c1)))
        c3 = model_stiff.pool3(torch.relu(model_stiff.conv3(c2)))

    assert tuple(c1.shape) == (2, 8, 37, 37, 37)
    assert tuple(c2.shape) == (2, 32, 18, 18, 18)
    assert tuple(c3.shape) == (2, 128, 9, 9, 9)
    assert model_stiff.flattened_size == 128 * 9 * 9 * 9 == 93312

    assert model_stiff.conv_parameter_count() == 117888
    assert model_stiff.active_parameter_count() == 24015268
    assert model_moduli.active_parameter_count() == 24006530
    assert model_hs.active_parameter_count() == 24006530


def test_cnn3d_checkpoint_key_compatibility() -> None:
    model = CNN3D(rock_size=75, mode="hs_bound")
    expected_keys = {
        "conv1.weight", "conv1.bias",
        "conv2.weight", "conv2.bias",
        "conv3.weight", "conv3.bias",
        "fc1.weight", "fc1.bias",
        "fc2.weight", "fc2.bias",
        "fc3.weight", "fc3.bias",
    }
    assert set(model.state_dict().keys()) == expected_keys


def test_cnn3d_forward_modes_and_validation() -> None:
    x = torch.randn(2, 1, 16, 16, 16)
    phi = torch.tensor([0.15, 0.22], dtype=torch.float32)

    out_stiff = CNN3D(rock_size=16, mode="stiffness")(x)
    out_moduli = CNN3D(rock_size=16, mode="moduli")(x)
    out_hs = CNN3D(rock_size=16, mode="hs_bound")(x, phi)

    assert tuple(out_stiff.shape) == (2, 36)
    assert tuple(out_moduli.shape) == (2, 2)
    assert tuple(out_hs.shape) == (2, 2)

    with pytest.raises(ValueError, match="porosity tensor f1"):
        CNN3D(rock_size=16, mode="hs_bound")(x)


def test_benchmark_model_forward() -> None:
    bench = CNN3D_BENCHMARK(rock_size=75, mode="hs_bound").eval()
    assert bench._flatten_size == 8 * 9 * 9 * 9 == 5832
    assert bench.active_parameter_count() == 990260
    x = torch.zeros(2, 1, 75, 75, 75)
    phi = torch.tensor([0.1651, 0.2220], dtype=torch.float32)
    with torch.no_grad():
        out = bench(x, phi)
    assert tuple(out.shape) == (2, 2)
    assert torch.isfinite(out).all()
