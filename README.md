# CNN-HHM

Source release for the CNN-HHM workflow: a lightweight 3D convolutional neural network surrogate inside hierarchical homogenization (HHM) for predicting effective elastic moduli of large digital rocks.

![CNN-HHM hierarchical homogenization workflow](docs/cnn_hhm_overview.png)

## Overview

Each segmented binary 900×900×900 digital rock (sandstones `B1`, `B2`, `CG`, `FB1`, `FB2`) is partitioned into non-overlapping 75³ subcubes. A shared 3D CNN predicts local subcube elasticity, and a coarse-scale FFT elasticity solver upscales the assembled subcubes to 300³ and 600³ rock volumes.

All three models share one convolutional feature extractor (3 Conv3D+ReLU+MaxPool3D blocks, 117,888 conv parameters) followed by a 256-unit fully connected layer (`93,312 → 256`) and a target-specific linear head:

| CLI Flag | Model | Output Target | Active Parameters |
| --- | --- | --- | ---: |
| (default) | Model 1 | Full 6×6 stiffness tensor C (36 entries, 21 independent) | 24,015,268 |
| `--homogenization` | Model 2 | Hill-averaged bulk and shear moduli (K, G) in GPa | 24,006,530 |
| `--hs_bound` | Model 3 | Hashin-Shtrikman normalized factors (f<sub>K</sub>, f<sub>G</sub>) mapped to (K, G) | 24,006,530 |
| `--hs_bound --benchmark_model` | Benchmark 1 | Prior BatchNorm/PReLU/Dropout HS-bound baseline | 990,260 |

Model 3 is recommended by default for its fast convergence and physics-informed Hashin-Shtrikman normalization. Model 2 is a direct (K, G) alternative with strong accuracy, and Model 1 is preferred when subcube anisotropy must be retained.

## Physical Constants and Solver Scope

Phase elastic properties match Table 1 of the manuscript:

| Phase | Young's modulus E [GPa] | Poisson's ratio ν [-] |
| --- | ---: | ---: |
| Mineral (quartz) | 95.29 | 0.059 |
| Pore (air) | 2.90×10⁻⁴ | 0.45 |

Subcube DNS stiffness labels were precomputed with GeoDict (no padding) and ship as `stiffness.dat` inside `anonymous_assets/`. Coarse-scale HHM upscaling is implemented in pure NumPy and SciPy (`cnnhhm/homogenize.py`, exposed via `fft_homogenization.py`).

## Setup

Python 3.9+ with PyTorch, NumPy, SciPy, Matplotlib, and tqdm:

```bash
git clone <this-repository-url>
cd CNN-HHM
pip install -e ".[dev]"
```

Or create the conda environment:

```bash
conda env create -f environment.yml
conda activate cnnhhm
```

## Unpack Shipped Assets

Pretrained checkpoints, manuscript figure caches, and 75³ training subcubes with DNS stiffness labels ship inside `anonymous_assets/` (split archives under 95 MB each):

```bash
# Inspect registered archives
python download_data.py --list

# Unpack pretrained checkpoints into model/*.pt
python download_data.py --assets models

# Unpack 75^3 subcubes and stiffness.dat for B1 (or omit --rocks for all 5 rocks)
python download_data.py --assets size75 --rocks B1

# Unpack figure caches
python download_data.py --assets figures
```

## Train and Evaluate

Training defaults match the manuscript protocol: 75³ subcubes, Adam (`lr=1e-3`), MSE loss, batch size 8, up to 100 epochs, 80%/20% train/test split, and early stopping when the 10-epoch moving average of the test loss increases.

```bash
# Train Model 3 (recommended) on B1
python train_cnn.py --rock_type B1 --hs_bound

# Train Model 2 (direct K, G) or Model 1 (full 6x6 stiffness)
python train_cnn.py --rock_type B1 --homogenization
python train_cnn.py --rock_type B1

# Evaluate a pretrained checkpoint without retraining
python train_cnn.py --rock_type B1 --hs_bound --no_train
```

Large-volume CNN-HHM evaluation on 300³ or 600³ crops (Model 1 uses anisotropic coarse HHM automatically, while Models 2, 3, and Benchmark 1 use isotropic coarse HHM):

```bash
python eval_cnn_hhm_moduli.py --rock_type B1 --largecube_size 300 --hs_bound
python eval_cnn_hhm_moduli.py --rock_type B1 --largecube_size 600 --hs_bound
```

Standalone coarse-scale FFT homogenization of any voxel stiffness table:

```bash
python fft_homogenization.py --input data/stiffness_B1_900_75.dat --mat_type anisotropic
```

Wall-clock timing breakdown (`t_tot = t_CNN + t_prep + t_HHM`, Table 3):

```bash
python scripts/benchmark_runtime.py --rock_type B1 --largecube_size 300
```

## Reproduce Manuscript Figures and Tables

All manuscript figures and cross-rock summary tables are rebuilt from saved arrays with no hardcoded metric tables:

```bash
# Figure B.1: B1 training and test loss curves (from fig_B1/)
python -m cnnhhm.plotting --figure loss_b1

# Figure 4: B1 subcube parity plots with HS bounds (from figures/)
python -m cnnhhm.plotting --figure parity_kg

# Figures 6-7: CNN-HHM parity plots for 300^3 and 600^3 crops (from data/)
python -m cnnhhm.plotting --figure hhm_parity --rock_type B1 --largecube_size 300

# Tables B.2-B.5: live R^2 and RMSE tables across all five rocks
python -m cnnhhm.plotting --figure tables

# Rebuild all repository-ready figures and print tables
python -m cnnhhm.plotting --figure all
```

## Testing

Run the fast CPU verification suite covering model architecture and parameter counts, exact elasticity equations, FFT homogenization, early stopping, saved array schemas, and double-blind checks:

```bash
pytest -v
```

## Repository Structure

| Path | Role |
| --- | --- |
| `cnnhhm/` | Modular Python package (config, elasticity, models, data, homogenize, trainer, evaluation, plotting, assets) |
| `download_data.py` | Unpack split archives from `anonymous_assets/` |
| `train_cnn.py` | Train or evaluate 3D CNN models on 75³ subcubes |
| `eval_cnn_hhm_moduli.py` | Run CNN-HHM upscaling on 300³ and 600³ crops |
| `fft_homogenization.py` | Standalone coarse-scale FFT elasticity homogenizer |
| `scripts/benchmark_runtime.py` | Measure CNN, preparation, and HHM wall-clock runtimes |
| `tests/` | Automated CPU verification suite (`pytest`) |
| `anonymous_assets/` | Shipped pretrained weights, figure caches, and 75³ training datasets |
| `data/`, `data_hhm/`, `fig_*/`, `figures/`, `ref_data/` | Archived evaluation arrays, loss curves, and reference files |
