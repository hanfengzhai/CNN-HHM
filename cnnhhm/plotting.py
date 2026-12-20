"""Unified publication plotting module and CLI for CNN-HHM manuscript figures.

All figures are rendered headlessly using Figure and FigureCanvasAgg with a
consistent serif/Computer-Modern aesthetic, pure black typography, and zero
hardcoded result tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import torch
from torch.utils.data import DataLoader

from cnnhhm.config import (
    MODEL_KEYS,
    MODEL_LABELS,
    PhaseProperties,
    ROCK_TYPES,
    TrainingConfig,
    resolve_checkpoint_path,
    resolve_rock_dataset_paths,
)
from cnnhhm.data import RockDataIO, RockDataset
from cnnhhm.elasticity import ElasticityCalculator


class ManuscriptPlotter:
    """Generate manuscript figures directly from saved .npy/.npz arrays or model checkpoints."""

    FONT_PT: float = 12.0
    INK: str = "#000000"
    MODEL_COLORS: Dict[str, str] = {
        "stiffness": "tab:red",
        "moduli": "darkred",
        "hs_bound": "darkblue",
        "benchmark_hs_bound": "tab:blue",
    }
    MODEL_STYLES: Dict[str, str] = {
        "stiffness": "-.",
        "moduli": "-",
        "hs_bound": "-",
        "benchmark_hs_bound": "-.",
    }

    def __init__(self, figures_dir: str | Path = "figures", dpi: int = 300) -> None:
        self.figures_dir = Path(figures_dir)
        self.dpi = int(dpi)

    @classmethod
    def _style_axis(cls, ax) -> None:
        """Apply uniform Computer Modern serif typography, pure black ink, and 4 visible spines."""
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(cls.INK)
            spine.set_linewidth(1.0)
        ax.tick_params(colors=cls.INK, labelsize=cls.FONT_PT, direction="in")
        ax.xaxis.label.set_color(cls.INK)
        ax.yaxis.label.set_color(cls.INK)
        ax.title.set_color(cls.INK)
        for text_obj in (
            [ax.xaxis.label, ax.yaxis.label, ax.title]
            + list(ax.get_xticklabels())
            + list(ax.get_yticklabels())
        ):
            text_obj.set_fontfamily("serif")
            text_obj.set_color(cls.INK)
        leg = ax.get_legend()
        if leg is not None:
            for text_obj in leg.get_texts():
                text_obj.set_fontfamily("serif")
                text_obj.set_color(cls.INK)

    @classmethod
    def _make_figure(cls, figsize: Tuple[float, float]) -> Tuple[Figure, FigureCanvasAgg]:
        fig = Figure(figsize=figsize, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        return fig, canvas

    @classmethod
    def _style_context(cls):
        return mpl.rc_context(
            {
                "font.family": "serif",
                "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
                "mathtext.fontset": "cm",
                "font.size": cls.FONT_PT,
                "axes.titlesize": cls.FONT_PT,
                "axes.labelsize": cls.FONT_PT,
                "xtick.labelsize": cls.FONT_PT,
                "ytick.labelsize": cls.FONT_PT,
                "legend.fontsize": cls.FONT_PT,
                "text.color": cls.INK,
                "axes.labelcolor": cls.INK,
                "xtick.color": cls.INK,
                "ytick.color": cls.INK,
            }
        )

    def _save_figure(self, fig: Figure, out_path: str | Path) -> Path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._style_context():
            fig.savefig(dest, dpi=self.dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        return dest

    def plot_single_loss_curve(
        self,
        train_loss: np.ndarray,
        test_loss: np.ndarray,
        out_path: str | Path,
    ) -> Path:
        """Save a single training/test MSE history plot."""
        fig, _ = self._make_figure((5.5, 4.5))
        ax = fig.add_subplot(1, 1, 1)
        epochs = np.arange(1, len(train_loss) + 1)
        ax.semilogy(epochs, train_loss, color="darkblue", lw=1.8, label="Train")
        ax.semilogy(epochs, test_loss, color="darkred", lw=1.8, ls="--", label="Test")
        ax.set_xlabel("Epoch", fontsize=self.FONT_PT)
        ax.set_ylabel("MSE loss", fontsize=self.FONT_PT)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
        self._style_axis(ax)
        fig.tight_layout()
        return self._save_figure(fig, out_path)

    def plot_stiffness_21_parity(
        self,
        truth_21: np.ndarray,
        pred_21: np.ndarray,
        out_path: str | Path,
    ) -> Path:
        """Save parity plot over the 21 independent Voigt stiffness components (Fig. 3a)."""
        r2 = ElasticityCalculator.r2_score(truth_21, pred_21)
        fig, _ = self._make_figure((5.2, 5.2))
        ax = fig.add_subplot(1, 1, 1)
        lo = float(min(np.min(truth_21), np.min(pred_21)))
        hi = float(max(np.max(truth_21), np.max(pred_21)))
        pad = 0.04 * (hi - lo) if hi > lo else 1.0
        lims = (lo - pad, hi + pad)
        ax.plot(lims, lims, color="darkred", ls="--", lw=1.5)
        ax.scatter(truth_21, pred_21, s=10, alpha=0.2, color="darkblue", edgecolors="none", label=rf"$R^2 = {r2:.3f}$")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$C_{ij}^{\mathrm{DNS}}$ [GPa]", fontsize=self.FONT_PT)
        ax.set_ylabel(r"$C_{ij}^{\mathrm{CNN}}$ [GPa]", fontsize=self.FONT_PT)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
        self._style_axis(ax)
        fig.tight_layout()
        return self._save_figure(fig, out_path)

    def plot_subcube_parity_with_hs(
        self,
        bulk_truth: np.ndarray,
        bulk_pred: np.ndarray,
        shear_truth: np.ndarray,
        shear_pred: np.ndarray,
        bulk_hs_bounds: Tuple[np.ndarray, np.ndarray],
        shear_hs_bounds: Tuple[np.ndarray, np.ndarray],
        out_path: str | Path,
        save_npz: bool = True,
    ) -> Path:
        """Save subcube K and G parity plots overlaid with analytical HS bounds."""
        order_k = np.argsort(bulk_truth)
        order_g = np.argsort(shear_truth)
        k_x = bulk_truth[order_k]
        k_lo = bulk_hs_bounds[0][order_k]
        k_hi = bulk_hs_bounds[1][order_k]
        g_x = shear_truth[order_g]
        g_lo = shear_hs_bounds[0][order_g]
        g_hi = shear_hs_bounds[1][order_g]

        r2_k = ElasticityCalculator.r2_score(bulk_truth, bulk_pred)
        r2_g = ElasticityCalculator.r2_score(shear_truth, shear_pred)

        fig, _ = self._make_figure((9.4, 4.6))
        axes = fig.subplots(1, 2)
        specs = [
            (axes[0], bulk_truth, bulk_pred, k_x, k_lo, k_hi, r2_k, r"$K_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", r"$K_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]"),
            (axes[1], shear_truth, shear_pred, g_x, g_lo, g_hi, r2_g, r"$G_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", r"$G_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]"),
        ]
        for ax, xt, yp, hx, hlo, hhi, r2_val, xl, yl in specs:
            lo = float(min(np.min(xt), np.min(yp)))
            hi = float(max(np.max(xt), np.max(yp)))
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            lims = (max(0.0, lo - pad), hi + pad)
            ax.plot(lims, lims, color="darkorange", ls="--", lw=1.4)
            ax.plot(hx, hlo, color="darkred", ls="-", lw=1.2, label="HS bounds")
            ax.plot(hx, hhi, color="darkred", ls="-", lw=1.2)
            ax.scatter(xt, yp, s=12, alpha=0.55, color="darkblue", edgecolors="none", label=rf"$R^2 = {r2_val:.3f}$")
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(xl, fontsize=self.FONT_PT)
            ax.set_ylabel(yl, fontsize=self.FONT_PT)
            ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
            self._style_axis(ax)

        fig.tight_layout()
        saved = self._save_figure(fig, out_path)
        if save_npz:
            np.savez(
                saved.with_suffix(".npz"),
                bulk_truth=bulk_truth,
                bulk_pred=bulk_pred,
                shear_truth=shear_truth,
                shear_pred=shear_pred,
                bulk_hs_lower_x=k_x,
                bulk_hs_lower_y=k_lo,
                bulk_hs_upper_x=k_x,
                bulk_hs_upper_y=k_hi,
                shear_hs_lower_x=g_x,
                shear_hs_lower_y=g_lo,
                shear_hs_upper_x=g_x,
                shear_hs_upper_y=g_hi,
            )
        return saved

    def plot_single_hhm_parity(
        self,
        k_dns: np.ndarray,
        k_cnn: np.ndarray,
        g_dns: np.ndarray,
        g_cnn: np.ndarray,
        out_path: str | Path,
    ) -> Path:
        """Save one rock/model CNN-HHM vs DNS-HHM parity plot for K and G."""
        fig, _ = self._make_figure((9.2, 4.5))
        axes = fig.subplots(1, 2)
        for ax, xt, yp, xl, yl in [
            (axes[0], k_dns, k_cnn, r"$K_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", r"$K_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]"),
            (axes[1], g_dns, g_cnn, r"$G_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", r"$G_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]"),
        ]:
            r2 = ElasticityCalculator.r2_score(xt, yp)
            rmse = ElasticityCalculator.rmse(xt, yp)
            lo = float(min(np.min(xt), np.min(yp)))
            hi = float(max(np.max(xt), np.max(yp)))
            pad = 0.08 * (hi - lo) if hi > lo else 0.5
            lims = (lo - pad, hi + pad)
            ax.plot(lims, lims, color="darkred", ls="--", lw=1.4)
            ax.scatter(xt, yp, s=24, color="darkblue", label=rf"$R^2 = {r2:.3f}$, $\mathrm{{RMSE}} = {rmse:.2f}$ GPa")
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(xl, fontsize=self.FONT_PT)
            ax.set_ylabel(yl, fontsize=self.FONT_PT)
            ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
            self._style_axis(ax)
        fig.tight_layout()
        return self._save_figure(fig, out_path)

    def plot_loss_summary_b1(
        self,
        loss_cache_dir: str | Path = "fig_B1",
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Rebuild Figure B.1 (B1 train and test loss evolution across Models 1-3 and Benchmark 1)."""
        cache_dir = Path(loss_cache_dir)
        fig, _ = self._make_figure((9.4, 4.4))
        ax_tr, ax_te = fig.subplots(1, 2, sharey=True)
        loaded_any = False

        for key in MODEL_KEYS:
            fp = cache_dir / f"loss_{key}.npy"
            if not fp.is_file():
                continue
            arr = np.load(fp, allow_pickle=True)
            if arr.ndim != 2 or arr.shape[0] < 2:
                continue
            tr_loss = np.asarray(arr[0], dtype=np.float64)
            te_loss = np.asarray(arr[1], dtype=np.float64)
            epochs = np.arange(1, tr_loss.size + 1)
            color = self.MODEL_COLORS[key]
            style = self.MODEL_STYLES[key]
            label = MODEL_LABELS[key]
            ax_tr.semilogy(epochs, tr_loss, color=color, ls=style, lw=1.8, label=label)
            ax_te.semilogy(epochs, te_loss, color=color, ls=style, lw=1.8, label=label)
            loaded_any = True

        if not loaded_any:
            raise FileNotFoundError(f"No loss_*.npy arrays found under {cache_dir}")

        ax_tr.set_xlabel("Epoch", fontsize=self.FONT_PT)
        ax_tr.set_ylabel("MSE loss", fontsize=self.FONT_PT)
        ax_tr.set_title("(a) Training loss", fontsize=self.FONT_PT)
        ax_tr.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)

        ax_te.set_xlabel("Epoch", fontsize=self.FONT_PT)
        ax_te.set_title("(b) Test loss", fontsize=self.FONT_PT)
        self._style_axis(ax_tr)
        self._style_axis(ax_te)
        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / "loss_summary_B1.png"
        return self._save_figure(fig, dest)

    def plot_subcube_moduli_comparison(
        self,
        npz_dir: str | Path = "figures",
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Rebuild Figure 4 (2x4 subcube K and G parity plots from saved .npz scatter caches)."""
        src_dir = Path(npz_dir)
        fig, _ = self._make_figure((13.6, 6.8))
        axes = fig.subplots(2, 4, sharex="row", sharey="row")

        for col, key in enumerate(MODEL_KEYS):
            npz_path = src_dir / f"cnn_moduli_scatter_{key}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing subcube scatter cache: {npz_path}")
            data = np.load(npz_path)
            ax_k, ax_g = axes[0, col], axes[1, col]

            r2_k = ElasticityCalculator.r2_score(data["bulk_truth"], data["bulk_pred"])
            ax_k.plot(data["bulk_hs_lower_x"], data["bulk_hs_lower_y"], color="darkred", lw=1.1, label="HS bounds")
            ax_k.plot(data["bulk_hs_upper_x"], data["bulk_hs_upper_y"], color="darkred", lw=1.1)
            ax_k.scatter(data["bulk_truth"], data["bulk_pred"], s=10, alpha=0.55, color="darkblue", edgecolors="none", label=rf"$R^2={r2_k:.3f}$")
            ax_k.plot([0, 40], [0, 40], ls="-.", color="darkorange", lw=1.4)
            ax_k.set_title(MODEL_LABELS[key], fontsize=self.FONT_PT)
            ax_k.set_xlabel(r"$K_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", fontsize=self.FONT_PT)
            if col == 0:
                ax_k.set_ylabel(r"$K_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]", fontsize=self.FONT_PT)
            ax_k.set_xlim(0, 40)
            ax_k.set_ylim(0, 40)
            ax_k.set_aspect("equal", adjustable="box")
            ax_k.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
            self._style_axis(ax_k)

            r2_g = ElasticityCalculator.r2_score(data["shear_truth"], data["shear_pred"])
            ax_g.plot(data["shear_hs_lower_x"], data["shear_hs_lower_y"], color="darkred", lw=1.1, label="HS bounds")
            ax_g.plot(data["shear_hs_upper_x"], data["shear_hs_upper_y"], color="darkred", lw=1.1)
            ax_g.scatter(data["shear_truth"], data["shear_pred"], s=10, alpha=0.55, color="darkblue", edgecolors="none", label=rf"$R^2={r2_g:.3f}$")
            ax_g.plot([0, 50], [0, 50], ls="-.", color="darkorange", lw=1.4)
            ax_g.set_xlabel(r"$G_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", fontsize=self.FONT_PT)
            if col == 0:
                ax_g.set_ylabel(r"$G_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]", fontsize=self.FONT_PT)
            ax_g.set_xlim(0, 50)
            ax_g.set_ylim(0, 50)
            ax_g.set_aspect("equal", adjustable="box")
            ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
            self._style_axis(ax_g)

        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / "eval_cnn_moduli_comparison.png"
        return self._save_figure(fig, dest)

    @staticmethod
    def resolve_hhm_array_path(
        result_dir: str | Path,
        rock_type: str,
        model_key: str,
        largecube_size: int,
        use_rock_subdir: Optional[bool] = None,
    ) -> Path:
        """Locate archived or newly generated CNN-HHM .npy evaluation array."""
        base = Path(result_dir)
        candidates: List[Path] = []
        if use_rock_subdir is True:
            search_dirs = [base / f"fine_tune_{rock_type}"]
        elif use_rock_subdir is False:
            search_dirs = [base]
        else:
            search_dirs = [base] if rock_type == "B1" else [base / f"fine_tune_{rock_type}", base]

        for folder in search_dirs:
            if not folder.is_dir():
                continue
            matches = sorted(
                folder.glob(f"cnn_hhm_moduli_{rock_type}_{model_key}_large{largecube_size}_full*.npy")
            )
            candidates.extend(matches)
        if not candidates:
            raise FileNotFoundError(
                f"No HHM result array found for rock={rock_type}, model={model_key}, size={largecube_size} under {base}"
            )
        return candidates[0]

    def plot_hhm_parity_grid(
        self,
        rock_type: str = "B1",
        largecube_size: int = 300,
        result_dir: str | Path = "data",
        use_rock_subdir: Optional[bool] = None,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Rebuild Figures 6-7 (2x4 CNN-HHM parity grid for K and G across all four models)."""
        bulk_pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
        shear_pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for key in MODEL_KEYS:
            fp = self.resolve_hhm_array_path(
                result_dir,
                rock_type,
                key,
                largecube_size,
                use_rock_subdir=use_rock_subdir,
            )
            bx, by, sx, sy = np.load(fp, allow_pickle=True)
            bulk_pairs.append((np.asarray(bx, dtype=np.float64), np.asarray(by, dtype=np.float64), MODEL_LABELS[key]))
            shear_pairs.append((np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64), MODEL_LABELS[key]))

        def _bounds(pairs: Sequence[Tuple[np.ndarray, np.ndarray, str]]) -> Tuple[float, float]:
            vals = np.concatenate([np.concatenate([p[0], p[1]]) for p in pairs])
            lo, hi = float(np.min(vals)), float(np.max(vals))
            pad = 0.08 * (hi - lo) if hi > lo else 0.5
            return lo - pad, hi + pad

        k_lims = _bounds(bulk_pairs)
        g_lims = _bounds(shear_pairs)

        fig, _ = self._make_figure((13.6, 6.8))
        axes = fig.subplots(2, 4, sharex="row", sharey="row")
        for col in range(4):
            ax_k = axes[0, col]
            kx, ky, title = bulk_pairs[col]
            r2_k = ElasticityCalculator.r2_score(kx, ky)
            rmse_k = ElasticityCalculator.rmse(kx, ky)
            ax_k.plot(k_lims, k_lims, color="darkred", ls="-.", lw=1.3)
            ax_k.scatter(kx, ky, s=22, color="darkblue", label=f"$R^2={r2_k:.3f}$\n$\\mathrm{{RMSE}}={rmse_k:.2f}$ GPa")
            ax_k.set_title(title, fontsize=self.FONT_PT)
            ax_k.set_xlabel(r"$K_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", fontsize=self.FONT_PT)
            if col == 0:
                ax_k.set_ylabel(r"$K_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]", fontsize=self.FONT_PT)
            ax_k.set_xlim(k_lims)
            ax_k.set_ylim(k_lims)
            ax_k.set_aspect("equal", adjustable="box")
            ax_k.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", handletextpad=0.35, fontsize=self.FONT_PT)
            self._style_axis(ax_k)

            ax_g = axes[1, col]
            gx, gy, _ = shear_pairs[col]
            r2_g = ElasticityCalculator.r2_score(gx, gy)
            rmse_g = ElasticityCalculator.rmse(gx, gy)
            ax_g.plot(g_lims, g_lims, color="darkred", ls="-.", lw=1.3)
            ax_g.scatter(gx, gy, s=22, color="darkblue", label=f"$R^2={r2_g:.3f}$\n$\\mathrm{{RMSE}}={rmse_g:.2f}$ GPa")
            ax_g.set_xlabel(r"$G_{\mathrm{eff}}^{\mathrm{DNS}}$ [GPa]", fontsize=self.FONT_PT)
            if col == 0:
                ax_g.set_ylabel(r"$G_{\mathrm{eff}}^{\mathrm{CNN}}$ [GPa]", fontsize=self.FONT_PT)
            ax_g.set_xlim(g_lims)
            ax_g.set_ylim(g_lims)
            ax_g.set_aspect("equal", adjustable="box")
            ax_g.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", handletextpad=0.35, fontsize=self.FONT_PT)
            self._style_axis(ax_g)

        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / f"cnn_hhm_{rock_type}_large{largecube_size}.png"
        return self._save_figure(fig, dest)

    def compute_cross_rock_metrics(
        self,
        result_dir: str | Path = "data",
        rocks: Sequence[str] = ROCK_TYPES,
        sizes: Sequence[int] = (300, 600),
    ) -> Dict[int, Dict[str, Dict[str, Dict[str, float]]]]:
        """Compute live R^2 and RMSE tables across all rocks, sizes, and models (Tables B.2-B.5)."""
        summary: Dict[int, Dict[str, Dict[str, Dict[str, float]]]] = {}
        for size in sizes:
            summary[size] = {}
            for rock in rocks:
                summary[size][rock] = {}
                for key in MODEL_KEYS:
                    fp = self.resolve_hhm_array_path(result_dir, rock, key, size)
                    bx, by, sx, sy = np.load(fp, allow_pickle=True)
                    summary[size][rock][key] = {
                        "r2_k": ElasticityCalculator.r2_score(bx, by),
                        "r2_g": ElasticityCalculator.r2_score(sx, sy),
                        "rmse_k": ElasticityCalculator.rmse(bx, by),
                        "rmse_g": ElasticityCalculator.rmse(sx, sy),
                        "n": float(len(bx)),
                    }
        return summary

    def plot_cross_rock_rmse(
        self,
        result_dir: str | Path = "data",
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot live-computed cross-rock RMSE bars across 300^3 and 600^3 crops (zero hardcoded dicts)."""
        metrics = self.compute_cross_rock_metrics(result_dir=result_dir)
        rocks = list(ROCK_TYPES)
        rock_colors = ["darkblue", "darkred", "darkgreen", "darkorange", "dimgray"]
        x = np.arange(len(MODEL_KEYS))
        bar_w = 0.78 / len(rocks)
        offsets = (np.arange(len(rocks)) - (len(rocks) - 1) / 2.0) * bar_w

        fig, _ = self._make_figure((11.2, 8.2))
        axes = fig.subplots(2, 2, sharex=True, sharey="row")
        sizes = (300, 600)
        for row, (metric_key, ylabel) in enumerate(
            [("rmse_k", r"RMSE for $K$ [GPa]"), ("rmse_g", r"RMSE for $G$ [GPa]")]
        ):
            for col, size in enumerate(sizes):
                ax = axes[row, col]
                for idx, rock in enumerate(rocks):
                    vals = [metrics[size][rock][mk][metric_key] for mk in MODEL_KEYS]
                    ax.bar(
                        x + offsets[idx],
                        vals,
                        width=bar_w,
                        color=rock_colors[idx],
                        edgecolor=self.INK,
                        linewidth=0.7,
                        label=rock if (row == 0 and col == 0) else None,
                    )
                if row == 0:
                    ax.set_title(rf"Crop size ${size}^3$", fontsize=self.FONT_PT)
                else:
                    ax.set_xticks(x)
                    ax.set_xticklabels([MODEL_LABELS[k] for k in MODEL_KEYS], fontsize=self.FONT_PT)
                if col == 0:
                    ax.set_ylabel(ylabel, fontsize=self.FONT_PT)
                if row == 0 and col == 0:
                    ax.legend(ncol=3, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
                self._style_axis(ax)

        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / "cross_rock_rmse_summary.png"
        return self._save_figure(fig, dest)

    def plot_phi_rmse(
        self,
        rock_type: str = "B1",
        model_dir: str | Path = "model",
        scan_dir: Optional[str | Path] = None,
        dat_file: Optional[str | Path] = None,
        scan_shape: Tuple[int, int, int] = (75, 75, 75),
        batch_size: int = 8,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Rebuild Figure C.1: per-subcube Hill (K, G) RMSE vs porosity across all four models."""
        from cnnhhm.trainer import CnnTrainer

        s_dir, d_file = resolve_rock_dataset_paths(rock_type, scan_dir=scan_dir, dat_file=dat_file)
        x_arr, y_stiff, _fl, phi = RockDataIO.load_scans_and_labels(s_dir, d_file, scan_shape)
        truth_kg = np.array([ElasticityCalculator.effective_moduli(r.reshape(6, 6), "Hill") for r in y_stiff])

        series: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for key in MODEL_KEYS:
            ckpt = resolve_checkpoint_path(model_dir, rock_type, key)
            if not ckpt.is_file():
                continue
            cfg = TrainingConfig(
                rock_type=rock_type,
                scan_shape=scan_shape,
                batch_size=batch_size,
                homogenization=(key == "moduli"),
                hs_bound=(key in ("hs_bound", "benchmark_hs_bound")),
                benchmark_model=(key == "benchmark_hs_bound"),
                model_dir=str(model_dir),
                phases=PhaseProperties(),
            )
            trainer = CnnTrainer(cfg)
            trainer.build_model()
            trainer.load_checkpoint(ckpt)
            loader = DataLoader(RockDataset(x_arr, phi, truth_kg), batch_size=batch_size, shuffle=False)
            preds: List[np.ndarray] = []
            with torch.no_grad():
                for scans_b, poro_b, _ in loader:
                    out = trainer._forward_batch(scans_b.to(trainer.device), poro_b.to(trainer.device))
                    preds.append(out.cpu().numpy())
            pred_arr = np.concatenate(preds, axis=0)
            if key == "stiffness":
                pred_c = ElasticityCalculator.symmetrize_stiffness(pred_arr).reshape(-1, 6, 6)
                pred_kg = np.array([ElasticityCalculator.effective_moduli(c, "Hill") for c in pred_c])
            else:
                pred_kg = pred_arr
            rmse_sample = np.sqrt(np.mean((pred_kg - truth_kg) ** 2, axis=1))
            series[key] = (phi, rmse_sample)

        if not series:
            raise FileNotFoundError(f"No model checkpoints found for rock {rock_type} under {model_dir}")

        all_phi = np.concatenate([v[0] for v in series.values()])
        all_rmse = np.concatenate([v[1] for v in series.values()])
        pos = all_rmse[np.isfinite(all_rmse) & (all_rmse > 0)]
        x_pad = 0.03 * (float(np.max(all_phi)) - float(np.min(all_phi))) + 1e-9
        x_lims = (float(np.min(all_phi)) - x_pad, float(np.max(all_phi)) + x_pad)
        y_lims = (max(float(np.min(pos)) / 1.8, 1e-12), float(np.max(pos)) * 1.8)

        fig, _ = self._make_figure((7.8, 7.6))
        axes = fig.subplots(2, 2, sharex=True, sharey=True)
        for idx, key in enumerate(MODEL_KEYS):
            r, c = divmod(idx, 2)
            ax = axes[r, c]
            if key in series:
                p_vals, r_vals = series[key]
                ax.scatter(p_vals, r_vals, s=14, alpha=0.65, color="darkblue", edgecolors="none")
            ax.set_yscale("log")
            ax.set_xlim(x_lims)
            ax.set_ylim(y_lims)
            ax.set_title(MODEL_LABELS[key], fontsize=self.FONT_PT)
            if r == 1:
                ax.set_xlabel(r"Porosity $\phi$", fontsize=self.FONT_PT)
            if c == 0:
                ax.set_ylabel("Subcube RMSE [GPa]", fontsize=self.FONT_PT)
            self._style_axis(ax)

        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / f"phi_rmse_{rock_type}.png"
        return self._save_figure(fig, dest)

    def plot_rock_slices(
        self,
        rock_root: str | Path,
        size: int = 900,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot representative middle 2D slices for all five sandstones (Fig. B.2)."""
        root = Path(rock_root)
        fig, _ = self._make_figure((13.0, 3.0))
        axes = fig.subplots(1, len(ROCK_TYPES))
        mid = size // 2
        for ax, rock in zip(axes, ROCK_TYPES):
            raw_path = root / rock / f"size_{size}" / f"Rock_{size}.raw"
            if not raw_path.is_file():
                raise FileNotFoundError(f"Segmented rock scan not found: {raw_path}")
            vol = np.fromfile(raw_path, dtype=np.uint8).reshape((size, size, size))
            ax.imshow(vol[:, :, mid], cmap="gray", origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(rock, fontsize=self.FONT_PT)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("darkred")
                spine.set_linewidth(1.0)
        fig.tight_layout()
        dest = Path(out_path) if out_path else self.figures_dir / "rock_slices.png"
        return self._save_figure(fig, dest)

    def plot_rock_3d(
        self,
        raw_file: str | Path,
        shape: Tuple[int, int, int] = (900, 900, 900),
        dtype: str = "int8",
        mc_cap: int = 128,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Render a 3D binary digital rock volume with exact 1:1:1 physical cube aspect ratio."""
        from skimage.measure import marching_cubes
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        path = Path(raw_file)
        if not path.is_file():
            raise FileNotFoundError(f"Raw volume not found: {path}")
        vol = np.fromfile(path, dtype=getattr(np, dtype)).reshape(shape).astype(np.float32)
        stride = max(1, int(np.ceil(max(shape) / float(mc_cap))))
        sub = vol[::stride, ::stride, ::stride]
        verts, faces, *_ = marching_cubes(sub, level=0.5)

        fig, _ = self._make_figure((6.5, 6.5))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(verts[faces], facecolor="#c8b08a", edgecolor="none", linewidths=0))
        ax.set_xlim(float(verts[:, 0].min()), float(verts[:, 0].max()))
        ax.set_ylim(float(verts[:, 1].min()), float(verts[:, 1].max()))
        ax.set_zlim(float(verts[:, 2].min()), float(verts[:, 2].max()))
        ax.set_box_aspect((1.0, 1.0, 1.0))
        ax.set_xlabel(r"$x$", fontsize=self.FONT_PT)
        ax.set_ylabel(r"$y$", fontsize=self.FONT_PT)
        ax.set_zlabel(r"$z$", fontsize=self.FONT_PT)
        ax.view_init(elev=22, azim=45)
        dest = Path(out_path) if out_path else self.figures_dir / "B1_rock_3d.png"
        return self._save_figure(fig, dest)

    def format_cross_rock_tables(self, result_dir: str | Path = "data") -> str:
        """Format live Tables B.2-B.5 (R^2 and RMSE) as plain Markdown tables."""
        metrics = self.compute_cross_rock_metrics(result_dir=result_dir)
        blocks: List[str] = []
        for size in (300, 600):
            blocks.append(f"### Crop size {size}^3: R^2 (K / G)")
            blocks.append("| Rock | Model 1 | Model 2 | Model 3 | Benchmark 1 |")
            blocks.append("| --- | :---: | :---: | :---: | :---: |")
            for rock in ROCK_TYPES:
                cells = [
                    f"{metrics[size][rock][k]['r2_k']:.3f} / {metrics[size][rock][k]['r2_g']:.3f}"
                    for k in MODEL_KEYS
                ]
                blocks.append(f"| {rock} | " + " | ".join(cells) + " |")
            blocks.append("")
            blocks.append(f"### Crop size {size}^3: RMSE in GPa (K / G)")
            blocks.append("| Rock | Model 1 | Model 2 | Model 3 | Benchmark 1 |")
            blocks.append("| --- | :---: | :---: | :---: | :---: |")
            for rock in ROCK_TYPES:
                cells = [
                    f"{metrics[size][rock][k]['rmse_k']:.2f} / {metrics[size][rock][k]['rmse_g']:.2f}"
                    for k in MODEL_KEYS
                ]
                blocks.append(f"| {rock} | " + " | ".join(cells) + " |")
            blocks.append("")
        return "\n".join(blocks)


def run_plotting_cli() -> None:
    """Unified command-line entry point for reproducing manuscript figures and tables."""
    parser = argparse.ArgumentParser(description="Generate CNN-HHM manuscript figures and tables.")
    parser.add_argument(
        "--figure",
        type=str,
        default="loss_b1",
        choices=["loss_b1", "parity_kg", "hhm_parity", "rock_summary", "tables", "phi_rmse", "rock_slices", "rock3d", "all"],
    )
    parser.add_argument("--rock_type", type=str, default="B1", choices=list(ROCK_TYPES))
    parser.add_argument("--largecube_size", type=int, default=300, choices=[300, 600])
    parser.add_argument("--loss_cache_dir", type=str, default="fig_B1")
    parser.add_argument("--result_dir", type=str, default="data")
    parser.add_argument("--figures_dir", type=str, default="figures")
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--rock_root", type=str, default=None)
    parser.add_argument("--raw_file", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plotter = ManuscriptPlotter(figures_dir=args.figures_dir, dpi=args.dpi)

    if args.figure == "loss_b1":
        out = plotter.plot_loss_summary_b1(args.loss_cache_dir, out_path=args.out)
        print(f"Saved {out}")
    elif args.figure == "parity_kg":
        out = plotter.plot_subcube_moduli_comparison(args.figures_dir, out_path=args.out)
        print(f"Saved {out}")
    elif args.figure == "hhm_parity":
        out = plotter.plot_hhm_parity_grid(
            rock_type=args.rock_type,
            largecube_size=args.largecube_size,
            result_dir=args.result_dir,
            out_path=args.out,
        )
        print(f"Saved {out}")
    elif args.figure == "rock_summary":
        out = plotter.plot_cross_rock_rmse(result_dir=args.result_dir, out_path=args.out)
        print(f"Saved {out}")
    elif args.figure == "tables":
        print(plotter.format_cross_rock_tables(result_dir=args.result_dir))
    elif args.figure == "phi_rmse":
        out = plotter.plot_phi_rmse(
            rock_type=args.rock_type,
            model_dir=args.model_dir,
            out_path=args.out,
        )
        print(f"Saved {out}")
    elif args.figure == "rock_slices":
        if not args.rock_root:
            raise SystemExit("--rock_root is required for --figure rock_slices.")
        out = plotter.plot_rock_slices(args.rock_root, out_path=args.out)
        print(f"Saved {out}")
    elif args.figure == "rock3d":
        if not args.raw_file:
            raise SystemExit("--raw_file is required for --figure rock3d.")
        out = plotter.plot_rock_3d(args.raw_file, out_path=args.out)
        print(f"Saved {out}")
    elif args.figure == "all":
        print(f"Saved {plotter.plot_loss_summary_b1(args.loss_cache_dir)}")
        print(f"Saved {plotter.plot_subcube_moduli_comparison(args.figures_dir)}")
        for size in (300, 600):
            print(f"Saved {plotter.plot_hhm_parity_grid('B1', size, args.result_dir)}")
        print(f"Saved {plotter.plot_cross_rock_rmse(args.result_dir)}")
        print(plotter.format_cross_rock_tables(args.result_dir))


if __name__ == "__main__":
    run_plotting_cli()
