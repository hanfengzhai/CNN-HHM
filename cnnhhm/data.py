"""I/O helpers and PyTorch Dataset for 3D segmented rock scans and stiffness tables."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class RockDataset(Dataset):
    """PyTorch dataset yielding (scan_tensor, porosity_tensor, label_tensor)."""

    def __init__(
        self,
        scans: np.ndarray,
        porosities: Optional[np.ndarray],
        labels: np.ndarray,
    ) -> None:
        self.scans = scans
        self.porosities = porosities
        self.labels = labels

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, idx: int):
        scan = torch.tensor(self.scans[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.porosities is not None:
            poro = torch.tensor(self.porosities[idx], dtype=torch.float32)
            return scan, poro, label
        return scan, label


class RockDataIO:
    """Read, reorder, split, and write digital-rock .raw volumes and stiffness .dat tables."""

    _FILE_PATTERN = re.compile(r"#\s*file\s*=\s*(\S+)")
    _POROSITY_PATTERN = re.compile(r"porosity including skin\s*=\s*([\d.eE+-]+)")
    _ROCK_ID_PATTERN = re.compile(r"(Rock_[0-9]+_)(\d+)(\.raw)")

    @classmethod
    def load_labels(cls, dat_file: str | Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Optional[float]]]:
        """Parse a stiffness .dat table into {filename: 6x6 array} and {filename: porosity}."""
        path = Path(dat_file)
        if not path.is_file():
            raise FileNotFoundError(f"Stiffness label file not found: {path}")

        labels: Dict[str, np.ndarray] = {}
        porosities: Dict[str, Optional[float]] = {}
        lines = path.read_text(encoding="utf-8").splitlines()
        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            if line.startswith("# file"):
                match_file = cls._FILE_PATTERN.search(line)
                if not match_file:
                    idx += 1
                    continue
                filename = match_file.group(1).strip().strip(",")
                match_phi = cls._POROSITY_PATTERN.search(line)
                porosity_val = float(match_phi.group(1)) if match_phi else None

                tensor_rows: List[List[float]] = []
                cursor = idx + 1
                while cursor < len(lines) and len(tensor_rows) < 6:
                    row_text = lines[cursor].strip()
                    if row_text:
                        tensor_rows.append([float(tok) for tok in row_text.split()])
                    cursor += 1
                if len(tensor_rows) == 6:
                    labels[filename] = np.asarray(tensor_rows, dtype=np.float64)
                    porosities[filename] = porosity_val
                idx = cursor
            else:
                idx += 1
        return labels, porosities

    @classmethod
    def load_scans_and_labels(
        cls,
        scan_dir: str | Path,
        dat_file: str | Path,
        scan_shape: Tuple[int, int, int] = (75, 75, 75),
    ) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
        """Load matching binary .raw subcubes and 6x6 stiffness labels."""
        scan_path = Path(scan_dir)
        if not scan_path.is_dir():
            raise FileNotFoundError(f"Scan directory not found: {scan_path}")
        labels, porosity_dict = cls.load_labels(dat_file)

        expected_voxels = int(np.prod(scan_shape))
        x_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        poro_list: List[float] = []
        file_list: List[str] = []

        raw_files = sorted(p.name for p in scan_path.iterdir() if p.suffix == ".raw")
        for fname in raw_files:
            if fname not in labels:
                continue
            scan_data = np.fromfile(scan_path / fname, dtype=np.int8)
            if scan_data.size != expected_voxels:
                continue
            vol = scan_data.reshape(scan_shape)[np.newaxis, ...]
            x_list.append(vol)
            y_list.append(labels[fname].reshape(36))
            phi = porosity_dict[fname]
            poro_list.append(float(phi) if phi is not None else float(np.mean(vol == 0)))
            file_list.append(fname)

        if not x_list:
            raise ValueError(f"No matching .raw scans found in {scan_path} for {dat_file}.")
        return (
            np.asarray(x_list),
            np.asarray(y_list, dtype=np.float64),
            file_list,
            np.asarray(poro_list, dtype=np.float64),
        )

    @staticmethod
    def write_stiffness_dat(
        pred_stiffness: np.ndarray,
        out_file: str | Path,
        filenames: Optional[Sequence[str]] = None,
        porosities: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> Path:
        """Write an (N, 36) stiffness array to the standard .dat block format."""
        arr = np.asarray(pred_stiffness, dtype=np.float64)
        n_samples = arr.shape[0]
        names = list(filenames) if filenames is not None else [f"Rock_75_{i + 1}.raw" for i in range(n_samples)]
        poros = list(porosities) if porosities is not None else [(0.0, 0.0)] * n_samples
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for i in range(n_samples):
                mat = arr[i].reshape(6, 6)
                fh.write(
                    f"# file = {names[i]}, porosity including skin =  {poros[i][0]:.5f},  "
                    f"porosity excluding skin =  {poros[i][1]:.5f}\n\n"
                )
                for row in mat:
                    fh.write(" ".join(f"{val:12.4f}" for val in row) + "\n")
                fh.write("\n\n")
        return out_path

    @classmethod
    def read_ordered_stiffness_blocks(
        cls,
        file_path: str | Path,
    ) -> "OrderedDict[int, Dict[str, object]]":
        """Parse a stiffness .dat file and sort blocks numerically by Rock_<size>_<id>.raw."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Stiffness file not found: {path}")

        records: List[Tuple[int, str, List[List[float]]]] = []
        current_matrix: List[List[float]] = []
        current_id: Optional[int] = None
        current_header: Optional[str] = None

        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    if current_matrix and current_id is not None and current_header is not None:
                        records.append((current_id, current_header, current_matrix))
                        current_matrix = []
                        current_id = None
                        current_header = None
                    continue
                if line.lower().startswith("# file"):
                    current_header = line
                    match = cls._ROCK_ID_PATTERN.search(line)
                    current_id = int(match.group(2)) if match else None
                    continue
                cleaned = line.replace(",", " ").replace(";", " ")
                row: List[float] = []
                for token in cleaned.split():
                    try:
                        row.append(float(token))
                    except ValueError:
                        continue
                if row:
                    current_matrix.append(row)

        if current_matrix and current_id is not None and current_header is not None:
            records.append((current_id, current_header, current_matrix))

        records.sort(key=lambda item: item[0])
        ordered: "OrderedDict[int, Dict[str, object]]" = OrderedDict()
        for rock_id, header, mat in records:
            ordered[rock_id] = {
                "header": header,
                "stiffness_matrix": np.asarray(mat, dtype=np.float64),
            }
        return ordered

    @staticmethod
    def write_ordered_stiffness_blocks(
        rock_dict: "OrderedDict[int, Dict[str, object]]",
        output_file: str | Path,
    ) -> Path:
        """Write an ordered dictionary of stiffness blocks back to disk."""
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for data in rock_dict.values():
                header = str(data["header"])
                matrix = np.asarray(data["stiffness_matrix"], dtype=np.float64)
                fh.write(f"{header}\n\n")
                for row in matrix:
                    fh.write("   ".join(f"{val:10.4f}" for val in row) + "\n")
                fh.write("\n\n")
        return out_path

    @staticmethod
    def split_stiffness_file(
        input_path: str | Path,
        output_dir: str | Path,
        chunk_size: int = 64,
        target_size: int = 75,
    ) -> List[Path]:
        """Split a master stiffness .dat file into chunk files for coarse HHM solves."""
        in_path = Path(input_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Master stiffness file not found: {in_path}")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        blocks: List[List[str]] = []
        current: List[str] = []
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("# file"):
                    if current:
                        blocks.append(current)
                    current = [line]
                elif current and line.strip():
                    current.append(line)
        if current:
            blocks.append(current)

        written: List[Path] = []
        total = len(blocks)
        n_files = (total + chunk_size - 1) // chunk_size
        for idx in range(n_files):
            start = idx * chunk_size
            end = min(start + chunk_size, total)
            chunk_path = out_dir / f"stiffness_{target_size}_{idx + 1}.dat"
            with chunk_path.open("w", encoding="utf-8") as out:
                for block in blocks[start:end]:
                    out.write(block[0] + "\n")
                    out.writelines(block[1:])
                    out.write("\n\n")
            written.append(chunk_path)
        return written
