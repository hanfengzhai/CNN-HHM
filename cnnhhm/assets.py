"""Split-archive assembler and unpacker for repository assets in anonymous_assets/."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile


class AssetUnpacker:
    """Assemble and unpack zip archives stored in anonymous_assets/."""

    ASSETS: Dict[str, str] = {
        "models": "CNN-HHM_models",
        "figures": "CNN-HHM_figures",
        "ot": "CNN-HHM_rock_data_OT",
        "size75_B1": "CNN-HHM_size75_B1",
        "size75_B2": "CNN-HHM_size75_B2",
        "size75_CG": "CNN-HHM_size75_CG",
        "size75_FB1": "CNN-HHM_size75_FB1",
        "size75_FB2": "CNN-HHM_size75_FB2",
    }

    def __init__(self, repo_root: str | Path) -> None:
        self.root = Path(repo_root).resolve()
        self.asset_dir = self.root / "anonymous_assets"

    @classmethod
    def resolve_keys(cls, assets: Sequence[str], rocks: Sequence[str]) -> List[str]:
        """Expand high-level asset aliases ('size75', 'all') into unique archive keys."""
        expanded: List[str] = []
        for item in assets:
            if item == "size75":
                expanded.extend(f"size75_{rock}" for rock in rocks)
            elif item == "all":
                expanded.extend(["models", "figures"])
                expanded.extend(f"size75_{rock}" for rock in rocks)
            else:
                expanded.append(item)
        unique: List[str] = []
        seen = set()
        for key in expanded:
            if key not in seen:
                unique.append(key)
                seen.add(key)
        return unique

    def list_status(self) -> List[Tuple[str, str, str]]:
        """Inspect availability of every registered archive under anonymous_assets/."""
        rows: List[Tuple[str, str, str]] = []
        for key, stem in self.ASSETS.items():
            whole = self.asset_dir / f"{stem}.zip"
            parts = sorted(self.asset_dir.glob(f"{stem}.zip.part*"))
            if whole.is_file():
                status = "zip"
            elif parts:
                status = f"{len(parts)} parts"
            else:
                status = "MISSING"
            rows.append((key, stem, status))
        return rows

    def _member_dest(self, member_name: str) -> Optional[Path]:
        norm = member_name.replace("\\", "/")
        if norm.endswith("/"):
            return None
        if norm.startswith("CNN-HHM/"):
            norm = norm[len("CNN-HHM/"):]
        if not norm or norm.startswith("..") or "/../" in norm:
            return None
        dest = (self.root / norm).resolve()
        try:
            dest.relative_to(self.root)
        except ValueError:
            return None
        return dest

    def _locate_archive(self, stem: str) -> Tuple[Path, List[Path]]:
        whole = self.asset_dir / f"{stem}.zip"
        if whole.is_file():
            return whole, []
        parts = sorted(self.asset_dir.glob(f"{stem}.zip.part*"))
        if not parts:
            raise FileNotFoundError(
                f"Missing archive for {stem!r} under {self.asset_dir}. "
                "Clone the full repository including anonymous_assets/."
            )
        return self.asset_dir / f"{stem}.zip", parts

    def _assemble(self, stem: str) -> Tuple[Path, bool]:
        zip_path, parts = self._locate_archive(stem)
        if not parts:
            return zip_path, False
        print(f"Assembling {zip_path.name} from {len(parts)} parts...")
        with zip_path.open("wb") as out:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out)
        return zip_path, True

    def unpack(self, key: str) -> None:
        """Assemble (if split) and extract a single registered archive into the repo root."""
        if key not in self.ASSETS:
            raise ValueError(f"Unknown asset key {key!r}. Use --list to inspect valid keys.")
        stem = self.ASSETS[key]
        zip_path, assembled = self._assemble(stem)
        try:
            print(f"Extracting {zip_path.name} into {self.root}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                for info in zf.infolist():
                    dest = self._member_dest(info.filename)
                    if dest is None:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out)
            print(f"Done: {key}")
        finally:
            if assembled and zip_path.is_file():
                zip_path.unlink()
