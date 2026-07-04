from __future__ import annotations
from pathlib import Path

from uroseg.models.base import SegModel
from uroseg.tools.volume import volume_dir


class Pipeline:
    model: SegModel

    def run(
        self,
        input: Path | str,
        output_dir: Path | str,
        fold: int = 0,
        device: str = "cuda",
        iso: bool = False,
    ) -> None:
        """Python API: predict into <output_dir>/labels/, then volume that folder."""
        output_dir = Path(output_dir)
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        if Path(input).is_file():
            self.model.predict(input, labels_dir, fold=fold, device=device, iso=iso)
        else:
            self.model.predict_dir(input, labels_dir, fold=fold, device=device, iso=iso)
        volume_dir(
            labels_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=True,
            quiet=True,
        )
