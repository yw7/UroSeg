from __future__ import annotations
import argparse
from pathlib import Path

from uroseg.models.base import SegModel, add_inference_args
from uroseg.tools.convert import contains_dicom, convert_dir, convert_file
from uroseg.tools.volume import volume_dir
from uroseg.utils.utils import collect_niftis

_NIFTI_EXTS = (".nii", ".nii.gz")


def _ensure_nifti_input(
    input_path: Path, output_dir: Path, overwrite: bool, quiet: bool
) -> Path:
    """Convert input to <output_dir>/nifti/ if it isn't nifti already.

    Returns the path to predict from. Writes <output_dir>/dicom_metadata.csv
    when the source contains DICOM.
    """
    nifti_dir = output_dir / "nifti"

    if input_path.is_file():
        if input_path.name.lower().endswith(_NIFTI_EXTS):
            return input_path
        csv_path = (
            output_dir / "dicom_metadata.csv" if contains_dicom(input_path) else None
        )
        return convert_file(
            input_path, nifti_dir, out_csv=csv_path, overwrite=overwrite
        )

    if collect_niftis(input_path):
        return input_path

    csv_path = output_dir / "dicom_metadata.csv" if contains_dicom(input_path) else None
    convert_dir(
        input_path, nifti_dir, out_csv=csv_path, overwrite=overwrite, quiet=quiet
    )
    return nifti_dir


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
        input_path = _ensure_nifti_input(
            Path(input), output_dir, overwrite=True, quiet=True
        )
        if input_path.is_file():
            self.model.predict(
                input_path, labels_dir, fold=fold, device=device, iso=iso
            )
        else:
            self.model.predict_dir(
                input_path, labels_dir, fold=fold, device=device, iso=iso
            )
        volume_dir(
            labels_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=True,
            quiet=True,
        )

    def run_cli(self, args) -> None:
        """CLI: args.out is the pipeline output dir; redirected to <out>/labels/
        before delegating to model.predict_cli (same Namespace, same flags)."""
        output_dir = Path(args.out or ".")
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        args.img = str(
            _ensure_nifti_input(
                Path(args.img), output_dir, overwrite=args.overwrite, quiet=args.quiet
            )
        )
        args.out = str(labels_dir)
        self.model.predict_cli(args)
        volume_dir(
            labels_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )

    @classmethod
    def cli_main(cls) -> None:
        """Entry point for each organ's pipeline CLI. Call as `MyPipeline.cli_main()`."""
        parser = argparse.ArgumentParser(
            prog=f"uroseg {cls.model.name}",
            description=f"{cls.model.description} — segment + compute volumes",
        )
        add_inference_args(parser)
        args = parser.parse_args()
        cls().run_cli(args)
