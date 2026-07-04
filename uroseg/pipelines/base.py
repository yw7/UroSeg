from __future__ import annotations
import argparse
from pathlib import Path

from uroseg.models.base import SegModel, add_inference_args
from uroseg.tools.convert import contains_dicom, convert_dir, convert_file
from uroseg.tools.preview import preview_dir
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
        preview: bool = True,
    ) -> None:
        """Python API: predict into <output_dir>/seg/, then volume that folder."""
        output_dir = Path(output_dir)
        seg_dir = output_dir / "seg"
        seg_dir.mkdir(parents=True, exist_ok=True)
        input_path = _ensure_nifti_input(
            Path(input), output_dir, overwrite=True, quiet=True
        )
        if input_path.is_file():
            self.model.predict(input_path, seg_dir, fold=fold, device=device, iso=iso)
        else:
            self.model.predict_dir(
                input_path, seg_dir, fold=fold, device=device, iso=iso
            )
        volume_dir(
            seg_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=True,
            quiet=True,
        )
        if preview:
            self._write_preview(
                input_path, seg_dir, output_dir, overwrite=True, quiet=True
            )

    def _write_preview(
        self,
        img_input: Path | str,
        seg_dir: Path,
        output_dir: Path,
        *,
        overwrite: bool,
        quiet: bool,
        n_jobs: int = 1,
    ) -> None:
        """Render one axial, mid-segmentation contour JPG per case into <output_dir>/preview/."""
        preview_dir(
            img_input,
            output_dir / "preview",
            seg_dir=seg_dir,
            orient="ax",
            sliceloc=0.5,
            sliceloc_seg=True,
            contour=True,
            overwrite=overwrite,
            quiet=quiet,
            n_jobs=n_jobs,
        )

    def run_cli(self, args) -> None:
        """CLI: args.out is the pipeline output dir; redirected to <out>/seg/
        before delegating to model.predict_cli (same Namespace, same flags)."""
        output_dir = Path(args.out or ".")
        seg_dir = output_dir / "seg"
        seg_dir.mkdir(parents=True, exist_ok=True)
        args.img = str(
            _ensure_nifti_input(
                Path(args.img), output_dir, overwrite=args.overwrite, quiet=args.quiet
            )
        )
        img_input = args.img
        args.out = str(seg_dir)
        self.model.predict_cli(args)
        volume_dir(
            seg_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )
        if args.preview:
            self._write_preview(
                img_input,
                seg_dir,
                output_dir,
                overwrite=args.overwrite,
                quiet=args.quiet,
                n_jobs=args.max_workers,
            )

    @classmethod
    def cli_main(cls) -> None:
        """Entry point for each organ's pipeline CLI. Call as `MyPipeline.cli_main()`."""
        parser = argparse.ArgumentParser(
            prog=f"uroseg {cls.model.name}",
            description=f"{cls.model.description} — segment + compute volumes",
        )
        add_inference_args(parser)
        parser.add_argument(
            "--no-preview",
            action="store_false",
            dest="preview",
            default=True,
            help="Skip generating the preview/ folder "
            "(default: generate an axial mid-segmentation preview per case)",
        )
        args = parser.parse_args()
        cls().run_cli(args)
