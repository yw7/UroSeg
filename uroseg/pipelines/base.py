from __future__ import annotations
import argparse
from pathlib import Path

from uroseg.models.base import SegModel, add_inference_args
from uroseg.tools.preview import preview_dir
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
        preview: bool = True,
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
        if preview:
            self._write_preview(
                input, labels_dir, output_dir, overwrite=True, quiet=True
            )

    def _write_preview(
        self,
        img_input: Path | str,
        labels_dir: Path,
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
            seg_dir=labels_dir,
            orient="ax",
            sliceloc=0.5,
            sliceloc_seg=True,
            contour=True,
            overwrite=overwrite,
            quiet=quiet,
            n_jobs=n_jobs,
        )

    def run_cli(self, args) -> None:
        """CLI: args.out is the pipeline output dir; redirected to <out>/labels/
        before delegating to model.predict_cli (same Namespace, same flags)."""
        output_dir = Path(args.out or ".")
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        img_input = args.img
        args.out = str(labels_dir)
        self.model.predict_cli(args)
        volume_dir(
            labels_dir,
            output_dir / f"{self.model.name}_volumes.csv",
            self.model.labels,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )
        if args.preview:
            self._write_preview(
                img_input,
                labels_dir,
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
