from __future__ import annotations
import argparse
import functools
from pathlib import Path

from tqdm.contrib.concurrent import process_map

from uroseg.tools.dcminfo import TAGS, dcminfo_file, find_dicom_files
from uroseg.utils.image import Image, is_loadable_file
from uroseg.utils.utils import add_common_args, strip_nifti_ext, write_csv

_CSV_FIELDNAMES = ["Output", "FilePath", *TAGS]


def _strip_source_ext(name: str) -> str:
    stripped = strip_nifti_ext(name)
    if stripped != name:
        return stripped
    return Path(name).stem


def _dicom_rows(item: Path, output_name: str) -> list[dict]:
    """Build metadata CSV rows for item, tagging each with the output it produced.

    Reuses dcminfo's own tag-reading functions so DICOM tags are never
    re-extracted with separate logic.
    """
    from pydicom.misc import is_dicom

    if item.is_dir():
        return [
            {
                "Output": output_name,
                "FilePath": str(f.relative_to(item)),
                **dcminfo_file(f),
            }
            for f in find_dicom_files(item)
        ]
    if not is_dicom(item):
        return []
    return [{"Output": output_name, "FilePath": item.name, **dcminfo_file(item)}]


def convert_file(
    input_path: Path | str,
    output: Path | str,
    out_suffix: str = "",
    out_prefix: str = "",
    out_csv: Path | str | None = None,
    overwrite: bool = False,
) -> Path:
    """Convert a single file, or a directory that is one DICOM series, to .nii.gz."""
    input_path, output_path = Path(input_path), Path(output)
    if not output_path.suffix:
        stem = (
            input_path.name
            if input_path.is_dir()
            else _strip_source_ext(input_path.name)
        )
        output_path = output_path / f"{out_prefix}{stem}{out_suffix}.nii.gz"

    if overwrite or not output_path.exists():
        img = Image.load(input_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)

    if out_csv is not None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        write_csv(
            _dicom_rows(input_path, output_path.name),
            Path(out_csv),
            fieldnames=_CSV_FIELDNAMES,
        )

    return output_path


def contains_dicom(path: Path | str) -> bool:
    """True if path is a DICOM file, or a directory containing any DICOM files."""
    from pydicom.misc import is_dicom

    path = Path(path)
    if path.is_file():
        return is_dicom(path)
    return len(find_dicom_files(path)) > 0


def _is_single_dicom_series(path: Path) -> bool:
    import SimpleITK as sitk

    series_ids = sitk.ImageSeriesReader().GetGDCMSeriesIDs(str(path))
    return len(series_ids) == 1


def _find_batch_items(input_dir: Path) -> list[Path]:
    return sorted(
        child
        for child in input_dir.iterdir()
        if child.is_dir() or is_loadable_file(child)
    )


def convert_dir(
    input_dir: Path | str,
    output_dir: Path | str,
    out_csv: Path | str | None = None,
    out_prefix: str = "",
    out_suffix: str = "",
    overwrite: bool = False,
    quiet: bool = False,
    n_jobs: int = 1,
) -> None:
    """Convert every item in input_dir to .nii.gz in output_dir.

    input_dir is treated as a single DICOM series if it is one; otherwise
    each top-level entry (subfolder or recognized file) is converted
    independently.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    items = (
        [input_dir]
        if _is_single_dicom_series(input_dir)
        else _find_batch_items(input_dir)
    )

    outputs = process_map(
        functools.partial(
            convert_file,
            output=output_dir,
            out_prefix=out_prefix,
            out_suffix=out_suffix,
            overwrite=overwrite,
        ),
        items,
        max_workers=n_jobs,
        disable=quiet,
        desc="uroseg convert",
    )

    if out_csv is not None:
        rows = [
            row
            for item, out in zip(items, outputs)
            for row in _dicom_rows(item, out.name)
        ]
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        write_csv(rows, Path(out_csv), fieldnames=_CSV_FIELDNAMES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert DICOM (series or file), nrrd/nhdr, or other supported "
        "formats to .nii.gz."
    )
    parser.add_argument("--input", "-i", required=True, help="Input file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output file or folder")
    parser.add_argument(
        "--out-csv", default=None, help="Write DICOM tag metadata to this CSV path"
    )
    parser.add_argument("--out-suffix", default="", help="Output filename suffix")
    parser.add_argument("--out-prefix", default="", help="Output filename prefix")
    add_common_args(parser)
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_dir() and not _is_single_dicom_series(input_path):
        convert_dir(
            input_path,
            args.out,
            out_csv=args.out_csv,
            out_prefix=args.out_prefix,
            out_suffix=args.out_suffix,
            overwrite=args.overwrite,
            quiet=args.quiet,
            n_jobs=args.max_workers,
        )
    else:
        convert_file(
            input_path,
            args.out,
            out_suffix=args.out_suffix,
            out_prefix=args.out_prefix,
            out_csv=args.out_csv,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
