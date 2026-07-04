from __future__ import annotations
from pathlib import Path

from uroseg.tools.dcminfo import TAGS, dcminfo_file, find_dicom_files
from uroseg.utils.image import Image
from uroseg.utils.utils import strip_nifti_ext, write_csv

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
        write_csv(
            _dicom_rows(input_path, output_path.name),
            Path(out_csv),
            fieldnames=_CSV_FIELDNAMES,
        )

    return output_path
