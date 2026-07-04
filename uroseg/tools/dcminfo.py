from __future__ import annotations
import argparse
from pathlib import Path

from tqdm import tqdm

from uroseg.utils.utils import add_common_args, write_csv

_TAGS = [
    "PatientAge",
    "PatientSex",
    "PatientWeight",
    "PatientSize",
    "Manufacturer",
    "ManufacturerModelName",
    "SoftwareVersions",
    "AngioFlag",
    "SliceThickness",
    "SpacingBetweenSlices",
    "EchoTime",
    "RepetitionTime",
    "FlipAngle",
    "PixelSpacing",
    "MagneticFieldStrength",
    "SeriesDescription",
    "ProtocolName",
    "PatientPosition",
    "BodyPartExamined",
]
_CSV_FIELDNAMES = ["FilePath", *_TAGS]


def dcminfo(ds) -> dict[str, str]:
    """Extract the common tags from an already-loaded pydicom Dataset."""
    return {tag: str(getattr(ds, tag)) if hasattr(ds, tag) else "" for tag in _TAGS}


def dcminfo_file(path: Path | str) -> dict[str, str]:
    """Read a single DICOM file and extract the common tags."""
    import pydicom

    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    return dcminfo(ds)


def find_dicom_files(input_dir: Path | str) -> list[Path]:
    """Recursively find DICOM files, sniffing every file regardless of extension."""
    from pydicom.misc import is_dicom

    input_dir = Path(input_dir)
    return sorted(p for p in input_dir.rglob("*") if p.is_file() and is_dicom(p))


def dcminfo_dir(
    input_dir: Path | str,
    output_csv: Path | str,
    overwrite: bool = False,
    quiet: bool = False,
) -> None:
    """Scan input_dir recursively for DICOM files and write one CSV row per file."""
    output_csv = Path(output_csv)
    if output_csv.exists() and not overwrite:
        return

    input_dir = Path(input_dir)
    files = find_dicom_files(input_dir)
    rows = [
        {"FilePath": str(f.relative_to(input_dir)), **dcminfo_file(f)}
        for f in tqdm(files, desc="uroseg dcminfo", disable=quiet)
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_csv, fieldnames=_CSV_FIELDNAMES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract common DICOM tags from file(s) into a CSV."
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input DICOM file or folder"
    )
    parser.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output CSV path (required for folder; prints to stdout for single file)",
    )
    add_common_args(parser)
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_dir():
        if not args.out:
            import sys

            print("--out is required when --input is a directory", file=sys.stderr)
            sys.exit(1)
        dcminfo_dir(input_path, args.out, overwrite=args.overwrite, quiet=args.quiet)
    else:
        tags = dcminfo_file(input_path)
        if args.out:
            write_csv(
                [{"FilePath": input_path.name, **tags}],
                Path(args.out),
                fieldnames=_CSV_FIELDNAMES,
            )
        else:
            for name, value in tags.items():
                print(f"{name}: {value}")


if __name__ == "__main__":
    main()
