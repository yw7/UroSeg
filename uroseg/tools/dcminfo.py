from __future__ import annotations
from pathlib import Path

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
