from __future__ import annotations
from pathlib import Path

from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

_EXPECTED_TAGS = [
    "PatientAge", "PatientSex", "PatientWeight", "PatientSize",
    "Manufacturer", "ManufacturerModelName", "SoftwareVersions", "AngioFlag",
    "SliceThickness", "SpacingBetweenSlices", "EchoTime", "RepetitionTime",
    "FlipAngle", "PixelSpacing", "MagneticFieldStrength", "SeriesDescription",
    "ProtocolName", "PatientPosition", "BodyPartExamined",
]


def _make_dicom(path: Path, **tags) -> Path:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    for key, value in tags.items():
        setattr(ds, key, value)

    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_dcminfo_extracts_present_tags(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_file

    path = _make_dicom(
        tmp_path / "a.dcm", PatientAge="045Y", PatientSex="F", Manufacturer="Acme"
    )
    result = dcminfo_file(path)
    assert result["PatientAge"] == "045Y"
    assert result["PatientSex"] == "F"
    assert result["Manufacturer"] == "Acme"


def test_dcminfo_missing_tags_are_empty_string(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_file

    path = _make_dicom(tmp_path / "a.dcm", PatientAge="045Y")
    result = dcminfo_file(path)
    assert result["Manufacturer"] == ""
    assert result["EchoTime"] == ""


def test_dcminfo_multivalue_tags(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_file

    path = _make_dicom(
        tmp_path / "a.dcm", PixelSpacing=[0.5, 0.6], SoftwareVersions=["v1", "v2"]
    )
    result = dcminfo_file(path)
    assert result["PixelSpacing"] == "[0.5, 0.6]"
    assert result["SoftwareVersions"] == "['v1', 'v2']"


def test_dcminfo_returns_all_expected_columns(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_file

    path = _make_dicom(tmp_path / "a.dcm", PatientAge="045Y")
    result = dcminfo_file(path)
    assert set(result.keys()) == set(_EXPECTED_TAGS)


def test_find_dicom_files_recursive(tmp_path):
    from uroseg.tools.dcminfo import find_dicom_files

    _make_dicom(tmp_path / "sub" / "a.dcm", PatientAge="045Y")
    _make_dicom(tmp_path / "b.dcm", PatientAge="050Y")
    found = find_dicom_files(tmp_path)
    assert len(found) == 2


def test_find_dicom_files_extensionless(tmp_path):
    from uroseg.tools.dcminfo import find_dicom_files

    _make_dicom(tmp_path / "noext", PatientAge="045Y")
    found = find_dicom_files(tmp_path)
    assert len(found) == 1
    assert found[0].name == "noext"


def test_find_dicom_files_ignores_non_dicom(tmp_path):
    from uroseg.tools.dcminfo import find_dicom_files

    _make_dicom(tmp_path / "a.dcm", PatientAge="045Y")
    (tmp_path / "readme.txt").write_text("not dicom")
    found = find_dicom_files(tmp_path)
    assert len(found) == 1
