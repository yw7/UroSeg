from __future__ import annotations
from pathlib import Path

from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

_EXPECTED_TAGS = [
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


def test_tags_is_public_and_matches_expected():
    from uroseg.tools.dcminfo import TAGS

    assert set(TAGS) == set(_EXPECTED_TAGS)


def _make_dicom(path: Path, **tags) -> Path:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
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


def test_dcminfo_dir_creates_csv(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_dir
    import csv

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "a.dcm", PatientAge="045Y", Manufacturer="Acme")
    _make_dicom(input_dir / "b.dcm", PatientAge="050Y", Manufacturer="Acme")

    out_csv = tmp_path / "out.csv"
    dcminfo_dir(input_dir, out_csv, quiet=True)

    assert out_csv.exists()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2
    assert {row["FilePath"] for row in rows} == {"a.dcm", "b.dcm"}
    assert all(row["Manufacturer"] == "Acme" for row in rows)


def test_dcminfo_dir_nested_filepath_is_relative(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_dir
    import csv

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "patientA" / "study1" / "a.dcm", PatientAge="045Y")

    out_csv = tmp_path / "out.csv"
    dcminfo_dir(input_dir, out_csv, quiet=True)
    rows = list(csv.DictReader(out_csv.open()))
    assert rows[0]["FilePath"] == str(Path("patientA") / "study1" / "a.dcm")


def test_dcminfo_dir_skips_existing(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_dir

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "a.dcm", PatientAge="045Y")
    out_csv = tmp_path / "out.csv"
    out_csv.write_text("sentinel")
    dcminfo_dir(input_dir, out_csv, overwrite=False, quiet=True)
    assert out_csv.read_text() == "sentinel"


def test_dcminfo_dir_overwrites(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_dir

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "a.dcm", PatientAge="045Y")
    out_csv = tmp_path / "out.csv"
    out_csv.write_text("old content")
    dcminfo_dir(input_dir, out_csv, overwrite=True, quiet=True)
    assert out_csv.read_text() != "old content"


def test_dcminfo_dir_empty_writes_header_only(tmp_path):
    from uroseg.tools.dcminfo import dcminfo_dir

    input_dir = tmp_path / "empty"
    input_dir.mkdir()
    out_csv = tmp_path / "out.csv"
    dcminfo_dir(input_dir, out_csv, quiet=True)
    header = out_csv.read_text().splitlines()[0]
    assert header.split(",")[0] == "FilePath"
    assert "Manufacturer" in header


def test_dcminfo_cli_single_file_stdout(tmp_path, capsys):
    from uroseg.tools.dcminfo import main
    import sys

    path = _make_dicom(tmp_path / "a.dcm", PatientAge="045Y", Manufacturer="Acme")
    sys.argv = ["dcminfo", "--input", str(path)]
    main()
    out = capsys.readouterr().out
    assert "PatientAge: 045Y" in out
    assert "Manufacturer: Acme" in out


def test_dcminfo_cli_single_file_to_csv(tmp_path):
    from uroseg.tools.dcminfo import main
    import sys
    import csv

    path = _make_dicom(tmp_path / "a.dcm", PatientAge="045Y")
    out_csv = tmp_path / "out.csv"
    sys.argv = ["dcminfo", "--input", str(path), "--out", str(out_csv)]
    main()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1
    assert rows[0]["FilePath"] == "a.dcm"
    assert rows[0]["PatientAge"] == "045Y"


def test_dcminfo_cli_dir_to_csv(tmp_path):
    from uroseg.tools.dcminfo import main
    import sys
    import csv

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "a.dcm", PatientAge="045Y")
    out_csv = tmp_path / "out.csv"
    sys.argv = ["dcminfo", "--input", str(input_dir), "--out", str(out_csv), "--quiet"]
    main()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1


def test_dcminfo_cli_dir_without_out_exits_nonzero(tmp_path):
    from uroseg.tools.dcminfo import main
    import sys
    import pytest

    input_dir = tmp_path / "dicoms"
    _make_dicom(input_dir / "a.dcm", PatientAge="045Y")
    sys.argv = ["dcminfo", "--input", str(input_dir)]
    with pytest.raises(SystemExit):
        main()
