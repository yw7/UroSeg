from __future__ import annotations
import locale
from pathlib import Path

import numpy as np
import nibabel as nib
import pytest
import SimpleITK as sitk


@pytest.fixture(autouse=True)
def _restore_locale():
    """GDCM's DICOM writer mutates the process-wide C locale to "C" as a side
    effect, which breaks unrelated subprocess text-mode decoding in later
    tests. Restore whatever locale was active before each test."""
    original = locale.setlocale(locale.LC_ALL)
    yield
    locale.setlocale(locale.LC_ALL, original)


def _make_nrrd(path: Path, data: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> Path:
    """data must be given in SimpleITK's (z, y, x) array order."""
    img = sitk.GetImageFromArray(data)
    img.SetSpacing(spacing)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))
    return path


def _make_dicom_slice(path: Path, data: np.ndarray, series_uid: str = "1.2.3") -> Path:
    """A single valid DICOM slice, readable by both SimpleITK and pydicom.

    data must be given in SimpleITK's (y, x) array order.
    """
    vol = sitk.GetImageFromArray(data[np.newaxis, ...])
    sl = vol[:, :, 0]
    sl.SetMetaData("0020|000e", series_uid)
    sl.SetMetaData("0020|0013", "0")
    sl.SetMetaData("0020|0032", "0\\0\\0")
    sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    writer.SetFileName(str(path))
    writer.Execute(sl)
    return path


def _write_dicom_series(
    folder: Path, data: np.ndarray, series_uid: str, z_positions=None
) -> Path:
    """data must be given in SimpleITK's (z, y, x) array order; one .dcm per z-slice.

    z_positions overrides the per-slice ImagePositionPatient z (default: uniform
    0, 1, 2, …); pass non-uniform values to provoke ITK's sampling warning.
    """
    vol = sitk.GetImageFromArray(data)
    folder.mkdir(parents=True, exist_ok=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(vol.GetDepth()):
        z = i if z_positions is None else z_positions[i]
        sl = vol[:, :, i]
        sl.SetMetaData("0020|000e", series_uid)
        sl.SetMetaData("0020|0013", str(i))
        sl.SetMetaData("0020|0032", f"0\\0\\{z}")
        sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
        writer.SetFileName(str(folder / f"slice{i:03d}.dcm"))
        writer.Execute(sl)
    return folder


def test_convert_file_nrrd_to_nifti(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out = convert_file(src, tmp_path / "out")

    assert out == tmp_path / "out" / "scan.nii.gz"
    assert out.exists()
    loaded = nib.load(str(out))
    np.testing.assert_array_equal(
        np.asanyarray(loaded.dataobj), data.transpose(2, 1, 0)
    )


def test_convert_file_single_dicom_slice(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.arange(5 * 6).reshape(5, 6).astype(np.int16)
    src = _make_dicom_slice(tmp_path / "slice.dcm", data)
    out = convert_file(src, tmp_path / "out")

    assert out == tmp_path / "out" / "slice.nii.gz"
    assert out.exists()


def test_convert_file_dicom_series_directory(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((3, 4, 5), dtype=np.int16)
    src = _write_dicom_series(tmp_path / "series_a", data, "1.1.1")
    out = convert_file(src, tmp_path / "out")

    assert out == tmp_path / "out" / "series_a.nii.gz"
    assert out.exists()


def test_convert_file_explicit_output_path(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((2, 2, 2), dtype=np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out = convert_file(src, tmp_path / "renamed.nii.gz")

    assert out == tmp_path / "renamed.nii.gz"
    assert out.exists()


def test_convert_file_skips_existing_by_default(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((2, 2, 2), dtype=np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sentinel = out_dir / "scan.nii.gz"
    sentinel.write_text("sentinel")

    out = convert_file(src, out_dir)
    assert out.read_text() == "sentinel"


def test_convert_file_overwrite(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((2, 2, 2), dtype=np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sentinel = out_dir / "scan.nii.gz"
    sentinel.write_text("sentinel")

    out = convert_file(src, out_dir, overwrite=True)
    assert out.read_bytes() != b"sentinel"


def test_convert_file_writes_metadata_csv_for_dicom(tmp_path):
    from uroseg.tools.convert import convert_file
    import csv

    data = np.arange(4 * 4).reshape(4, 4).astype(np.int16)
    src = _make_dicom_slice(tmp_path / "slice.dcm", data)
    out_csv = tmp_path / "meta.csv"

    convert_file(src, tmp_path / "out", out_csv=out_csv)

    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1
    assert rows[0]["Output"] == "slice.nii.gz"
    assert rows[0]["FilePath"] == "slice.dcm"


def test_convert_file_writes_header_only_csv_for_non_dicom(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((2, 2, 2), dtype=np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out_csv = tmp_path / "meta.csv"

    convert_file(src, tmp_path / "out", out_csv=out_csv)

    header = out_csv.read_text().splitlines()[0]
    assert header.split(",")[:2] == ["Output", "FilePath"]
    assert len(out_csv.read_text().splitlines()) == 1


def test_convert_file_creates_csv_parent_dir(tmp_path):
    from uroseg.tools.convert import convert_file

    data = np.zeros((2, 2, 2), dtype=np.int16)
    src = _make_nrrd(tmp_path / "scan.nrrd", data)
    out_csv = tmp_path / "sub" / "meta.csv"

    convert_file(src, tmp_path / "out", out_csv=out_csv)

    assert out_csv.exists()


def test_convert_dir_treats_series_directory_as_one_item(tmp_path):
    from uroseg.tools.convert import convert_dir

    data = np.zeros((3, 4, 5), dtype=np.int16)
    src = _write_dicom_series(tmp_path / "series_a", data, "1.1.1")
    out_dir = tmp_path / "out"

    convert_dir(src, out_dir)

    assert (out_dir / "series_a.nii.gz").exists()


def test_convert_dir_batch_of_mixed_items(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "batch"
    _write_dicom_series(
        batch / "patientA", np.zeros((2, 3, 3), dtype=np.int16), "2.2.2"
    )
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"

    convert_dir(batch, out_dir)

    assert (out_dir / "patientA.nii.gz").exists()
    assert (out_dir / "patientB.nii.gz").exists()


def test_convert_dir_ignores_unsupported_files(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "batch"
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    (batch / "readme.txt").write_text("not an image")
    out_dir = tmp_path / "out"

    convert_dir(batch, out_dir)

    assert list(out_dir.glob("*.nii.gz")) == [out_dir / "patientB.nii.gz"]


def test_convert_dir_combined_csv_has_provenance_and_skips_non_dicom(tmp_path):
    from uroseg.tools.convert import convert_dir
    import csv

    batch = tmp_path / "batch"
    _write_dicom_series(
        batch / "patientA", np.zeros((2, 3, 3), dtype=np.int16), "2.2.2"
    )
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "meta.csv"

    convert_dir(batch, out_dir, out_csv=out_csv)

    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2  # patientA has 2 dicom slices, patientB contributes 0 rows
    assert {r["Output"] for r in rows} == {"patientA.nii.gz"}


def test_convert_dir_recurses_into_nested_dicom_series(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "dcm"
    _write_dicom_series(
        batch / "ProstateX-0000" / "study1" / "series1",
        np.zeros((2, 3, 3), dtype=np.int16),
        "6.6.6",
    )
    out_dir = tmp_path / "out"

    convert_dir(batch, out_dir)

    assert (out_dir / "ProstateX-0000_study1_series1.nii.gz").exists()


def test_convert_dir_recurses_into_nested_loadable_files(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "batch"
    _make_nrrd(batch / "sub" / "scan.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"

    convert_dir(batch, out_dir)

    assert (out_dir / "sub_scan.nii.gz").exists()


def test_convert_dir_does_not_emit_slices_inside_a_series_dir(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "dcm"
    _write_dicom_series(
        batch / "ProstateX-0000" / "study1" / "series1",
        np.zeros((3, 3, 3), dtype=np.int16),
        "7.7.7",
    )
    out_dir = tmp_path / "out"

    convert_dir(batch, out_dir)

    assert list(out_dir.glob("*.nii.gz")) == [
        out_dir / "ProstateX-0000_study1_series1.nii.gz"
    ]


def test_convert_dir_csv_provenance_for_nested_series(tmp_path):
    from uroseg.tools.convert import convert_dir
    import csv

    batch = tmp_path / "dcm"
    _write_dicom_series(
        batch / "ProstateX-0000" / "study1" / "series1",
        np.zeros((2, 3, 3), dtype=np.int16),
        "8.8.8",
    )
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "meta.csv"

    convert_dir(batch, out_dir, out_csv=out_csv)

    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2  # two slices in the nested series
    assert {r["Output"] for r in rows} == {"ProstateX-0000_study1_series1.nii.gz"}


def test_convert_dir_records_nonuniform_warning_in_csv(tmp_path, capfd):
    from uroseg.tools.convert import convert_dir
    import csv

    batch = tmp_path / "dcm"
    _write_dicom_series(
        batch / "caseNU",
        np.zeros((3, 4, 5), dtype=np.int16),
        "9.9.9",
        z_positions=[0.0, 1.0, 5.0],
    )
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "meta.csv"

    # ITK writes its warning to the real fd 2; give the capture a real fd to grab.
    with capfd.disabled():
        results = convert_dir(batch, out_dir, out_csv=out_csv, quiet=True)

    assert (out_dir / "caseNU.nii.gz").exists()
    warnings = [w for r in results for w in r.warnings]
    assert any("Non uniform sampling" in w for w in warnings)
    rows = list(csv.DictReader(out_csv.open()))
    assert all("Non uniform sampling" in r["Warning"] for r in rows)


def test_convert_dir_uniform_series_has_empty_warning_column(tmp_path):
    from uroseg.tools.convert import convert_dir
    import csv

    batch = tmp_path / "dcm"
    _write_dicom_series(batch / "caseA", np.zeros((3, 4, 5), dtype=np.int16), "1.2.4")
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "meta.csv"

    convert_dir(batch, out_dir, out_csv=out_csv, quiet=True)

    rows = list(csv.DictReader(out_csv.open()))
    assert all(r["Warning"] == "" for r in rows)


def test_convert_dir_creates_csv_parent_dir(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "batch"
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "sub" / "meta.csv"

    convert_dir(batch, out_dir, out_csv=out_csv)

    assert out_csv.exists()


def test_convert_dir_skips_existing_items(tmp_path):
    from uroseg.tools.convert import convert_dir

    batch = tmp_path / "batch"
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sentinel = out_dir / "patientB.nii.gz"
    sentinel.write_text("sentinel")

    convert_dir(batch, out_dir)
    assert sentinel.read_text() == "sentinel"


def test_suppress_itk_warnings_disables_then_restores():
    import SimpleITK as sitk
    from uroseg.tools.convert import _suppress_itk_warnings

    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    with _suppress_itk_warnings():
        assert sitk.ProcessObject.GetGlobalWarningDisplay() is False
    assert sitk.ProcessObject.GetGlobalWarningDisplay() is True


def test_suppress_itk_warnings_restores_on_exception():
    import SimpleITK as sitk
    from uroseg.tools.convert import _suppress_itk_warnings

    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    with pytest.raises(RuntimeError):
        with _suppress_itk_warnings():
            raise RuntimeError("boom")
    assert sitk.ProcessObject.GetGlobalWarningDisplay() is True


def test_contains_dicom_true_for_dicom_file(tmp_path):
    from uroseg.tools.convert import contains_dicom

    src = _make_dicom_slice(tmp_path / "slice.dcm", np.zeros((3, 3), dtype=np.int16))
    assert contains_dicom(src) is True


def test_contains_dicom_true_for_series_directory(tmp_path):
    from uroseg.tools.convert import contains_dicom

    src = _write_dicom_series(
        tmp_path / "series_a", np.zeros((2, 3, 3), dtype=np.int16), "3.3.3"
    )
    assert contains_dicom(src) is True


def test_contains_dicom_false_for_nrrd(tmp_path):
    from uroseg.tools.convert import contains_dicom

    src = _make_nrrd(tmp_path / "scan.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    assert contains_dicom(src) is False


def test_contains_dicom_false_for_batch_dir_without_dicom(tmp_path):
    from uroseg.tools.convert import contains_dicom

    batch = tmp_path / "batch"
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    assert contains_dicom(batch) is False


def test_convert_cli_single_file(tmp_path):
    from uroseg.tools.convert import main
    import sys

    src = _make_nrrd(tmp_path / "scan.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"
    sys.argv = ["convert", "--input", str(src), "--out", str(out_dir)]
    main()
    assert (out_dir / "scan.nii.gz").exists()


def test_convert_cli_dicom_series_directory(tmp_path):
    from uroseg.tools.convert import main
    import sys

    src = _write_dicom_series(
        tmp_path / "series_a", np.zeros((2, 3, 3), dtype=np.int16), "4.4.4"
    )
    out_dir = tmp_path / "out"
    sys.argv = ["convert", "--input", str(src), "--out", str(out_dir)]
    main()
    assert (out_dir / "series_a.nii.gz").exists()


def test_convert_cli_batch_dir_with_csv(tmp_path):
    from uroseg.tools.convert import main
    import sys
    import csv

    batch = tmp_path / "batch"
    _write_dicom_series(
        batch / "patientA", np.zeros((2, 3, 3), dtype=np.int16), "5.5.5"
    )
    _make_nrrd(batch / "patientB.nrrd", np.zeros((2, 2, 2), dtype=np.int16))
    out_dir = tmp_path / "out"
    out_csv = tmp_path / "meta.csv"
    sys.argv = [
        "convert",
        "--input",
        str(batch),
        "--out",
        str(out_dir),
        "--out-csv",
        str(out_csv),
        "--quiet",
    ]
    main()
    assert (out_dir / "patientA.nii.gz").exists()
    assert (out_dir / "patientB.nii.gz").exists()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2
