import locale

import numpy as np
import nibabel as nib
import pytest
import SimpleITK as sitk
from uroseg.utils.image import Image


@pytest.fixture(autouse=True)
def _restore_locale():
    """GDCM's DICOM writer mutates the process-wide C locale to "C" as a side
    effect, which breaks unrelated subprocess text-mode decoding in later
    tests (verified: uses locale.getpreferredencoding() for the default
    encoding). Restore whatever locale was active before each test."""
    original = locale.setlocale(locale.LC_ALL)
    yield
    locale.setlocale(locale.LC_ALL, original)


def test_load_returns_image(nifti_file):
    img = Image.load(nifti_file)
    assert isinstance(img.data, np.ndarray)
    assert img.data.shape == (20, 20, 20)
    assert img.affine.shape == (4, 4)


def test_load_nii_gz(nifti_file):
    img = Image.load(nifti_file)
    assert img.data[5, 5, 5] == 1


def test_save_roundtrip(nifti_file, tmp_path):
    img = Image.load(nifti_file)
    out = tmp_path / "out.nii.gz"
    img.save(out)
    assert out.exists()
    img2 = Image.load(out)
    np.testing.assert_array_equal(img.data, img2.data)


def test_save_creates_parent_dirs(nifti_file, tmp_path):
    img = Image.load(nifti_file)
    out = tmp_path / "nested" / "dir" / "out.nii.gz"
    img.save(out)
    assert out.exists()


def test_copy_is_independent(nifti_file):
    img = Image.load(nifti_file)
    img2 = img.copy()
    img2.data[0, 0, 0] = 99
    assert img.data[0, 0, 0] != 99


def test_reorient_ras(nifti_file):
    img = Image.load(nifti_file)
    reoriented = img.reorient("RAS")
    assert isinstance(reoriented, Image)
    assert reoriented.data.ndim == 3


def test_resample(nifti_file):
    img = Image.load(nifti_file)
    resampled = img.resample((2.0, 2.0, 2.0))
    assert isinstance(resampled, Image)
    assert resampled.data.ndim == 3


def test_bounding_box_label(nifti_file):
    img = Image.load(nifti_file)
    bb = img.bounding_box(label=1)
    assert bb is not None
    assert len(bb) == 3


def test_bounding_box_empty_returns_none(nifti_file):
    img = Image.load(nifti_file)
    bb = img.bounding_box(label=99)
    assert bb is None


def test_crop_to_seg_reduces_shape():
    data = np.zeros((30, 30, 30), dtype=np.int16)
    img = Image(data, np.eye(4), nib.Nifti1Header())
    seg_data = np.zeros((30, 30, 30), dtype=np.uint8)
    seg_data[10:20, 10:20, 10:20] = 1
    seg = Image(seg_data, np.eye(4), nib.Nifti1Header())
    cropped = img.crop_to_seg(seg)
    assert cropped.data.shape == (10, 10, 10)


def test_crop_to_seg_all_zero_returns_original():
    data = np.ones((20, 20, 20), dtype=np.int16)
    img = Image(data, np.eye(4), nib.Nifti1Header())
    seg = Image(np.zeros((20, 20, 20), dtype=np.uint8), np.eye(4), nib.Nifti1Header())
    cropped = img.crop_to_seg(seg)
    assert cropped.data.shape == (20, 20, 20)


def test_crop_to_seg_margin():
    data = np.zeros((30, 30, 30), dtype=np.int16)
    img = Image(data, np.eye(4), nib.Nifti1Header())
    seg_data = np.zeros((30, 30, 30), dtype=np.uint8)
    seg_data[10:20, 10:20, 10:20] = 1  # 10-voxel cube
    seg = Image(seg_data, np.eye(4), nib.Nifti1Header())
    cropped = img.crop_to_seg(seg, margin=2)
    assert cropped.data.shape == (14, 14, 14)


def test_crop_to_seg_updates_affine():
    data = np.zeros((30, 30, 30), dtype=np.int16)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    img = Image(data, affine, nib.Nifti1Header())
    seg_data = np.zeros((30, 30, 30), dtype=np.uint8)
    seg_data[5:10, 5:10, 5:10] = 1  # starts at voxel 5 → world coord 5*2=10mm
    seg = Image(seg_data, affine, nib.Nifti1Header())
    cropped = img.crop_to_seg(seg)
    assert cropped.affine[0, 3] == pytest.approx(10.0)
    assert cropped.affine[1, 3] == pytest.approx(10.0)
    assert cropped.affine[2, 3] == pytest.approx(10.0)


def test_as_canonical_returns_image():
    data = np.ones((10, 10, 10), dtype=np.int16)
    img = Image(data, np.eye(4), nib.Nifti1Header())
    canonical = img.as_canonical()
    assert isinstance(canonical, Image)
    assert canonical.data.ndim == 3
    assert canonical.data.shape == (10, 10, 10)


def _make_sitk_volume(tmp_path, filename, data, spacing, origin):
    """data must be given in SimpleITK's (z, y, x) array order."""
    img = sitk.GetImageFromArray(data)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    path = tmp_path / filename
    sitk.WriteImage(img, str(path))
    return path


def test_load_nrrd(tmp_path):
    data = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(np.int16)  # (z, y, x)
    path = _make_sitk_volume(
        tmp_path, "vol.nrrd", data, spacing=(0.5, 0.6, 2.0), origin=(1.0, 2.0, 3.0)
    )
    img = Image.load(path)
    assert img.data.shape == (4, 3, 2)  # (x, y, z)
    np.testing.assert_array_equal(img.data, data.transpose(2, 1, 0))
    assert img.header.get_zooms() == pytest.approx((0.5, 0.6, 2.0))
    assert img.affine[:3, 3] == pytest.approx((-1.0, -2.0, 3.0))  # LPS->RAS flips x,y


def test_load_nhdr(tmp_path):
    data = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(np.int16)
    path = _make_sitk_volume(
        tmp_path, "vol.nhdr", data, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)
    )
    img = Image.load(path)
    assert img.data.shape == (4, 3, 2)
    np.testing.assert_array_equal(img.data, data.transpose(2, 1, 0))


def test_load_2d_nrrd(tmp_path):
    """A genuinely 2D source (unlike DICOM, which GDCM always reports as 3D)
    exercises Image.load's ndim==2 padding branch."""
    data = np.arange(3 * 4).reshape(3, 4).astype(np.int16)  # (y, x)
    img_sitk = sitk.GetImageFromArray(data)
    img_sitk.SetSpacing((0.5, 0.6))
    img_sitk.SetOrigin((1.0, 2.0))
    path = tmp_path / "flat.nrrd"
    sitk.WriteImage(img_sitk, str(path))

    img = Image.load(path)
    assert img.data.shape == (4, 3, 1)  # (x, y, z=1)
    np.testing.assert_array_equal(img.data[:, :, 0], data.transpose(1, 0))
    assert img.header.get_zooms() == pytest.approx((0.5, 0.6, 1.0))
    assert img.affine[:3, 3] == pytest.approx((-1.0, -2.0, 0.0))


def test_load_dcm_single_file(tmp_path):
    """A single classic DICOM slice still reads back as a 3D SimpleITK image
    (depth 1) — GDCM always reports 3 dimensions for DICOM files."""
    data = np.arange(6 * 7).reshape(1, 7, 6).astype(np.int16)  # (z=1, y, x)
    vol = sitk.GetImageFromArray(data)
    vol.SetSpacing((0.5, 0.6, 2.0))
    vol.SetOrigin((1.0, 2.0, 3.0))
    sl = vol[:, :, 0]
    sl.SetMetaData(
        "0020|0032",
        "\\".join(str(v) for v in vol.TransformIndexToPhysicalPoint((0, 0, 0))),
    )
    sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
    sl.SetMetaData("0020|000e", "1.2.3.4.5")
    path = tmp_path / "slice.dcm"
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    writer.SetFileName(str(path))
    writer.Execute(sl)

    img = Image.load(path)
    assert img.data.shape == (6, 7, 1)
    np.testing.assert_array_equal(img.data[:, :, 0], data[0].transpose(1, 0))
    assert img.affine[:3, 3] == pytest.approx((-1.0, -2.0, 3.0))


def test_load_unsupported_extension_raises(tmp_path):
    path = tmp_path / "scan.xyz"
    path.write_text("not an image")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        Image.load(path)


def _write_dicom_series(tmp_path, folder_name, data, spacing, origin, series_uid):
    """data must be given in SimpleITK's (z, y, x) array order; writes one .dcm per z-slice."""
    vol = sitk.GetImageFromArray(data)
    vol.SetSpacing(spacing)
    vol.SetOrigin(origin)
    d = tmp_path / folder_name
    d.mkdir()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(vol.GetDepth()):
        sl = vol[:, :, i]
        sl.SetMetaData("0020|000e", series_uid)
        sl.SetMetaData("0020|0013", str(i))
        position = vol.TransformIndexToPhysicalPoint((0, 0, i))
        sl.SetMetaData("0020|0032", "\\".join(str(v) for v in position))
        sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
        writer.SetFileName(str(d / f"slice{i:03d}.dcm"))
        writer.Execute(sl)
    return d


def test_load_dicom_series_directory(tmp_path):
    data = np.random.randint(0, 1000, (5, 10, 12)).astype(np.int16)  # (z, y, x)
    d = _write_dicom_series(
        tmp_path,
        "series",
        data,
        spacing=(0.5, 0.6, 2.0),
        origin=(1.0, 2.0, 3.0),
        series_uid="1.2.3.4.5",
    )
    img = Image.load(d)
    assert img.data.shape == (12, 10, 5)  # (x, y, z)
    np.testing.assert_array_equal(img.data, data.transpose(2, 1, 0))
    assert img.header.get_zooms() == pytest.approx((0.5, 0.6, 2.0))
    assert img.affine[:3, 3] == pytest.approx((-1.0, -2.0, 3.0))


def test_load_directory_no_series_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No DICOM series found"):
        Image.load(empty)


def test_load_directory_multiple_series_raises(tmp_path):
    data = np.zeros((2, 4, 4), dtype=np.int16)
    d = tmp_path / "multi"
    d.mkdir()
    _write_dicom_series(d, "a", data, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), "1.1.1")
    # write the second series directly into the same folder as the first
    vol = sitk.GetImageFromArray(data)
    vol.SetSpacing((1.0, 1.0, 1.0))
    vol.SetOrigin((0.0, 0.0, 0.0))
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(vol.GetDepth()):
        sl = vol[:, :, i]
        sl.SetMetaData("0020|000e", "2.2.2")
        sl.SetMetaData("0020|0013", str(i))
        sl.SetMetaData(
            "0020|0032",
            "\\".join(str(v) for v in vol.TransformIndexToPhysicalPoint((0, 0, i))),
        )
        sl.SetMetaData("0020|0037", "1\\0\\0\\0\\1\\0")
        writer.SetFileName(str(d / "a" / f"other{i:03d}.dcm"))
        writer.Execute(sl)
    with pytest.raises(ValueError, match="Multiple DICOM series found"):
        Image.load(d / "a")


def test_is_loadable_file_recognizes_nibabel_ext(tmp_path):
    from uroseg.utils.image import is_loadable_file

    path = tmp_path / "a.nii.gz"
    path.write_text("x")
    assert is_loadable_file(path) is True


def test_is_loadable_file_recognizes_sitk_ext(tmp_path):
    from uroseg.utils.image import is_loadable_file

    path = tmp_path / "a.nrrd"
    path.write_text("x")
    assert is_loadable_file(path) is True


def test_is_loadable_file_recognizes_extensionless_dicom(tmp_path):
    from uroseg.utils.image import is_loadable_file
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    path = tmp_path / "noext"
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.save_as(str(path), enforce_file_format=True)

    assert is_loadable_file(path) is True


def test_is_loadable_file_rejects_unsupported(tmp_path):
    from uroseg.utils.image import is_loadable_file

    path = tmp_path / "readme.txt"
    path.write_text("not an image")
    assert is_loadable_file(path) is False
