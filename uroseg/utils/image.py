from __future__ import annotations
from pathlib import Path
import numpy as np
import nibabel as nib
import nibabel.orientations as nibo
import nibabel.processing as nibp

_NIBABEL_EXTS = (".nii.gz", ".nii", ".mgz", ".mgh")
_SITK_EXTS = (".nrrd", ".nhdr", ".dcm")
_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class Image:
    def __init__(self, data: np.ndarray, affine: np.ndarray, header):
        self.data = data
        self.affine = affine
        self.header = header

    @staticmethod
    def load(path: str | Path) -> Image:
        path = Path(path)
        if path.is_dir():
            return _load_dicom_series(path)
        name = path.name.lower()
        if name.endswith(_NIBABEL_EXTS):
            img = nib.load(str(path))
            return Image(
                data=np.asanyarray(img.dataobj),
                affine=img.affine.copy(),
                header=img.header,
            )
        if name.endswith(_SITK_EXTS):
            return _load_via_sitk(path)
        raise ValueError(
            f"Unsupported file extension for {path}. "
            f"Supported: {', '.join(_NIBABEL_EXTS + _SITK_EXTS)}."
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(self.data, self.affine, self.header), str(path))

    def copy(self) -> Image:
        return Image(self.data.copy(), self.affine.copy(), self.header.copy())

    def reorient(self, orientation: str = "RAS") -> Image:
        ornt_orig = nibo.io_orientation(self.affine)
        ornt_targ = nibo.axcodes2ornt(tuple(orientation))
        transform = nibo.ornt_transform(ornt_orig, ornt_targ)
        data = nibo.apply_orientation(self.data, transform)
        affine = self.affine @ nibo.inv_ornt_aff(transform, self.data.shape)
        return Image(data, affine, self.header)

    def resample(self, voxel_size: tuple) -> Image:
        nib_img = nib.Nifti1Image(self.data, self.affine, self.header)
        resampled = nibp.resample_to_output(nib_img, voxel_size)
        return Image(
            np.asanyarray(resampled.dataobj),
            resampled.affine,
            resampled.header,
        )

    def bounding_box(self, label: int = None) -> tuple | None:
        mask = self.data if label is None else (self.data == label)
        nonzero = np.argwhere(mask)
        if len(nonzero) == 0:
            return None
        mins = nonzero.min(axis=0)
        maxs = nonzero.max(axis=0)
        return tuple(slice(int(mn), int(mx) + 1) for mn, mx in zip(mins, maxs))

    def crop_to_seg(self, seg: "Image", margin: int = 0) -> "Image":
        seg_data = np.round(seg.data).astype(np.uint8)
        coords = np.argwhere(seg_data != 0)
        if len(coords) == 0:
            return self.copy()
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        shape = np.array(seg_data.shape)
        lo = np.maximum(mins - margin, 0)
        hi = np.minimum(maxs + margin, shape - 1)
        slices = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
        nib_img = nib.Nifti1Image(self.data, self.affine, self.header)
        cropped = nib_img.slicer[slices]
        return Image(np.asanyarray(cropped.dataobj), cropped.affine, cropped.header)

    def as_canonical(self) -> "Image":
        nib_img = nib.Nifti1Image(self.data, self.affine, self.header)
        canonical = nib.as_closest_canonical(nib_img)
        return Image(
            np.asanyarray(canonical.dataobj), canonical.affine, canonical.header
        )


def is_loadable_file(path: Path | str) -> bool:
    """True if Image.load can load this as a single file (not a directory)."""
    path = Path(path)
    if path.name.lower().endswith(_NIBABEL_EXTS + _SITK_EXTS):
        return True
    from pydicom.misc import is_dicom

    return is_dicom(path)


def _sitk_to_image(sitk_img) -> Image:
    """Convert a loaded SimpleITK image into our (data, affine, header) representation.

    SimpleITK arrays are (z, y, x) in LPS space; nibabel arrays are (x, y, z) in RAS+
    space. The affine conversion was validated by round-tripping a synthetic oblique
    NIfTI through both nibabel and SimpleITK and comparing the resulting affines and
    data arrays (exact match).
    """
    import SimpleITK as sitk

    ndim = sitk_img.GetDimension()  # DICOM readers always report 3 (depth 1 for a lone slice); nrrd/nhdr can be genuinely 2D
    data = sitk.GetArrayFromImage(sitk_img).transpose(*reversed(range(ndim)))
    direction = np.array(sitk_img.GetDirection()).reshape(ndim, ndim)
    spacing = np.array(sitk_img.GetSpacing())
    origin = np.array(sitk_img.GetOrigin())

    if ndim == 2:
        data = data[:, :, np.newaxis]
        direction3 = np.eye(3)
        direction3[:2, :2] = direction
        direction = direction3
        spacing = np.append(spacing, 1.0)
        origin = np.append(origin, 0.0)

    affine_lps = np.eye(4)
    affine_lps[:3, :3] = direction @ np.diag(spacing)
    affine_lps[:3, 3] = origin
    affine = _LPS_TO_RAS @ affine_lps

    header = nib.Nifti1Header()
    header.set_data_shape(data.shape)
    header.set_zooms(tuple(spacing))
    return Image(data, affine, header)


def _load_via_sitk(path: Path) -> Image:
    import SimpleITK as sitk

    return _sitk_to_image(sitk.ReadImage(str(path)))


def _load_dicom_series(dir_path: Path) -> Image:
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dir_path))
    if len(series_ids) == 0:
        raise ValueError(f"No DICOM series found in {dir_path}")
    if len(series_ids) > 1:
        raise ValueError(
            f"Multiple DICOM series found in {dir_path} ({len(series_ids)}); "
            "split them into separate folders before loading."
        )
    file_names = reader.GetGDCMSeriesFileNames(str(dir_path), series_ids[0])
    reader.SetFileNames(file_names)
    return _sitk_to_image(reader.Execute())


def save_nifti_image(data: np.ndarray, affine: np.ndarray, header, path) -> None:
    """Save a NIfTI image preserving integer dtype with overflow rescaling.

    If the array dtype is integer and the data values overflow the dtype range
    (can happen after float-space processing), linearly rescale to fit.
    Always sets qform and sform to affine.
    """
    dtype = data.dtype
    if np.issubdtype(dtype, np.integer):
        data = data.astype(np.float64)
        d_min, d_max = data.min(), data.max()
        info = np.iinfo(dtype)
        if d_min < info.min or d_max > info.max:
            rescaled = data * (info.max - info.min) / (d_max - d_min)
            data = rescaled - (rescaled.min() - info.min)
        data = data.astype(dtype)
    header = header.copy() if header is not None else nib.Nifti1Header()
    header.set_data_dtype(dtype)
    nib_img = nib.Nifti1Image(data, affine, header)
    nib_img.set_qform(affine)
    nib_img.set_sform(affine)
    nib.save(nib_img, path)


def save_nifti_seg(data: np.ndarray, affine: np.ndarray, header, path) -> None:
    """Save a segmentation as uint8, rounding first. Always sets qform/sform."""
    data = np.round(data).astype(np.uint8)
    header = header.copy() if header is not None else nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    nib_img = nib.Nifti1Image(data, affine, header)
    nib_img.set_qform(affine)
    nib_img.set_sform(affine)
    nib.save(nib_img, path)
