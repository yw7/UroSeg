from __future__ import annotations
import argparse
import functools
import math
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import nibabel.processing as nibp
import scipy.ndimage as ndi
from tqdm.contrib.concurrent import process_map

from uroseg.utils.image import Image, save_nifti_image, save_nifti_seg
from uroseg.utils.utils import add_common_args, collect_niftis, build_output_path


def _resample_label_mode(
    seg_nib: nib.Nifti1Image, ref_nib: nib.Nifti1Image
) -> np.ndarray:
    """Resample single-voxel landmarks: dilate each label, resample nearest, place at CoM."""
    seg_data = np.asanyarray(seg_nib.dataobj).round().astype(np.uint8)
    seg_zooms = np.array(seg_nib.header.get_zooms()[:3])
    ref_zooms = np.array(ref_nib.header.get_zooms()[:3])

    dilation_size = math.ceil(np.max(ref_zooms / seg_zooms))
    pad_width = int(dilation_size * math.ceil(np.max(seg_zooms / ref_zooms)))

    # Pad seg data and adjust affine
    seg_padded = np.pad(seg_data, pad_width)
    pad_offset = seg_nib.affine[:3, :3] @ np.array([pad_width] * 3)
    padded_affine = seg_nib.affine.copy()
    padded_affine[:3, 3] -= pad_offset
    seg_padded_nib = nib.Nifti1Image(seg_padded, padded_affine)

    # Dilate each label
    dilated = np.zeros_like(seg_padded)
    for lbl in np.unique(seg_padded):
        if lbl == 0:
            continue
        mask = seg_padded == lbl
        for _ in range(dilation_size):
            mask = ndi.binary_dilation(mask)
        dilated[mask] = lbl

    dilated_nib = nib.Nifti1Image(dilated, padded_affine)

    # Resample dilated seg to ref space (nearest)
    resampled_nib = nibp.resample_from_to(dilated_nib, ref_nib, order=0, cval=0)
    resampled = np.asanyarray(resampled_nib.dataobj).round().astype(np.uint8)

    # Pad ref for output, place each label at its center of mass
    ref_padded = np.pad(resampled, pad_width)
    output = np.zeros_like(ref_padded)
    for lbl in np.unique(resampled):
        if lbl == 0:
            continue
        coords = ndi.center_of_mass(resampled == lbl)
        idx = tuple(
            int(
                np.clip(
                    round(c) + pad_width, pad_width, ref_padded.shape[i] - pad_width - 1
                )
            )
            for i, c in enumerate(coords)
        )
        output[idx] = lbl

    # Remove padding
    s = slice(pad_width, -pad_width if pad_width > 0 else None)
    output = output[s, s, s]
    return output


def transform_seg2image(
    seg: Image, ref: Image, interpolation: str = "nearest"
) -> Image:
    seg_nib = nib.Nifti1Image(seg.data.astype(np.int32), seg.affine)
    ref_nib = nib.Nifti1Image(ref.data, ref.affine, ref.header)

    if interpolation == "nearest":
        resampled = nibp.resample_from_to(seg_nib, ref_nib, order=0, cval=0)
        data = np.asanyarray(resampled.dataobj).astype(seg.data.dtype)
        return Image(data=data, affine=resampled.affine, header=ref.header)

    elif interpolation == "linear":
        resampled = nibp.resample_from_to(seg_nib, ref_nib, order=1, cval=0)
        data = np.asanyarray(resampled.dataobj).astype(np.float32)
        return Image(data=data, affine=resampled.affine, header=ref.header)

    elif interpolation == "label":
        data = _resample_label_mode(seg_nib, ref_nib)
        return Image(data=data, affine=ref.affine, header=ref.header)

    else:
        raise ValueError(f"Unknown interpolation mode: {interpolation!r}")


def transform_seg2image_file(
    seg: Path | str,
    img: Path | str,
    output: Path | str,
    interpolation: str = "nearest",
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    seg_path, img_path, output_path = Path(seg), Path(img), Path(output)
    if not output_path.suffix:
        output_path = build_output_path(seg_path, output_path, out_prefix, out_suffix)
    seg_img = Image.load(seg_path)
    ref = Image.load(img_path)
    result = transform_seg2image(seg_img, ref, interpolation=interpolation)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if interpolation == "linear":
        save_nifti_image(result.data, result.affine, result.header, str(output_path))
    else:
        save_nifti_seg(result.data, result.affine, result.header, str(output_path))
    return output_path


def transform_seg2image_dir(
    seg_dir: Path | str,
    img_dir: Path | str,
    output_dir: Path | str,
    interpolation: str = "nearest",
    out_suffix: str = "",
    out_prefix: str = "",
    seg_suffix: str = "",
    seg_prefix: str = "",
    img_suffix: str = "",
    img_prefix: str = "",
    overwrite: bool = False,
    keep_structure: bool = True,
    n_jobs: int = 1,
) -> None:
    segs = collect_niftis(seg_dir, suffix=seg_suffix, prefix=seg_prefix)
    imgs = collect_niftis(img_dir, suffix=img_suffix, prefix=img_prefix)
    if len(segs) != len(imgs):
        print(f"Mismatch: {len(segs)} segs vs {len(imgs)} images.", file=sys.stderr)
        return
    base_dir = Path(seg_dir) if keep_structure else None
    out = Path(output_dir)
    pairs = [
        (s, i, build_output_path(s, out, out_prefix, out_suffix, base_dir))
        for s, i in zip(segs, imgs)
        if overwrite
        or not build_output_path(s, out, out_prefix, out_suffix, base_dir).exists()
    ]
    seg_paths = [p[0] for p in pairs]
    img_paths = [p[1] for p in pairs]
    out_paths = [p[2] for p in pairs]
    process_map(
        functools.partial(
            transform_seg2image_file, interpolation=interpolation, overwrite=overwrite
        ),
        seg_paths,
        img_paths,
        out_paths,
        max_workers=n_jobs,
        disable=False,
        desc="uroseg transform_seg2image",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resample segmentation to match reference image space."
    )
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument(
        "--img", "-i", required=True, help="Reference image file or folder"
    )
    parser.add_argument("--out", "-o", required=True, help="Output seg folder")
    parser.add_argument("--out-suffix", default="", help="Output seg filename suffix")
    parser.add_argument("--out-prefix", default="", help="Output seg filename prefix")
    parser.add_argument(
        "--seg-suffix",
        default="",
        help="Only process segs whose stem ends with this suffix",
    )
    parser.add_argument(
        "--seg-prefix",
        default="",
        help="Only process segs whose stem starts with this prefix",
    )
    parser.add_argument(
        "--img-suffix",
        default="",
        help="Only process images whose stem ends with this suffix",
    )
    parser.add_argument(
        "--img-prefix",
        default="",
        help="Only process images whose stem starts with this prefix",
    )
    parser.add_argument(
        "--interpolation",
        "-x",
        default="nearest",
        choices=["nearest", "linear", "label"],
        help="Interpolation method: nearest (default), linear, or label "
        "(for single-voxel landmarks — dilate→resample→place at CoM)",
    )
    add_common_args(parser)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write outputs flat into output dir; "
        "by default subdirectory structure is preserved",
    )
    args = parser.parse_args()

    segs = collect_niftis(args.seg, suffix=args.seg_suffix, prefix=args.seg_prefix)
    imgs = collect_niftis(args.img, suffix=args.img_suffix, prefix=args.img_prefix)

    if len(segs) != len(imgs):
        print(f"Mismatch: {len(segs)} segs vs {len(imgs)} images.", file=sys.stderr)
        sys.exit(1)

    base_dir = Path(args.seg) if not args.flat and Path(args.seg).is_dir() else None
    out_dir = Path(args.out)
    pairs = [
        (
            s,
            i,
            build_output_path(s, out_dir, args.out_prefix, args.out_suffix, base_dir),
        )
        for s, i in zip(segs, imgs)
        if args.overwrite
        or not build_output_path(
            s, out_dir, args.out_prefix, args.out_suffix, base_dir
        ).exists()
    ]
    seg_paths = [p[0] for p in pairs]
    img_paths = [p[1] for p in pairs]
    out_paths = [p[2] for p in pairs]
    process_map(
        functools.partial(
            transform_seg2image_file,
            interpolation=args.interpolation,
            overwrite=args.overwrite,
        ),
        seg_paths,
        img_paths,
        out_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc="uroseg transform_seg2image",
    )
