from __future__ import annotations
import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from tqdm.contrib.concurrent import process_map

from uroseg.utils.image import Image, save_nifti_seg
from uroseg.utils.utils import (
    add_common_args,
    build_output_path,
    build_pairs,
    unzip2,
)


def _bbox_slices(mask: np.ndarray) -> tuple[slice, ...] | None:
    """Return the tightest bounding-box slices containing every True voxel in mask."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return tuple(slice(int(mn), int(mx) + 1) for mn, mx in zip(mins, maxs))


def nearest_label(
    data: np.ndarray,
    label: int,
    labels: list[int] | None = None,
) -> np.ndarray:
    """Reassign every voxel of *label* to the closest other non-zero label.

    Parameters
    ----------
    data:
        Integer label array (segmentation volume).
    label:
        Source label whose voxels get reassigned.
    labels:
        Candidate destination labels in priority order (first entry wins
        ties). Defaults to all other non-zero values present in *data*,
        sorted ascending.
    """
    mask_source = data == label
    if not mask_source.any():
        return data.copy()

    present = set(np.unique(data).tolist())
    if labels is None:
        candidates = sorted(v for v in present if v != label and v != 0)
    else:
        candidates = [v for v in labels if v in present]

    if not candidates:
        raise ValueError(f"No other non-zero labels found to map label {label} to")

    candidate_mask = np.isin(data, candidates)
    bbox = _bbox_slices(mask_source | candidate_mask)
    cropped = data[bbox]
    cropped_source = mask_source[bbox]

    best_dist = np.full(cropped.shape, np.inf, dtype=np.float64)
    best_label = np.zeros(cropped.shape, dtype=data.dtype)
    for candidate in candidates:
        dist = ndi.distance_transform_edt(cropped != candidate)
        improved = dist < best_dist
        best_dist[improved] = dist[improved]
        best_label[improved] = candidate

    result = data.copy()
    region = result[bbox]
    region[cropped_source] = best_label[cropped_source]
    return result


def nearest_label_file(
    seg: Path | str,
    output: Path | str,
    label: int,
    labels: list[int] | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    seg_path, output_path = Path(seg), Path(output)
    if not output_path.suffix:
        output_path = build_output_path(seg_path, output_path, out_prefix, out_suffix)
    img = Image.load(seg_path)
    try:
        img.data = nearest_label(img.data, label, labels=labels)
    except ValueError as e:
        print(f"Warning: {seg_path}: {e}", file=sys.stderr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti_seg(img.data, img.affine, img.header, str(output_path))
    return output_path


def nearest_label_dir(
    seg_dir: Path | str,
    output_dir: Path | str,
    label: int,
    labels: list[int] | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    seg_suffix: str = "",
    seg_prefix: str = "",
    overwrite: bool = False,
    keep_structure: bool = True,
    n_jobs: int = 1,
) -> None:
    pairs = build_pairs(
        seg_dir,
        output_dir,
        out_suffix,
        out_prefix,
        overwrite,
        suffix=seg_suffix,
        prefix=seg_prefix,
        keep_structure=keep_structure,
    )
    in_paths, out_paths = unzip2(pairs)
    process_map(
        functools.partial(
            nearest_label_file,
            label=label,
            labels=labels,
            overwrite=overwrite,
        ),
        in_paths,
        out_paths,
        max_workers=n_jobs,
        disable=False,
        desc="uroseg nearest_label",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reassign voxels of one label to the nearest other non-zero label."
    )
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output file or folder")
    parser.add_argument(
        "--label", "-l", required=True, type=int, help="Source label to reassign"
    )
    parser.add_argument(
        "--labels",
        "-L",
        nargs="+",
        type=int,
        default=None,
        help="Destination labels in priority order for tie-breaking "
        "(default: all other non-zero labels present, ascending)",
    )
    parser.add_argument("--out-suffix", default="", help="Output filename suffix")
    parser.add_argument("--out-prefix", default="", help="Output filename prefix")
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
        "--flat",
        action="store_true",
        help="Write outputs flat into output dir; "
        "by default subdirectory structure is preserved",
    )
    add_common_args(parser)
    args = parser.parse_args()

    pairs = build_pairs(
        args.seg,
        args.out,
        args.out_suffix,
        args.out_prefix,
        args.overwrite,
        suffix=args.seg_suffix,
        prefix=args.seg_prefix,
        keep_structure=not args.flat,
    )
    in_paths, out_paths = unzip2(pairs)
    process_map(
        functools.partial(
            nearest_label_file,
            label=args.label,
            labels=args.labels,
            overwrite=args.overwrite,
        ),
        in_paths,
        out_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc="uroseg nearest_label",
    )
