from __future__ import annotations
import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from PIL import Image as PILImage, ImageDraw, ImageFont

from uroseg.tools.average4d import average4d
from uroseg.tools.transform_seg2image import transform_seg2image
from uroseg.utils.batch import ItemResult, has_failures, run_map
from uroseg.utils.image import Image
from uroseg.utils.utils import (
    add_common_args,
    collect_niftis,
    match_by_stem,
    strip_nifti_ext,
)


def _parse_label_text(args_list: list[str]) -> dict[int, str]:
    if not args_list:
        return {}
    if len(args_list) == 1 and args_list[0].endswith(".json"):
        with open(args_list[0]) as f:
            return {int(k): str(v) for k, v in json.load(f).items()}
    return {int(p.split(":")[0]): p.split(":", 1)[1] for p in args_list}


def _label_color(label: int, seed: int | None = None) -> tuple[int, int, int]:
    entropy = label * 10 if seed is None else [label * 10, seed]
    rs = np.random.RandomState(np.random.MT19937(np.random.SeedSequence(entropy)))
    return tuple(int(x) for x in rs.randint(0, 255, 3))


def _compute_idx(size: int, sliceloc: float) -> int:
    return max(0, min(int(sliceloc * size), size - 1))


def _seg_bbox_idx(
    seg_data: np.ndarray, axis: int, sliceloc: float, default: int
) -> int:
    """Slice index for *sliceloc* taken relative to the seg's extent along *axis*."""
    other = tuple(i for i in range(seg_data.ndim) if i != axis)
    nz_idxs = np.where(np.any(seg_data != 0, axis=other))[0]
    if len(nz_idxs) == 0:
        return default
    seg_min, seg_max = int(nz_idxs[0]), int(nz_idxs[-1])
    return seg_min + _compute_idx(seg_max - seg_min + 1, sliceloc)


def _zoom_slice(
    slice_2d: np.ndarray, zooms: np.ndarray, axis: int, order: int
) -> np.ndarray:
    plane_axes = [i for i in range(3) if i != axis]
    factors = (float(zooms[plane_axes[0]]), float(zooms[plane_axes[1]]))
    return ndi.zoom(slice_2d.astype(float), factors, order=order)


def _find_free_pixel(
    seg_slice: np.ndarray, x: int, y: int, side: str
) -> tuple[int, int] | None:
    """Nudge ``(x, y)`` to the nearest background (label 0) pixel.

    Scans horizontally first (outward per *side*), then downward, then upward.
    Returns the free ``(x, y)`` or ``None`` if every scanned pixel is labeled.
    """
    h, w = seg_slice.shape
    if side == "right":
        for dx in range(0, w - x):
            if seg_slice[y, min(x + dx, w - 1)] == 0:
                return x + dx, y
    else:
        for dx in range(0, x + 1):
            if seg_slice[y, max(x - dx, 0)] == 0:
                return x - dx, y
    for dy in range(1, h - y):
        if seg_slice[min(y + dy, h - 1), x] == 0:
            return x, y + dy
    for dy in range(1, y + 1):
        if seg_slice[max(y - dy, 0), x] == 0:
            return x, y - dy
    return None


def preview(
    img_data: np.ndarray,
    seg_data: np.ndarray | None = None,
    orient: str = "sag",
    sliceloc: float = 0.5,
    label_text_right: dict[int, str] | None = None,
    label_text_left: dict[int, str] | None = None,
    sliceloc_seg: bool = False,
    contour: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a single-slice RGB preview image.

    Parameters
    ----------
    img_data:
        2-D or 3-D image array. If 3-D, a slice is extracted using *orient*
        and *sliceloc*. If 2-D, it is used directly (caller pre-sliced).
    seg_data:
        Optional array with the same shape as *img_data*.
    orient:
        Slice orientation (ignored when *img_data* is 2-D): ``'sag'``
        (axis 0), ``'cor'`` (axis 1), ``'ax'`` (axis 2).
    sliceloc:
        Fractional position in [0.0, 1.0] (ignored when *img_data* is 2-D).
    label_text_right:
        ``{label_int: text}`` mapping drawn on the right side.
    label_text_left:
        Same but drawn on the left side.
    sliceloc_seg:
        When ``True``, compute sliceloc relative to the seg bounding box instead of the full volume.
    contour:
        When ``True``, draw only the 1-pixel border of each label instead of
        the filled region.
    seed:
        Optional seed mixed into the per-label colors; ``None`` keeps the
        default colors.

    Returns
    -------
    np.ndarray
        HxWx3 ``uint8`` RGB array.
    """
    if img_data.ndim == 3:
        axis_map = {"sag": 0, "cor": 1, "ax": 2}
        axis = axis_map[orient]
        idx = _compute_idx(img_data.shape[axis], sliceloc)

        if sliceloc_seg and seg_data is not None:
            idx = _seg_bbox_idx(seg_data, axis, sliceloc, idx)

        slice_img = np.take(img_data, idx, axis=axis).astype(float)
        raw_seg = np.take(seg_data, idx, axis=axis) if seg_data is not None else None
    else:
        # 2D input: sliceloc_seg has no effect (slice already chosen by caller)
        slice_img = img_data.astype(float)
        raw_seg = seg_data

    slice_img = np.rot90(np.flipud(slice_img), k=1)

    mn, mx = slice_img.min(), slice_img.max()
    if mx > mn:
        slice_norm = ((slice_img - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        slice_norm = np.zeros_like(slice_img, dtype=np.uint8)

    rgb = np.stack([slice_norm] * 3, axis=-1)

    seg_slice = None
    colors: dict[int, tuple[int, int, int]] = {}
    if raw_seg is not None:
        seg_slice = np.rot90(np.flipud(raw_seg), k=1)
        for label_id in np.unique(seg_slice):
            if label_id == 0:
                continue
            lbl = int(label_id)
            colors[lbl] = _label_color(lbl, seed)
            mask = seg_slice == label_id
            if contour:
                mask = mask & ~ndi.binary_erosion(mask, border_value=1)
            for c, val in enumerate(colors[lbl]):
                rgb[..., c][mask] = val

    if (label_text_right or label_text_left) and seg_slice is not None:
        h, w = seg_slice.shape
        pil = PILImage.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        font = ImageFont.load_default(size=15)
        used_positions: list[tuple[int, int]] = []

        for side, label_dict in [
            ("right", label_text_right or {}),
            ("left", label_text_left or {}),
        ]:
            for lbl, text in label_dict.items():
                if lbl not in colors:
                    continue
                positions = np.argwhere(seg_slice == lbl)
                if len(positions) == 0:
                    continue
                ys, xs = positions[:, 0], positions[:, 1]
                x_min, x_max = int(xs.min()), int(xs.max())
                y_min, y_max = int(ys.min()), int(ys.max())
                x_new = x_max + 1 if side == "right" else x_min - 1
                y_new = int((y_min + y_max) / 2)
                x_new = min(max(0, x_new), w - 1)
                y_new = min(max(0, y_new), h - 1)

                pos = _find_free_pixel(seg_slice, x_new, y_new, side)
                if pos is None:
                    continue
                x_new, y_new = pos

                try:
                    bbox = font.getbbox(text)
                    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                except AttributeError:
                    text_w, text_h = 8 * len(text), 15

                if side == "left":
                    x_new -= text_w
                x_new = min(max(0, x_new), w - text_w)
                y_new = min(max(0, y_new), h - text_h)

                if (x_new, y_new) in used_positions:
                    continue
                used_positions.append((x_new, y_new))

                text_color = colors[lbl]
                for dx, dy in [
                    (-1, -1),
                    (-1, 0),
                    (-1, 1),
                    (0, -1),
                    (0, 1),
                    (1, -1),
                    (1, 0),
                    (1, 1),
                ]:
                    draw.text(
                        (x_new + dx, y_new + dy), text, font=font, fill=(255, 255, 255)
                    )
                for _ in range(3):
                    draw.text((x_new, y_new), text, font=font, fill=text_color)

        rgb = np.array(pil)

    return rgb


def _build_jpg_path(
    inp: Path,
    out_dir: Path,
    prefix: str,
    suffix: str,
    orient: str | list[str] = "sag",
    sliceloc: float = 0.5,
    base_dir: Path | None = None,
) -> Path:
    stem = strip_nifti_ext(inp.name)
    rel = inp.parent.relative_to(base_dir) if base_dir else Path(".")
    orient = orient if isinstance(orient, str) else "-".join(orient)
    return out_dir / rel / f"{prefix}{stem}{suffix}_{orient}_{sliceloc}.jpg"


def preview_file(
    img: Path | str,
    output: Path | str,
    seg: Path | str | None = None,
    orient: str | list[str] = "sag",
    sliceloc: float = 0.5,
    label_text_right: dict[int, str] | None = None,
    label_text_left: dict[int, str] | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
    sliceloc_seg: bool = False,
    contour: bool = False,
    seed: int | None = None,
    hide_seg: bool = False,
) -> Path:
    img_path = Path(img)
    output_path = Path(output)
    if not str(output_path).endswith(".jpg"):
        output_path = _build_jpg_path(
            img_path, output_path, out_prefix, out_suffix, orient, sliceloc
        )
    if not overwrite and output_path.exists():
        return output_path

    img_canon = average4d(Image.load(img_path)).as_canonical()
    zooms = np.array(img_canon.header.get_zooms()[:3])
    img_3d = img_canon.data

    # Load seg; use it directly when it shares the image space, resample otherwise
    seg_3d = None
    if seg:
        seg_canon = average4d(Image.load(seg)).as_canonical()
        seg_raw = seg_canon.data.round().astype(np.uint8)
        if seg_raw.shape == img_3d.shape and np.allclose(
            seg_canon.affine, img_canon.affine
        ):
            seg_3d = seg_raw
        else:
            # Different space: resample seg into canonical image space directly
            resampled = transform_seg2image(
                seg_canon, img_canon, interpolation="nearest"
            )
            seg_3d = resampled.data.round().astype(np.uint8)

    # One panel per orientation, joined side by side with no gap
    panels = []
    for o in [orient] if isinstance(orient, str) else orient:
        axis = {"sag": 0, "cor": 1, "ax": 2}[o]
        idx = _compute_idx(img_3d.shape[axis], sliceloc)
        if sliceloc_seg and seg_3d is not None:
            idx = _seg_bbox_idx(seg_3d, axis, sliceloc, idx)

        img_slice = _zoom_slice(np.take(img_3d, idx, axis=axis), zooms, axis, order=3)
        seg_slice = (
            _zoom_slice(np.take(seg_3d, idx, axis=axis), zooms, axis, order=0)
            .round()
            .astype(np.uint8)
            if seg_3d is not None
            else None
        )

        panels.append(
            preview(
                img_slice,
                None if hide_seg else seg_slice,
                label_text_right=label_text_right,
                label_text_left=label_text_left,
                contour=contour,
                seed=seed,
            )
        )

    # Pad shorter panels with black (vertically centered) to a common height
    h = max(pnl.shape[0] for pnl in panels)
    rgb = np.concatenate(
        [
            np.pad(
                pnl,
                (
                    ((h - pnl.shape[0]) // 2, (h - pnl.shape[0] + 1) // 2),
                    (0, 0),
                    (0, 0),
                ),
            )
            for pnl in panels
        ],
        axis=1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(rgb).save(str(output_path), quality=95)
    return output_path


def preview_dir(
    img_dir: Path | str,
    output_dir: Path | str,
    seg_dir: Path | str | None = None,
    orient: str | list[str] = "sag",
    sliceloc: float = 0.5,
    label_text_right: dict[int, str] | None = None,
    label_text_left: dict[int, str] | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    img_suffix: str = "",
    img_prefix: str = "",
    seg_suffix: str = "",
    seg_prefix: str = "",
    overwrite: bool = False,
    keep_structure: bool = True,
    sliceloc_seg: bool = False,
    contour: bool = False,
    seed: int | None = None,
    hide_seg: bool = False,
    n_jobs: int = 1,
    quiet: bool = False,
) -> list[ItemResult]:
    imgs = collect_niftis(img_dir, suffix=img_suffix, prefix=img_prefix)
    segs = (
        match_by_stem(imgs, seg_dir, img_suffix, img_prefix, seg_suffix, seg_prefix)
        if seg_dir
        else [None] * len(imgs)
    )
    base_dir = Path(img_dir) if keep_structure and Path(img_dir).is_dir() else None
    out = Path(output_dir)
    candidates = [
        (
            i,
            s,
            _build_jpg_path(i, out, out_prefix, out_suffix, orient, sliceloc, base_dir),
        )
        for i, s in zip(imgs, segs)
    ]
    triples = [t for t in candidates if overwrite or not t[2].exists()]
    # preview_file takes (img, output, seg); output is the middle argument.
    arg_tuples = [(img, out, seg) for img, seg, out in triples]
    results = run_map(
        functools.partial(
            preview_file,
            orient=orient,
            sliceloc=sliceloc,
            label_text_right=label_text_right,
            label_text_left=label_text_left,
            overwrite=overwrite,
            sliceloc_seg=sliceloc_seg,
            contour=contour,
            seed=seed,
            hide_seg=hide_seg,
        ),
        arg_tuples,
        desc="uroseg preview",
        quiet=quiet,
        n_jobs=n_jobs,
        out_index=1,
    )
    if seg_dir and not quiet:
        unmatched = [i for i, s in zip(imgs, segs) if s is None]
        if unmatched:
            print(
                f"uroseg preview: {len(unmatched)} image(s) with no matching seg "
                "(previewed image-alone): " + ", ".join(i.name for i in unmatched),
                file=sys.stderr,
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a JPG preview image (single slice) of NIfTI files."
    )
    parser.add_argument("--img", "-i", required=True, help="Input image file or folder")
    parser.add_argument(
        "--seg", "-s", default=None, help="Input seg file or folder (optional)"
    )
    parser.add_argument("--out", "-o", required=True, help="Output folder")
    parser.add_argument(
        "--orient",
        "-t",
        nargs="+",
        default=["sag"],
        choices=["sag", "ax", "cor"],
        help="Slice orientation(s): sag (sagittal, default), ax (axial), cor (coronal); "
        "several (e.g. -t ax sag cor) are joined side by side in one image",
    )
    parser.add_argument(
        "--sliceloc",
        "-l",
        type=float,
        default=0.5,
        help="Slice position as fraction 0.0–1.0 along the chosen axis (default: 0.5 = middle)",
    )
    parser.add_argument(
        "--sliceloc-seg",
        action="store_true",
        dest="sliceloc_seg",
        help="Compute sliceloc relative to the seg bounding box (non-zero voxels) "
        "along the chosen axis, instead of the full volume extent "
        "(ignored when no seg is provided)",
    )
    parser.add_argument(
        "--contour",
        action="store_true",
        help="Draw label outlines (1-pixel border) instead of filled regions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the label colors (default: fixed per-label colors)",
    )
    parser.add_argument(
        "--hide-seg",
        action="store_true",
        dest="hide_seg",
        help="Use the seg only to choose the slice (e.g. with --sliceloc-seg); "
        "do not draw it, so the image matches the overlaid preview exactly",
    )
    parser.add_argument(
        "--label-text-right",
        "-ltr",
        nargs="+",
        default=[],
        metavar="LABEL:TEXT",
        dest="label_text_right",
        help="Text labels on the right: JSON file or space-separated label:text pairs "
        "(e.g. --label-text-right 1:L1 2:L2)",
    )
    parser.add_argument(
        "--label-text-left",
        "-ltl",
        nargs="+",
        default=[],
        metavar="LABEL:TEXT",
        dest="label_text_left",
        help="Text labels on the left: JSON file or space-separated label:text pairs",
    )
    parser.add_argument("--out-suffix", default="", help="Output filename suffix")
    parser.add_argument("--out-prefix", default="", help="Output filename prefix")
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

    ltr = _parse_label_text(args.label_text_right)
    ltl = _parse_label_text(args.label_text_left)

    results = preview_dir(
        args.img,
        args.out,
        seg_dir=args.seg,
        orient=args.orient,
        sliceloc=args.sliceloc,
        label_text_right=ltr or None,
        label_text_left=ltl or None,
        out_suffix=args.out_suffix,
        out_prefix=args.out_prefix,
        img_suffix=args.img_suffix,
        img_prefix=args.img_prefix,
        seg_suffix=args.seg_suffix,
        seg_prefix=args.seg_prefix,
        overwrite=args.overwrite,
        keep_structure=not args.flat,
        sliceloc_seg=args.sliceloc_seg,
        contour=args.contour,
        seed=args.seed,
        hide_seg=args.hide_seg,
        n_jobs=args.max_workers,
        quiet=args.quiet,
    )
    if has_failures(results):
        sys.exit(1)
