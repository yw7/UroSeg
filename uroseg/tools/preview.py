from __future__ import annotations
import argparse
import functools
import json
import sys
from pathlib import Path

import nibabel as nib
import nibabel.processing as nibp
import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFont
from tqdm.contrib.concurrent import process_map

from uroseg.utils.utils import add_common_args, collect_niftis


def _parse_label_text(args_list: list[str]) -> dict[int, str]:
    if not args_list:
        return {}
    if len(args_list) == 1 and args_list[0].endswith('.json'):
        with open(args_list[0]) as f:
            return {int(k): str(v) for k, v in json.load(f).items()}
    return {int(p.split(':')[0]): p.split(':', 1)[1] for p in args_list}


def _label_color(label: int) -> tuple[int, int, int]:
    rs = np.random.RandomState(np.random.MT19937(np.random.SeedSequence(label * 10)))
    return tuple(int(x) for x in rs.randint(0, 255, 3))


def preview(
    img_data: np.ndarray,
    seg_data: np.ndarray | None = None,
    orient: str = 'sag',
    sliceloc: float = 0.5,
    label_text_right: dict[int, str] | None = None,
    label_text_left: dict[int, str] | None = None,
) -> np.ndarray:
    """Generate a single-slice RGB preview image.

    Parameters
    ----------
    img_data:
        3-D image array.
    seg_data:
        Optional 3-D segmentation array with the same shape as *img_data*.
    orient:
        Slice orientation: ``'sag'`` (sagittal, axis 0), ``'cor'`` (coronal,
        axis 1), or ``'ax'`` (axial, axis 2).
    sliceloc:
        Fractional position along the chosen axis, in [0.0, 1.0].
    label_text_right:
        ``{label_int: text}`` mapping for labels whose text is drawn on the
        right side of the slice.
    label_text_left:
        Same but drawn on the left side.

    Returns
    -------
    np.ndarray
        HxWx3 ``uint8`` RGB array.
    """
    axis_map = {'sag': 0, 'cor': 1, 'ax': 2}
    axis = axis_map[orient]
    idx = int(sliceloc * img_data.shape[axis])
    idx = max(0, min(idx, img_data.shape[axis] - 1))

    # Extract 2-D slice, flip+rotate for standard anatomical orientation
    slice_img = np.take(img_data, idx, axis=axis).astype(float)
    slice_img = np.rot90(np.flipud(slice_img), k=1)

    mn, mx = slice_img.min(), slice_img.max()
    if mx > mn:
        slice_norm = ((slice_img - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        slice_norm = np.zeros_like(slice_img, dtype=np.uint8)

    rgb = np.stack([slice_norm] * 3, axis=-1)

    seg_slice = None
    colors: dict[int, tuple[int, int, int]] = {}
    if seg_data is not None:
        seg_slice = np.take(seg_data, idx, axis=axis)
        seg_slice = np.rot90(np.flipud(seg_slice), k=1)
        for label_id in np.unique(seg_slice):
            if label_id == 0:
                continue
            lbl = int(label_id)
            colors[lbl] = _label_color(lbl)
            mask = seg_slice == label_id
            for c, val in enumerate(colors[lbl]):
                rgb[..., c][mask] = val

    if (label_text_right or label_text_left) and seg_slice is not None:
        h, w = seg_slice.shape
        pil = PILImage.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        font = ImageFont.load_default(size=15)
        used_positions: list[tuple[int, int]] = []

        for side, label_dict in [
            ('right', label_text_right or {}),
            ('left', label_text_left or {}),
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
                x_new = x_max + 1 if side == 'right' else x_min - 1
                y_new = int((y_min + y_max) / 2)
                x_new = min(max(0, x_new), w - 1)
                y_new = min(max(0, y_new), h - 1)

                found = False
                if side == 'right':
                    for dx in range(0, w - x_new):
                        if seg_slice[y_new, min(x_new + dx, w - 1)] == 0:
                            x_new += dx; found = True; break
                else:
                    for dx in range(0, x_new + 1):
                        if seg_slice[y_new, max(x_new - dx, 0)] == 0:
                            x_new -= dx; found = True; break
                if not found:
                    for dy in range(1, h - y_new):
                        if seg_slice[min(y_new + dy, h - 1), x_new] == 0:
                            y_new += dy; found = True; break
                if not found:
                    for dy in range(1, y_new + 1):
                        if seg_slice[max(y_new - dy, 0), x_new] == 0:
                            y_new -= dy; found = True; break
                if not found:
                    continue

                try:
                    bbox = font.getbbox(text)
                    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                except AttributeError:
                    text_w, text_h = 8 * len(text), 15

                if side == 'left':
                    x_new -= text_w
                x_new = min(max(0, x_new), w - text_w)
                y_new = min(max(0, y_new), h - text_h)

                if (x_new, y_new) in used_positions:
                    continue
                used_positions.append((x_new, y_new))

                text_color = colors[lbl]
                for dx, dy in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                    draw.text((x_new + dx, y_new + dy), text, font=font, fill=(255, 255, 255))
                for _ in range(3):
                    draw.text((x_new, y_new), text, font=font, fill=text_color)

        rgb = np.array(pil)

    return rgb


def _build_jpg_path(
    inp: Path,
    out_dir: Path,
    prefix: str,
    suffix: str,
    orient: str = 'sag',
    sliceloc: float = 0.5,
    base_dir: Path | None = None,
) -> Path:
    stem = inp.name
    for ext in ('.nii.gz', '.nii'):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    rel = inp.parent.relative_to(base_dir) if base_dir else Path('.')
    return out_dir / rel / f'{prefix}{stem}{suffix}_{orient}_{sliceloc}.jpg'


def preview_file(
    img: Path | str,
    output: Path | str,
    seg: Path | str | None = None,
    orient: str = 'sag',
    sliceloc: float = 0.5,
    label_text_right: dict[int, str] | None = None,
    label_text_left: dict[int, str] | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    img_path = Path(img)
    output_path = Path(output)
    if not str(output_path).endswith('.jpg'):
        output_path = _build_jpg_path(img_path, output_path, out_prefix, out_suffix, orient, sliceloc)
    if not overwrite and output_path.exists():
        return output_path

    # Canonicalize and resample to 1 mm isotropic
    nib_img = nib.as_closest_canonical(nib.load(img_path))
    nib_img = nibp.resample_to_output(nib_img, (1, 1, 1))
    img_data = np.asanyarray(nib_img.dataobj).squeeze().astype(np.float64)

    seg_data = None
    if seg:
        nib_seg = nibp.resample_from_to(nib.load(seg), nib_img, order=0, cval=0)
        seg_data = np.asanyarray(nib_seg.dataobj).squeeze().round().astype(np.uint8)

    rgb = preview(
        img_data, seg_data,
        orient=orient, sliceloc=sliceloc,
        label_text_right=label_text_right,
        label_text_left=label_text_left,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(rgb).save(str(output_path), quality=95)
    return output_path


def preview_dir(
    img_dir: Path | str,
    output_dir: Path | str,
    seg_dir: Path | str | None = None,
    orient: str = 'sag',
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
    n_jobs: int = 1,
) -> None:
    imgs = collect_niftis(img_dir, suffix=img_suffix, prefix=img_prefix)
    segs = (collect_niftis(seg_dir, suffix=seg_suffix, prefix=seg_prefix)
            if seg_dir else [None] * len(imgs))
    base_dir = Path(img_dir) if keep_structure else None
    out = Path(output_dir)
    triples = [
        (i, s, _build_jpg_path(i, out, out_prefix, out_suffix, orient, sliceloc, base_dir))
        for i, s in zip(imgs, segs)
        if overwrite or not _build_jpg_path(i, out, out_prefix, out_suffix, orient, sliceloc, base_dir).exists()
    ]
    img_paths = [t[0] for t in triples]
    seg_paths = [t[1] for t in triples]
    out_paths = [t[2] for t in triples]
    process_map(
        functools.partial(
            preview_file,
            orient=orient, sliceloc=sliceloc,
            label_text_right=label_text_right, label_text_left=label_text_left,
            overwrite=overwrite,
        ),
        img_paths, out_paths, seg_paths,
        max_workers=n_jobs,
        disable=False,
        desc='uroseg preview',
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate a JPG preview image (single slice) of NIfTI files.'
    )
    parser.add_argument('--img', '-i', required=True, help='Input image file or folder')
    parser.add_argument('--seg', '-s', default=None, help='Input seg file or folder (optional)')
    parser.add_argument('--out', '-o', required=True, help='Output folder')
    parser.add_argument('--out-suffix', default='', help='Output filename suffix')
    parser.add_argument('--out-prefix', default='', help='Output filename prefix')
    parser.add_argument('--img-suffix', default='',
                        help='Only process images whose stem ends with this suffix')
    parser.add_argument('--img-prefix', default='',
                        help='Only process images whose stem starts with this prefix')
    parser.add_argument('--seg-suffix', default='',
                        help='Only process segs whose stem ends with this suffix')
    parser.add_argument('--seg-prefix', default='',
                        help='Only process segs whose stem starts with this prefix')
    parser.add_argument(
        '--orient', '-t',
        default='sag',
        choices=['sag', 'ax', 'cor'],
        help='Slice orientation: sag (sagittal, default), ax (axial), cor (coronal)',
    )
    parser.add_argument(
        '--sliceloc', '-l',
        type=float,
        default=0.5,
        help='Slice position as fraction 0.0–1.0 along the chosen axis (default: 0.5 = middle)',
    )
    parser.add_argument(
        '--label-text-right', '-ltr',
        nargs='+',
        default=[],
        metavar='LABEL:TEXT',
        dest='label_text_right',
        help='Text labels on the right: JSON file or space-separated label:text pairs '
             '(e.g. --label-text-right 1:L1 2:L2)',
    )
    parser.add_argument(
        '--label-text-left', '-ltl',
        nargs='+',
        default=[],
        metavar='LABEL:TEXT',
        dest='label_text_left',
        help='Text labels on the left: JSON file or space-separated label:text pairs',
    )
    add_common_args(parser)
    parser.add_argument('--flat', action='store_true',
                        help='Write outputs flat into output dir; '
                             'by default subdirectory structure is preserved')
    args = parser.parse_args()

    base_dir = Path(args.img) if not args.flat and Path(args.img).is_dir() else None
    imgs = collect_niftis(args.img, suffix=args.img_suffix, prefix=args.img_prefix)
    segs = (collect_niftis(args.seg, suffix=args.seg_suffix, prefix=args.seg_prefix)
            if args.seg else [None] * len(imgs))
    if args.seg and len(segs) != len(imgs):
        print(
            f'Mismatch: {len(imgs)} images vs {len(segs)} segs.',
            file=sys.stderr,
        )
        sys.exit(1)
    out_dir = Path(args.out)

    ltr = _parse_label_text(args.label_text_right)
    ltl = _parse_label_text(args.label_text_left)

    def _out(i: Path) -> Path:
        return _build_jpg_path(
            i, out_dir, args.out_prefix, args.out_suffix,
            orient=args.orient, sliceloc=args.sliceloc, base_dir=base_dir,
        )

    pairs = [
        (i, s, _out(i))
        for i, s in zip(imgs, segs)
        if args.overwrite or not _out(i).exists()
    ]
    img_paths = [p[0] for p in pairs]
    out_paths = [p[2] for p in pairs]
    seg_paths = [p[1] for p in pairs]
    process_map(
        functools.partial(
            preview_file,
            orient=args.orient, sliceloc=args.sliceloc,
            label_text_right=ltr or None, label_text_left=ltl or None,
            overwrite=args.overwrite,
        ),
        img_paths, out_paths, seg_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc='uroseg preview',
    )
