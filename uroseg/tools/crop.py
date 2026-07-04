from __future__ import annotations
import argparse
import functools
import sys
from pathlib import Path

from tqdm.contrib.concurrent import process_map

from uroseg.utils.image import Image, save_nifti_image
from uroseg.utils.utils import add_common_args, collect_niftis, build_output_path


def crop(img: Image, seg: Image, margin: int = 0) -> Image:
    """Crop an image to the bounding box of a segmentation (in-memory)."""
    return img.crop_to_seg(seg, margin=margin)


def crop_file(
    img: Path | str,
    seg: Path | str,
    output: Path | str,
    margin: int = 0,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    img_path, seg_path, output_path = Path(img), Path(seg), Path(output)
    if not output_path.suffix:
        output_path = build_output_path(img_path, output_path, out_prefix, out_suffix)
    cropped = crop(Image.load(img_path), Image.load(seg_path), margin=margin)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti_image(cropped.data, cropped.affine, cropped.header, str(output_path))
    return output_path


def crop_dir(
    img_dir: Path | str,
    seg_dir: Path | str,
    output_dir: Path | str,
    margin: int = 0,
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
    segs = collect_niftis(seg_dir, suffix=seg_suffix, prefix=seg_prefix)
    if len(imgs) != len(segs):
        print(f"Mismatch: {len(imgs)} images vs {len(segs)} segs.", file=sys.stderr)
        return
    base_dir = Path(img_dir) if keep_structure else None
    out = Path(output_dir)
    triples = [
        (i, s, build_output_path(i, out, out_prefix, out_suffix, base_dir))
        for i, s in zip(imgs, segs)
        if overwrite
        or not build_output_path(i, out, out_prefix, out_suffix, base_dir).exists()
    ]
    img_paths = [t[0] for t in triples]
    seg_paths = [t[1] for t in triples]
    out_paths = [t[2] for t in triples]
    process_map(
        functools.partial(crop_file, margin=margin, overwrite=overwrite),
        img_paths,
        seg_paths,
        out_paths,
        max_workers=n_jobs,
        disable=False,
        desc="uroseg crop",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop image to the bounding box of a segmentation."
    )
    parser.add_argument("--img", "-i", required=True, help="Input image file or folder")
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output folder")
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
        "--margin",
        "-m",
        type=int,
        default=0,
        metavar="N",
        help="Voxels of margin to add around bounding box (default: 0)",
    )
    add_common_args(parser)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write outputs flat into output dir; "
        "by default subdirectory structure is preserved",
    )
    args = parser.parse_args()

    imgs = collect_niftis(args.img, suffix=args.img_suffix, prefix=args.img_prefix)
    segs = collect_niftis(args.seg, suffix=args.seg_suffix, prefix=args.seg_prefix)

    if len(imgs) != len(segs):
        print(f"Mismatch: {len(imgs)} images vs {len(segs)} segs.", file=sys.stderr)
        sys.exit(1)

    base_dir = Path(args.img) if not args.flat and Path(args.img).is_dir() else None
    out_dir = Path(args.out)
    triples = [
        (
            img,
            seg,
            build_output_path(img, out_dir, args.out_prefix, args.out_suffix, base_dir),
        )
        for img, seg in zip(imgs, segs)
        if args.overwrite
        or not build_output_path(
            img, out_dir, args.out_prefix, args.out_suffix, base_dir
        ).exists()
    ]
    img_paths = [t[0] for t in triples]
    seg_paths = [t[1] for t in triples]
    out_paths = [t[2] for t in triples]
    process_map(
        functools.partial(crop_file, margin=args.margin, overwrite=args.overwrite),
        img_paths,
        seg_paths,
        out_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc="uroseg crop",
    )
