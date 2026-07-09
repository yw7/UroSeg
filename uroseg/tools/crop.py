from __future__ import annotations
import argparse
import functools
import sys
from pathlib import Path

from uroseg.utils.batch import ItemResult, has_failures, run_map
from uroseg.utils.image import Image, save_nifti_image
from uroseg.utils.utils import (
    add_common_args,
    build_output_path,
    build_triples,
    collect_niftis,
    match_by_stem,
)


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
    quiet: bool = False,
) -> list[ItemResult]:
    imgs = collect_niftis(img_dir, suffix=img_suffix, prefix=img_prefix)
    segs = match_by_stem(imgs, seg_dir, img_suffix, img_prefix, seg_suffix, seg_prefix)
    matched_imgs = [i for i, s in zip(imgs, segs) if s is not None]
    matched_segs = [s for s in segs if s is not None]

    base_dir = Path(img_dir) if keep_structure and Path(img_dir).is_dir() else None
    triples = build_triples(
        matched_imgs,
        matched_segs,
        output_dir,
        out_prefix,
        out_suffix,
        base_dir,
        overwrite,
    )
    results = run_map(
        functools.partial(crop_file, margin=margin, overwrite=overwrite),
        triples,
        desc="uroseg crop",
        quiet=quiet,
        n_jobs=n_jobs,
    )
    if not quiet:
        unmatched = [i for i, s in zip(imgs, segs) if s is None]
        if unmatched:
            print(
                f"uroseg crop: {len(unmatched)} image(s) skipped (no matching seg): "
                + ", ".join(i.name for i in unmatched),
                file=sys.stderr,
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop image to the bounding box of a segmentation."
    )
    parser.add_argument("--img", "-i", required=True, help="Input image file or folder")
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output folder")
    parser.add_argument(
        "--margin",
        "-m",
        type=int,
        default=0,
        metavar="N",
        help="Voxels of margin to add around bounding box (default: 0)",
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

    results = crop_dir(
        args.img,
        args.seg,
        args.out,
        margin=args.margin,
        out_suffix=args.out_suffix,
        out_prefix=args.out_prefix,
        img_suffix=args.img_suffix,
        img_prefix=args.img_prefix,
        seg_suffix=args.seg_suffix,
        seg_prefix=args.seg_prefix,
        overwrite=args.overwrite,
        keep_structure=not args.flat,
        n_jobs=args.max_workers,
        quiet=args.quiet,
    )
    if has_failures(results):
        sys.exit(1)
