from __future__ import annotations
import argparse
import functools
from pathlib import Path

from tqdm.contrib.concurrent import process_map

from uroseg.utils.image import Image
from uroseg.utils.utils import add_common_args, build_pairs, build_output_path


def cpdir_file(
    img: Path | str,
    output: Path | str,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    img_path, output_path = Path(img), Path(output)
    if not output_path.suffix:
        output_path = build_output_path(img_path, output_path, out_prefix, out_suffix)
    image = Image.load(img_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def cpdir_dir(
    img_dir: Path | str,
    output_dir: Path | str,
    out_suffix: str = "",
    out_prefix: str = "",
    img_suffix: str = "",
    img_prefix: str = "",
    overwrite: bool = False,
    keep_structure: bool = True,
    n_jobs: int = 1,
) -> None:
    pairs = build_pairs(
        img_dir,
        output_dir,
        out_suffix,
        out_prefix,
        overwrite,
        suffix=img_suffix,
        prefix=img_prefix,
        keep_structure=keep_structure,
    )
    in_paths = [p[0] for p in pairs]
    out_paths = [p[1] for p in pairs]
    process_map(
        functools.partial(cpdir_file, overwrite=overwrite),
        in_paths,
        out_paths,
        max_workers=n_jobs,
        disable=False,
        desc="uroseg cpdir",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy NIfTI files from one folder to another with optional renaming."
    )
    parser.add_argument("--img", "-i", required=True, help="Input file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output folder")
    parser.add_argument(
        "--out-suffix", default="", help="Output filename suffix (default: none)"
    )
    parser.add_argument(
        "--out-prefix", default="", help="Output filename prefix (default: none)"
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
    add_common_args(parser)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write outputs flat into output dir; "
        "by default subdirectory structure is preserved",
    )
    args = parser.parse_args()

    pairs = build_pairs(
        args.img,
        args.out,
        args.out_suffix,
        args.out_prefix,
        args.overwrite,
        suffix=args.img_suffix,
        prefix=args.img_prefix,
        keep_structure=not args.flat,
    )
    in_paths = [p[0] for p in pairs]
    out_paths = [p[1] for p in pairs]
    process_map(
        functools.partial(cpdir_file, overwrite=args.overwrite),
        in_paths,
        out_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc="uroseg cpdir",
    )
