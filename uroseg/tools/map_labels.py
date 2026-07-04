from __future__ import annotations
import argparse
import functools
import json
from pathlib import Path

import numpy as np
from tqdm.contrib.concurrent import process_map

from uroseg.utils.image import Image, save_nifti_seg
from uroseg.utils.utils import (
    add_common_args,
    build_pairs,
    build_output_path,
    collect_niftis,
)


def map_labels(
    data: np.ndarray, mapping: dict, keep_unmapped: bool = False
) -> np.ndarray:
    """Remap label IDs in a segmentation array."""
    if keep_unmapped:
        result = data.copy()
        for src, dst in mapping.items():
            result[data == int(src)] = int(dst)
    else:
        result = np.zeros_like(data)
        for src, dst in mapping.items():
            result[data == int(src)] = int(dst)
    return result


def _resolve_companion(companion_path: str | None, input_path: Path) -> Path | None:
    if companion_path is None:
        return None
    p = Path(companion_path)
    if p.is_dir():
        candidates = collect_niftis(p)
        for c in candidates:
            if c.name == input_path.name:
                return c
        return None
    return p


def map_labels_file(
    seg: Path | str,
    output: Path | str,
    map: dict,
    keep_unmapped: bool = False,
    update_seg: Path | str | None = None,
    update_from_seg: Path | str | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    overwrite: bool = False,
) -> Path:
    seg_path, output_path = Path(seg), Path(output)
    if not output_path.suffix:
        output_path = build_output_path(seg_path, output_path, out_prefix, out_suffix)
    int_map = {int(k): int(v) for k, v in map.items()}
    img = Image.load(seg_path)
    out_data = map_labels(img.data, int_map, keep_unmapped=keep_unmapped)

    companion = _resolve_companion(str(update_seg) if update_seg else None, seg_path)
    if companion is not None:
        seg_img = Image.load(companion)
        mask = out_data == 0
        out_data[mask] = seg_img.data[mask]

    companion_from = _resolve_companion(
        str(update_from_seg) if update_from_seg else None, seg_path
    )
    if companion_from is not None:
        from_img = Image.load(companion_from)
        mask = from_img.data != 0
        out_data[mask] = from_img.data[mask]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti_seg(out_data, img.affine, img.header, str(output_path))
    return output_path


def map_labels_dir(
    seg_dir: Path | str,
    output_dir: Path | str,
    map: dict,
    keep_unmapped: bool = False,
    update_seg: Path | str | None = None,
    update_from_seg: Path | str | None = None,
    out_suffix: str = "",
    out_prefix: str = "",
    seg_suffix: str = "",
    seg_prefix: str = "",
    overwrite: bool = False,
    keep_structure: bool = True,
    n_jobs: int = 1,
) -> None:
    int_map = {int(k): int(v) for k, v in map.items()}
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
    in_paths = [p[0] for p in pairs]
    out_paths = [p[1] for p in pairs]
    process_map(
        functools.partial(
            map_labels_file,
            map=int_map,
            keep_unmapped=keep_unmapped,
            update_seg=str(update_seg) if update_seg else None,
            update_from_seg=str(update_from_seg) if update_from_seg else None,
            overwrite=overwrite,
        ),
        in_paths,
        out_paths,
        max_workers=n_jobs,
        disable=False,
        desc="uroseg map",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remap label IDs in segmentation files."
    )
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument("--out", "-o", required=True, help="Output file or folder")
    parser.add_argument(
        "--map",
        "-m",
        nargs="+",
        default=[],
        help="Label mapping: path to .json file OR space-separated key:value pairs "
        "(e.g. --map 1:2 3:0)",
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
        "--keep-unmapped",
        action="store_true",
        help="Keep labels not present in the map unchanged (default: zero them out)",
    )
    parser.add_argument(
        "--update-seg",
        default=None,
        metavar="PATH",
        help="Seg file or folder: non-zero values in the output fill zeros in this seg "
        "(output takes priority)",
    )
    parser.add_argument(
        "--update-from-seg",
        default=None,
        metavar="PATH",
        help="Seg file or folder: non-zero values from this seg overwrite the output "
        "where it is zero",
    )
    add_common_args(parser)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write outputs flat into output dir; "
        "by default subdirectory structure is preserved",
    )
    args = parser.parse_args()

    map_list = args.map
    if not map_list:
        mapping: dict[int, int] = {}
    elif len(map_list) == 1 and map_list[0].endswith(".json"):
        with open(map_list[0], "r") as f:
            mapping = {int(k): int(v) for k, v in json.load(f).items()}
    else:
        mapping = {
            int(pair.split(":")[0]): int(pair.split(":")[1]) for pair in map_list
        }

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
    in_paths = [p[0] for p in pairs]
    out_paths = [p[1] for p in pairs]
    process_map(
        functools.partial(
            map_labels_file,
            map=mapping,
            keep_unmapped=args.keep_unmapped,
            update_seg=args.update_seg,
            update_from_seg=args.update_from_seg,
            overwrite=args.overwrite,
        ),
        in_paths,
        out_paths,
        max_workers=args.max_workers,
        disable=args.quiet,
        desc="uroseg map",
    )
