from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from uroseg.utils.image import Image
from uroseg.utils.utils import (
    add_common_args,
    collect_niftis,
    normalize_labels,
    strip_nifti_ext,
    write_csv,
)


def volume(img: Image, labels: dict) -> dict[str, float]:
    """Compute volume in mm³ for each named label from an in-memory Image.

    Skips background (value 0). Supports multi-label entries:
    ``{"prostate": [1, 2, 3]}`` counts voxels where value is any of 1, 2, 3.
    """
    zooms = img.header.get_zooms()[:3]
    voxel_vol = float(zooms[0]) * float(zooms[1]) * float(zooms[2])

    result: dict[str, float] = {}
    for name, value in labels.items():
        values = value if isinstance(value, list) else [value]
        if all(int(v) == 0 for v in values):
            continue
        mask = np.isin(img.data, [int(v) for v in values])
        result[name] = int(np.sum(mask)) * voxel_vol

    return result


def volume_file(seg: Path | str, labels: dict) -> dict[str, float]:
    """Compute volume in mm³ for each named label in a segmentation file."""
    return volume(Image.load(Path(seg)), labels)


def volume_dir(
    seg_dir: Path | str,
    output_csv: Path | str,
    labels: dict,
    seg_suffix: str = "",
    seg_prefix: str = "",
    overwrite: bool = False,
    quiet: bool = False,
) -> None:
    """Compute volumes for all NIfTIs in seg_dir and save a CSV.

    CSV rows are files; columns are label names with volumes in mm³.
    """
    output_csv = Path(output_csv)
    if output_csv.exists() and not overwrite:
        return

    inputs = collect_niftis(Path(seg_dir), suffix=seg_suffix, prefix=seg_prefix)
    rows: list[dict] = []
    for inp in tqdm(inputs, desc="uroseg volume", disable=quiet):
        vols = volume_file(inp, labels)
        rows.append({"filename": strip_nifti_ext(inp.name), **vols})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_csv)


def _parse_labels(args_list: list[str]) -> dict[str, int | list[int]]:
    """Parse ``--labels`` into ``{name: int | list[int]}``.

    A single argument ending in ``.json`` is loaded and normalized (accepts
    both name-keyed dicts and TotalSegmentator-style int-keyed class maps).
    Otherwise each argument is a ``LABEL:NAME`` pair, e.g.
    ``1:prostate 2:tz 3:pz``; repeated names combine into a multi-label list
    (``1:disc 2:disc`` -> ``{"disc": [1, 2]}``).
    """
    if len(args_list) == 1 and args_list[0].endswith(".json"):
        with open(args_list[0]) as f:
            raw = json.load(f)
        return normalize_labels(raw)

    result: dict[str, int | list[int]] = {}
    for pair in args_list:
        if ":" not in pair:
            raise ValueError(
                f"invalid --labels entry {pair!r}: expected LABEL:NAME (e.g. 1:prostate)"
            )
        label_s, name = pair.split(":", 1)
        try:
            label = int(label_s)
        except ValueError:
            raise ValueError(
                f"invalid --labels entry {pair!r}: {label_s!r} is not an integer label"
            ) from None
        if name in result:
            existing = result[name]
            result[name] = (
                [*existing, label] if isinstance(existing, list) else [existing, label]
            )
        else:
            result[name] = label
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute label volumes (mm³) for segmentation file(s) and save to CSV."
    )
    parser.add_argument("--seg", "-s", required=True, help="Input seg file or folder")
    parser.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output CSV path (required for folder; prints to stdout for single file)",
    )
    label_group = parser.add_mutually_exclusive_group(required=True)
    label_group.add_argument(
        "--model", "-m", help="Model name to use its label definitions (e.g. prostate)"
    )
    label_group.add_argument(
        "--labels",
        "-l",
        nargs="+",
        metavar="LABEL:NAME",
        help="Labels as LABEL:NAME pairs (e.g. -l 1:prostate 2:tz 3:pz) "
        "or a path to a JSON label file",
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
    add_common_args(parser)
    args = parser.parse_args()

    try:
        if args.model:
            from uroseg.models import get_model

            labels = get_model(args.model).labels
        else:
            labels = _parse_labels(args.labels)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"uroseg volume: {exc}", file=sys.stderr)
        sys.exit(1)

    seg_path = Path(args.seg)
    if seg_path.is_dir():
        if not args.out:
            print("--out is required when --seg is a directory", file=sys.stderr)
            sys.exit(1)
        volume_dir(
            seg_path,
            args.out,
            labels,
            seg_suffix=args.seg_suffix,
            seg_prefix=args.seg_prefix,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )
    else:
        vols = volume_file(seg_path, labels)
        if args.out:
            write_csv(
                [{"filename": strip_nifti_ext(seg_path.name), **vols}],
                Path(args.out),
            )
        else:
            for name, vol_mm3 in vols.items():
                print(f"{name}: {vol_mm3:.1f} mm³")
