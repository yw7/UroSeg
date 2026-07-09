from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--overwrite",
        "-r",
        action="store_true",
        help="Overwrite existing outputs (default: skip if exists)",
    )
    parser.add_argument(
        "--max-workers",
        "-w",
        type=int,
        default=os.cpu_count(),
        help=f"Number of parallel workers (default: {os.cpu_count()})",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress bar and non-error output",
    )


def strip_nifti_ext(name: str) -> str:
    """Strip a trailing ``.nii.gz`` or ``.nii`` extension from a filename."""
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def unzip2(rows: list[tuple]) -> tuple[list, list]:
    """Split a list of 2-tuples into two column lists (empty lists if no rows)."""
    return [r[0] for r in rows], [r[1] for r in rows]


def unzip3(rows: list[tuple]) -> tuple[list, list, list]:
    """Split a list of 3-tuples into three column lists (empty lists if no rows)."""
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def collect_niftis(
    path: str | Path, *, suffix: str = "", prefix: str = ""
) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(
        p for ext in ("nii.gz", "nii") for p in path.glob(f"{prefix}*{suffix}.{ext}")
    )


def core_stem(path: Path, prefix: str, suffix: str) -> str:
    """Filename stem with the nifti extension and *prefix*/*suffix* removed."""
    stem = strip_nifti_ext(path.name)
    if prefix and stem.startswith(prefix):
        stem = stem[len(prefix) :]
    if suffix and stem.endswith(suffix):
        stem = stem[: len(stem) - len(suffix)]
    return stem


def match_by_stem(
    a_inputs: list[Path],
    b_dir: str | Path,
    a_suffix: str,
    a_prefix: str,
    b_suffix: str,
    b_prefix: str,
) -> list[Path | None]:
    """Pair each item in *a_inputs* with the file in *b_dir* sharing its core stem.

    Lets two directories be paired by filename identity rather than by count
    and sort order, so items on one side with no counterpart on the other
    don't force the whole batch to abort. When there's exactly one *a* input
    and *b_dir* is itself a single file, they're paired directly regardless
    of naming: a lone ``--img``/``--seg`` file pair is unambiguous.
    """
    b_path = Path(b_dir)
    if len(a_inputs) == 1 and b_path.is_file():
        return [b_path]
    b_inputs = collect_niftis(b_dir, suffix=b_suffix, prefix=b_prefix)
    by_core = {core_stem(b, b_prefix, b_suffix): b for b in b_inputs}
    return [by_core.get(core_stem(a, a_prefix, a_suffix)) for a in a_inputs]


def build_output_path(
    inp: Path,
    out_dir: Path,
    prefix: str,
    suffix: str,
    base_dir: Path | None = None,
) -> Path:
    out_dir = Path(out_dir)
    stem = strip_nifti_ext(inp.name)
    rel = inp.parent.relative_to(base_dir) if base_dir else Path(".")
    return out_dir / rel / f"{prefix}{stem}{suffix}.nii.gz"


def build_pairs(
    inp: str | Path,
    out: str | Path,
    out_suffix: str,
    out_prefix: str,
    overwrite: bool,
    *,
    suffix: str = "",
    prefix: str = "",
    keep_structure: bool = True,
) -> list[tuple[Path, Path]]:
    inp = Path(inp)
    base_dir = inp if inp.is_dir() and keep_structure else None
    inputs = collect_niftis(inp, suffix=suffix, prefix=prefix)
    out = Path(out)
    pairs = [
        (i, build_output_path(i, out, out_prefix, out_suffix, base_dir)) for i in inputs
    ]
    if not overwrite:
        pairs = [(i, o) for i, o in pairs if not o.exists()]
    return pairs


def build_triples(
    a_inputs: list[Path],
    b_inputs: list[Path],
    out: str | Path,
    out_prefix: str,
    out_suffix: str,
    base_dir: Path | None,
    overwrite: bool,
) -> list[tuple[Path, Path, Path]]:
    """Pair two aligned input lists with a single output path each.

    The output path (named after each ``a`` input) is computed once per item;
    entries whose output already exists are dropped unless *overwrite*.
    """
    out = Path(out)
    triples = [
        (a, b, build_output_path(a, out, out_prefix, out_suffix, base_dir))
        for a, b in zip(a_inputs, b_inputs)
    ]
    if not overwrite:
        triples = [t for t in triples if not t[2].exists()]
    return triples


def write_csv(
    rows: list[dict], path: Path, fieldnames: list[str] | None = None
) -> None:
    if not rows:
        path.write_text(",".join(fieldnames) + "\n" if fieldnames else "filename\n")
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_data_path(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir)
    if "UROSEG_DATA" in os.environ:
        return Path(os.environ["UROSEG_DATA"])
    return Path.home() / "uroseg"


def data_dir_help() -> str:
    if "UROSEG_DATA" in os.environ:
        return f"Override data path (UROSEG_DATA={os.environ['UROSEG_DATA']})"
    return "Override data path (default: ~/uroseg/)"


def load_model_module(name: str):
    """Shim: load model module from uroseg.models.<name>."""
    from uroseg.models import list_models
    import importlib

    if name not in list_models():
        available = list_models()
        raise ValueError(
            f"Unknown model: {name!r}. Available: {available}\n"
            f"Run 'uroseg list' to see all models."
        )
    return importlib.import_module(f"uroseg.models.{name}")


def get_model(name: str):
    from uroseg.models import get_model as _get_model

    return _get_model(name)


def get_all_models() -> dict:
    from uroseg.models import list_models, get_model as _get_model

    return {name: _get_model(name) for name in list_models()}


def normalize_labels(raw: dict) -> dict:
    """Normalize label dicts to ``{name: int | list[int]}``.

    Accepts four input formats:
    - TotalSpineSeg style (name→value): ``{"background": 0, "disc": [1,2,3]}``
    - Old integer-key style: ``{"0": "background", "1": "prostate"}``
    - Comma-key style: ``{"1,2,3": "prostate", "2": "pz"}``
    - Range-key style: ``{"1-3": "prostate", "2": "pz"}``
    """
    result: dict = {}
    for k, v in raw.items():
        if isinstance(v, (int, list)):
            result[str(k)] = v
        elif isinstance(v, str):
            name = v
            k_str = str(k)
            if "," in k_str:
                values = [int(x.strip()) for x in k_str.split(",")]
                result[name] = values if len(values) > 1 else values[0]
            elif "-" in k_str and not k_str.startswith("-"):
                start_s, end_s = k_str.split("-", 1)
                values = list(range(int(start_s), int(end_s) + 1))
                result[name] = values if len(values) > 1 else values[0]
            else:
                result[name] = int(k_str)
    return result
