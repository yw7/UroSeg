from __future__ import annotations
import argparse
import os
from pathlib import Path


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--overwrite', '-r', action='store_true',
                        help='Overwrite existing outputs (default: skip if exists)')
    parser.add_argument('--max-workers', '-w', type=int, default=1,
                        help='Number of parallel workers (default: 1)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress progress bar and non-error output')


def add_flat_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--flat', action='store_true',
                        help='Write outputs flat into output dir; '
                             'by default subdirectory structure is preserved')


def collect_niftis(path: str | Path, *, suffix: str = "", prefix: str = "") -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(
        p
        for ext in ('nii.gz', 'nii')
        for p in path.glob(f'{prefix}*{suffix}.{ext}')
    )


def build_output_path(
    inp: Path,
    out_dir: Path,
    prefix: str,
    suffix: str,
    base_dir: Path | None = None,
) -> Path:
    out_dir = Path(out_dir)
    stem = inp.name
    for ext in ('.nii.gz', '.nii'):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    rel = inp.parent.relative_to(base_dir) if base_dir else Path('.')
    return out_dir / rel / f'{prefix}{stem}{suffix}.nii.gz'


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
    pairs = [(i, build_output_path(i, out, out_prefix, out_suffix, base_dir)) for i in inputs]
    if not overwrite:
        pairs = [(i, o) for i, o in pairs if not o.exists()]
    return pairs


def resolve_data_path(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir)
    if 'UROSEG_DATA' in os.environ:
        return Path(os.environ['UROSEG_DATA'])
    return Path.home() / 'uroseg'


def data_dir_help() -> str:
    if 'UROSEG_DATA' in os.environ:
        return f"Override data path (UROSEG_DATA={os.environ['UROSEG_DATA']})"
    return 'Override data path (default: ~/uroseg/)'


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
    return importlib.import_module(f'uroseg.models.{name}')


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
            if ',' in k_str:
                values = [int(x.strip()) for x in k_str.split(',')]
                result[name] = values if len(values) > 1 else values[0]
            elif '-' in k_str and not k_str.startswith('-'):
                start_s, end_s = k_str.split('-', 1)
                values = list(range(int(start_s), int(end_s) + 1))
                result[name] = values if len(values) > 1 else values[0]
            else:
                result[name] = int(k_str)
    return result
