"""Checks for reusing nnU-Net test artifacts across CLI invocations."""

import json
from pathlib import Path


def ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def test_inputs(raw, output, checkpoint):
    """Return prediction inputs and optional references, keyed by mask filename."""
    images = {}
    for path in (raw / "imagesTs").glob("*.nii.gz"):
        case, _, channel = path.name[:-7].rpartition("_")
        if not case or len(channel) != 4 or not channel.isdigit():
            raise ValueError(f"Expected <case>_0000.nii.gz, got {path}")
        images.setdefault(case + ".nii.gz", []).append(path)
    labels = {p.name: p for p in (raw / "labelsTs").glob("*.nii.gz")}
    extra = [p.name for p in output.glob("*.nii.gz") if p.name not in images]
    if extra:
        raise ValueError(f"Unmatched predictions in {output}: {extra[:5]}")
    if labels and labels.keys() != images.keys():
        raise ValueError(f"Unmatched test cases: {sorted(labels.keys() ^ images.keys())[:5]}")
    pending = []
    for name, paths in images.items():
        pred = output / name
        if not ready(pred):
            pending.append(name)
            continue
        if pred.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in [checkpoint, *paths]):
            pending.append(name)
    return images, labels, pending


def evaluated(summary, labels, metadata):
    if not ready(summary):
        return False
    inputs = [*labels.values(), *(summary.parent / name for name in labels), *metadata]
    if any(p.stat().st_mtime_ns > summary.stat().st_mtime_ns for p in inputs):
        return False
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
        cases = [Path(row["prediction_file"]).name for row in data["metric_per_case"]]
        return "mean" in data and len(cases) == len(labels) and set(cases) == labels.keys()
    except (ValueError, KeyError, TypeError):
        return False
