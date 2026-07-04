from __future__ import annotations
from pathlib import Path
import argparse
import sys
from unittest.mock import patch

import pytest

import numpy as np
import nibabel as nib

from uroseg.models.base import SegModel
from uroseg.pipelines.base import Pipeline


# ── fixtures / fakes ─────────────────────────────────────────────────────────


class FakeModel(SegModel):
    name = "fake"
    description = "Fake model for pipeline tests"
    weights_url = ""
    labels = {"background": 0, "fake": 1}

    def predict(self, input, output_dir, fold=0, device="cuda", iso=False):
        import shutil

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / Path(input).name
        shutil.copy(input, dest)
        return dest

    def predict_dir(self, input_dir, output_dir, fold=0, device="cuda", iso=False):
        import shutil

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(Path(input_dir).glob("*.nii.gz")):
            shutil.copy(f, out_dir / f.name)

    def predict_cli(self, args) -> None:
        import shutil
        from uroseg.utils.utils import collect_niftis

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for inp in collect_niftis(args.img):
            shutil.copy(inp, out_dir / inp.name)


class FakePipeline(Pipeline):
    model = FakeModel()


def _make_seg(path: Path, value: int = 1) -> None:
    data = np.zeros((4, 4, 4), dtype=np.int16)
    data[:2, :2, :2] = value
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


# ── Pipeline.run (Python API) ────────────────────────────────────────────────


def test_run_single_file_writes_labels_and_csv(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"

    FakePipeline().run(seg, out_dir)

    assert (out_dir / "labels" / "scan.nii.gz").exists()
    rows = (out_dir / "fake_volumes.csv").read_text().splitlines()
    assert rows[0] == "filename,fake"
    assert rows[1] == "scan,8.0"


def test_run_directory_writes_one_row_per_file(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    _make_seg(in_dir / "a.nii.gz")
    _make_seg(in_dir / "b.nii.gz")
    out_dir = tmp_path / "out"

    FakePipeline().run(in_dir, out_dir)

    assert (out_dir / "labels" / "a.nii.gz").exists()
    assert (out_dir / "labels" / "b.nii.gz").exists()
    rows = (out_dir / "fake_volumes.csv").read_text().splitlines()
    assert len(rows) == 3


def test_run_creates_preview_by_default(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"

    FakePipeline().run(seg, out_dir)

    assert (out_dir / "preview" / "scan_ax_0.5.jpg").exists()


def test_run_preview_false_skips_preview_folder(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"

    FakePipeline().run(seg, out_dir, preview=False)

    assert not (out_dir / "preview").exists()


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        img=None,
        out=None,
        fold=0,
        device="cuda",
        iso=False,
        out_suffix="",
        out_prefix="",
        data_dir=None,
        overwrite=False,
        max_workers=1,
        quiet=True,
        preview=True,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ── Pipeline.run_cli / cli_main ──────────────────────────────────────────────


def test_run_cli_redirects_out_to_labels_dir(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"
    args = _make_args(img=str(seg), out=str(out_dir))

    FakePipeline().run_cli(args)

    assert (out_dir / "labels" / "scan.nii.gz").exists()
    assert args.out == str(out_dir / "labels")
    rows = (out_dir / "fake_volumes.csv").read_text().splitlines()
    assert rows[1] == "scan,8.0"


def test_run_cli_defaults_out_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    args = _make_args(img=str(seg), out=None)

    FakePipeline().run_cli(args)

    assert (tmp_path / "labels" / "scan.nii.gz").exists()
    assert (tmp_path / "fake_volumes.csv").exists()


def test_run_cli_creates_preview_by_default(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"
    args = _make_args(img=str(seg), out=str(out_dir))

    FakePipeline().run_cli(args)

    assert (out_dir / "preview" / "scan_ax_0.5.jpg").exists()


def test_run_cli_no_preview_skips_preview_folder(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"
    args = _make_args(img=str(seg), out=str(out_dir), preview=False)

    FakePipeline().run_cli(args)

    assert not (out_dir / "preview").exists()


def test_cli_main_parses_args_and_runs(tmp_path):
    seg = tmp_path / "scan.nii.gz"
    _make_seg(seg)
    out_dir = tmp_path / "out"

    with patch.object(sys, "argv", ["uroseg-fake", str(seg), str(out_dir), "--quiet"]):
        FakePipeline.cli_main()

    assert (out_dir / "labels" / "scan.nii.gz").exists()
    assert (out_dir / "fake_volumes.csv").exists()


# ── registry / organ bindings ────────────────────────────────────────────────


def test_get_pipeline_returns_bound_model():
    from uroseg.pipelines import get_pipeline

    assert get_pipeline("prostate").model.name == "prostate"
    assert get_pipeline("bladder").model.name == "bladder"


def test_list_pipelines_includes_registered_organs():
    from uroseg.pipelines import list_pipelines

    names = list_pipelines()
    assert "prostate" in names
    assert "bladder" in names


def test_get_pipeline_unknown_raises():
    from uroseg.pipelines import get_pipeline

    with pytest.raises(ValueError, match="Unknown pipeline"):
        get_pipeline("kidney")


def test_prostate_pipeline_main_help_exits_zero(capsys):
    from uroseg.pipelines.prostate import main

    with patch.object(sys, "argv", ["uroseg-prostate", "-h"]):
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 0
    assert "volumes" in capsys.readouterr().out.lower()


def test_prostate_pipeline_help_mentions_no_preview(capsys):
    from uroseg.pipelines.prostate import main

    with patch.object(sys, "argv", ["uroseg-prostate", "-h"]):
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 0
    assert "--no-preview" in capsys.readouterr().out
