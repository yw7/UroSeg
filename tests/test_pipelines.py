from __future__ import annotations
from pathlib import Path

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
