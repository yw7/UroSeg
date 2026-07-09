from __future__ import annotations
import csv
import numpy as np
import nibabel as nib
from pathlib import Path


def _make_seg(
    tmp_path: Path, data: np.ndarray, zooms=(2.0, 2.0, 2.0), name="seg.nii.gz"
) -> Path:
    affine = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
    img = nib.Nifti1Image(data, affine)
    img.header.set_zooms(zooms)
    path = tmp_path / name
    nib.save(img, str(path))
    return path


def test_volume_single_label(tmp_path):
    from uroseg.tools.volume import volume_file

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0:2, 0:2, 0:2] = 1  # 8 voxels, each 2×2×2 = 8 mm³ → total 64 mm³
    seg = _make_seg(tmp_path, data)
    result = volume_file(seg, {"bladder": 1})
    assert "bladder" in result
    assert abs(result["bladder"] - 64.0) < 1e-6


def test_volume_skips_background(tmp_path):
    from uroseg.tools.volume import volume_file

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1, 1, 1] = 1
    seg = _make_seg(tmp_path, data)
    result = volume_file(seg, {"background": 0, "bladder": 1})
    assert "background" not in result
    assert "bladder" in result


def test_volume_multi_label(tmp_path):
    from uroseg.tools.volume import volume_file

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0, 0, 0] = 1  # 1 voxel
    data[1, 1, 1] = 2  # 1 voxel
    data[2, 2, 2] = 3  # 1 voxel
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    result = volume_file(seg, {"prostate": [1, 2, 3], "prostate_tz": 2})
    # prostate includes labels 1,2,3 → 3 voxels × 1mm³ = 3 mm³
    assert abs(result["prostate"] - 3.0) < 1e-6
    # prostate_tz is label 2 → 1 voxel × 1mm³ = 1 mm³
    assert abs(result["prostate_tz"] - 1.0) < 1e-6


def test_volume_1mm_isotropic(tmp_path):
    from uroseg.tools.volume import volume_file

    data = np.zeros((10, 10, 10), dtype=np.uint8)
    data[2:5, 2:5, 2:5] = 1  # 27 voxels @ 1mm³
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    result = volume_file(seg, {"region": 1})
    assert abs(result["region"] - 27.0) < 1e-6


def test_volume_inmemory(tmp_path):
    from uroseg.tools.volume import volume
    from uroseg.utils.image import Image

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0:2, 0:2, 0:2] = 1  # 8 voxels, each 2×2×2 = 8 mm³ → total 64 mm³
    seg_path = _make_seg(tmp_path, data)
    img = Image.load(seg_path)
    result = volume(img, {"bladder": 1})
    assert "bladder" in result
    assert abs(result["bladder"] - 64.0) < 1e-6


def test_volume_dir_creates_csv(tmp_path):
    from uroseg.tools.volume import volume_dir

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    for i in range(3):
        data = np.zeros((4, 4, 4), dtype=np.uint8)
        data[0, 0, 0] = 1
        _make_seg(seg_dir, data, zooms=(1.0, 1.0, 1.0), name=f"case{i:02d}.nii.gz")

    out_csv = tmp_path / "volumes.csv"
    volume_dir(seg_dir, out_csv, {"bladder": 1}, quiet=True)

    assert out_csv.exists()
    with out_csv.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    for row in rows:
        assert "filename" in row
        assert "bladder" in row
        assert abs(float(row["bladder"]) - 1.0) < 1e-6


def test_volume_dir_skips_existing(tmp_path):
    from uroseg.tools.volume import volume_dir

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    _make_seg(seg_dir, data, name="a.nii.gz")

    out_csv = tmp_path / "out.csv"
    out_csv.write_text("sentinel")
    volume_dir(seg_dir, out_csv, {"bladder": 1}, overwrite=False, quiet=True)
    assert out_csv.read_text() == "sentinel"


def test_volume_dir_overwrites(tmp_path):
    from uroseg.tools.volume import volume_dir

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0, 0, 0] = 1
    _make_seg(seg_dir, data, zooms=(1.0, 1.0, 1.0), name="a.nii.gz")

    out_csv = tmp_path / "out.csv"
    out_csv.write_text("old content")
    volume_dir(seg_dir, out_csv, {"bladder": 1}, overwrite=True, quiet=True)
    assert out_csv.read_text() != "old content"


def test_volume_cli_single_file_stdout(tmp_path, capsys):
    from uroseg.tools.volume import main
    import sys

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1, 1, 1] = 1
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    sys.argv = ["volume", "--seg", str(seg), "--labels", "1:bladder"]
    main()
    out = capsys.readouterr().out
    assert "bladder" in out
    assert "mm³" in out


def test_volume_cli_single_file_to_csv(tmp_path):
    from uroseg.tools.volume import main
    import sys

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1, 1, 1] = 1
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    out_csv = tmp_path / "out.csv"
    sys.argv = [
        "volume",
        "--seg",
        str(seg),
        "--out",
        str(out_csv),
        "--labels",
        "1:bladder",
    ]
    main()
    assert out_csv.exists()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 1
    assert rows[0]["filename"] == seg.stem.removesuffix(".nii")


def test_volume_cli_labels_multiple_pairs(tmp_path, capsys):
    """--labels/-l accepts multiple LABEL:NAME pairs, e.g. -l 1:prostate 2:tz 3:pz."""
    from uroseg.tools.volume import main
    import sys

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0, 0, 0] = 1
    data[1, 1, 1] = 2
    data[2, 2, 2] = 3
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    sys.argv = [
        "volume",
        "--seg",
        str(seg),
        "--labels",
        "1:prostate",
        "2:tz",
        "3:pz",
    ]
    main()
    out = capsys.readouterr().out
    assert "prostate: 1.0 mm³" in out
    assert "tz: 1.0 mm³" in out
    assert "pz: 1.0 mm³" in out


def test_volume_cli_labels_repeated_name_groups_into_list(tmp_path, capsys):
    """Repeated names combine their labels, e.g. -l 1:prostate 2:prostate."""
    from uroseg.tools.volume import main
    import sys

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0, 0, 0] = 1
    data[1, 1, 1] = 2
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    sys.argv = [
        "volume",
        "--seg",
        str(seg),
        "--labels",
        "1:prostate",
        "2:prostate",
    ]
    main()
    out = capsys.readouterr().out
    assert "prostate: 2.0 mm³" in out


def test_volume_cli_labels_json_file(tmp_path, capsys):
    """A single --labels argument ending in .json is loaded and normalized
    (accepts TotalSegmentator-style int-keyed class maps)."""
    import json
    from uroseg.tools.volume import main
    import sys

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[0, 0, 0] = 1
    seg = _make_seg(tmp_path, data, zooms=(1.0, 1.0, 1.0))
    labels_json = tmp_path / "labels.json"
    labels_json.write_text(json.dumps({"1": "prostate"}))
    sys.argv = ["volume", "--seg", str(seg), "--labels", str(labels_json)]
    main()
    out = capsys.readouterr().out
    assert "prostate: 1.0 mm³" in out


def test_volume_cli_invalid_labels_pair_nice_error(tmp_path, capsys):
    """A malformed LABEL:NAME pair exits 1 with a clear message, not a traceback."""
    from uroseg.tools.volume import main
    import sys
    import pytest

    seg = _make_seg(tmp_path, np.zeros((4, 4, 4), dtype=np.uint8))
    sys.argv = ["volume", "--seg", str(seg), "--labels", "notanumber:prostate"]
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "notanumber" in err


def test_volume_cli_unknown_model_nice_error(tmp_path, capsys):
    """An unknown --model exits 1 with a clear message, not a traceback."""
    from uroseg.tools.volume import main
    import sys
    import pytest

    seg = _make_seg(tmp_path, np.zeros((4, 4, 4), dtype=np.uint8))
    sys.argv = ["volume", "--seg", str(seg), "--model", "not_a_real_model"]
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "not_a_real_model" in err


def test_volume_public_api():
    import uroseg

    for name in ["volume", "volume_file", "volume_dir"]:
        assert hasattr(uroseg, name), f"uroseg.{name} missing"
        assert callable(getattr(uroseg, name))


def test_volume_dir_seg_suffix_filter(tmp_path):
    from uroseg.tools.volume import volume_dir

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    data_with_label = np.zeros((4, 4, 4), dtype=np.uint8)
    data_with_label[0, 0, 0] = 1
    data_empty = np.zeros((4, 4, 4), dtype=np.uint8)
    _make_seg(seg_dir, data_with_label, zooms=(1.0, 1.0, 1.0), name="case01_seg.nii.gz")
    _make_seg(seg_dir, data_empty, zooms=(1.0, 1.0, 1.0), name="case01_img.nii.gz")

    out_csv = tmp_path / "volumes.csv"
    volume_dir(
        seg_dir, out_csv, {"bladder": 1}, seg_suffix="_seg", overwrite=True, quiet=True
    )

    import csv

    assert out_csv.exists()
    with out_csv.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert "case01_seg" in rows[0]["filename"]
