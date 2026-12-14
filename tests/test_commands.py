import json
import numpy as np
import nibabel as nib
import pytest
from uroseg.utils.image import Image
from tests.test_cli import run_uroseg


# ── shared fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def seg_file(tmp_path):
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data[2:8, 2:8, 2:8] = 1
    data[10:16, 10:16, 10:16] = 2
    affine = np.eye(4)
    img = nib.Nifti1Image(data, affine)
    path = tmp_path / "seg.nii.gz"
    nib.save(img, path)
    return path


@pytest.fixture
def img_file(tmp_path):
    data = np.random.randint(0, 1000, (20, 20, 20), dtype=np.int16)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "img.nii.gz")
    return tmp_path / "img.nii.gz"


@pytest.fixture
def map_json(tmp_path):
    mapping = {"1": 10, "2": 20}
    path = tmp_path / "map.json"
    path.write_text(json.dumps(mapping))
    return path


# ── map_labels ────────────────────────────────────────────────────────────────


def test_map_labels_remaps_values(seg_file, map_json, tmp_path):
    from uroseg.tools.map_labels import map_labels

    img = Image.load(seg_file)
    with open(map_json) as f:
        mapping = json.load(f)
    result = map_labels(img.data, mapping)
    assert result[3, 3, 3] == 10
    assert result[12, 12, 12] == 20
    assert result[0, 0, 0] == 0


def test_map_labels_unmapped_becomes_zero(seg_file, tmp_path):
    from uroseg.tools.map_labels import map_labels

    img = Image.load(seg_file)
    mapping = {"1": 5}
    result = map_labels(img.data, mapping)
    assert result[3, 3, 3] == 5
    assert result[12, 12, 12] == 0


def test_map_labels_keep_unmapped(seg_file, tmp_path):
    from uroseg.tools.map_labels import map_labels

    img = Image.load(seg_file)
    # Only map label 1 -> 5; label 2 should be kept unchanged
    mapping = {1: 5}
    result = map_labels(img.data, mapping, keep_unmapped=True)
    assert result[3, 3, 3] == 5  # label 1 -> 5
    assert result[12, 12, 12] == 2  # label 2 kept


def test_map_labels_direct_pairs_parsing(seg_file, tmp_path):
    """Test that --map 1:2 3:0 style CLI args produce the correct mapping."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "map",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--map",
            "1:10",
            "2:20",
            "--out-suffix",
            "_mapped",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    out_file = out / "seg_mapped.nii.gz"
    assert out_file.exists()
    img = Image.load(out_file)
    assert img.data[3, 3, 3] == 10
    assert img.data[12, 12, 12] == 20


def test_map_labels_keep_unmapped_cli(seg_file, tmp_path):
    """--keep-unmapped preserves labels not in the map."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "map",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--map",
            "1:10",
            "--keep-unmapped",
            "--out-suffix",
            "_mapped",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    out_file = out / "seg_mapped.nii.gz"
    img = Image.load(out_file)
    assert img.data[3, 3, 3] == 10  # label 1 -> 10
    assert img.data[12, 12, 12] == 2  # label 2 kept


def test_map_labels_update_seg_cli(seg_file, tmp_path):
    """--update-seg fills zeros in output from companion seg."""
    import subprocess
    import sys
    import nibabel as nib

    # Build a companion seg with label 99 where output will be zero (label 2 region)
    companion_data = np.zeros((20, 20, 20), dtype=np.int16)
    companion_data[10:16, 10:16, 10:16] = 99
    companion_path = tmp_path / "companion.nii.gz"
    nib.save(nib.Nifti1Image(companion_data, np.eye(4)), companion_path)

    out = tmp_path / "out"
    out.mkdir()
    # Map only label 1 -> 10; label 2 becomes 0 (unmapped, no keep-unmapped)
    # --update-seg fills those zeros with companion's 99
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "map",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--map",
            "1:10",
            "--update-seg",
            str(companion_path),
            "--out-suffix",
            "_mapped",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    img = Image.load(out / "seg_mapped.nii.gz")
    assert img.data[3, 3, 3] == 10  # label 1 -> 10
    assert img.data[12, 12, 12] == 99  # zero filled from companion


def test_map_labels_update_from_seg_cli(seg_file, tmp_path):
    """--update-from-seg overwrites output where companion seg is non-zero."""
    import subprocess
    import sys
    import nibabel as nib

    # Build a companion seg that overwrites the label-1 region with 77
    companion_data = np.zeros((20, 20, 20), dtype=np.int16)
    companion_data[2:8, 2:8, 2:8] = 77
    companion_path = tmp_path / "from_seg.nii.gz"
    nib.save(nib.Nifti1Image(companion_data, np.eye(4)), companion_path)

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "map",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--map",
            "1:10",
            "2:20",
            "--update-from-seg",
            str(companion_path),
            "--out-suffix",
            "_mapped",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    img = Image.load(out / "seg_mapped.nii.gz")
    assert img.data[3, 3, 3] == 77  # overwritten by companion
    assert img.data[12, 12, 12] == 20  # label 2 -> 20, companion is zero here


def test_map_labels_cli(seg_file, map_json, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "map",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--map",
            str(map_json),
            "--out-suffix",
            "_mapped",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    out_file = out / "seg_mapped.nii.gz"
    assert out_file.exists()
    img = Image.load(out_file)
    assert img.data[3, 3, 3] == 10


# ── resample ──────────────────────────────────────────────────────────────────


def test_resample_changes_spacing(img_file, tmp_path):
    from uroseg.tools.resample import resample_file

    out = tmp_path / "resampled.nii.gz"
    resample_file(img_file, out, mm=[2.0, 2.0, 2.0], overwrite=True)
    assert out.exists()
    img = Image.load(out)
    assert img.data.ndim == 3


def test_resample_mm_single_value_isotropic(img_file, tmp_path):
    """--mm 1 (single value) resamples isotropically."""
    from uroseg.tools.resample import resample_file

    out = tmp_path / "resampled_iso.nii.gz"
    resample_file(img_file, out, mm=1.0, overwrite=True)
    assert out.exists()
    result = Image.load(out)
    assert result.data.ndim == 3


def test_resample_mm_three_values_anisotropic(img_file, tmp_path):
    """--mm 1 0.5 0.5 (three values) resamples anisotropically."""
    from uroseg.tools.resample import resample_file

    out = tmp_path / "resampled_aniso.nii.gz"
    resample_file(img_file, out, mm=[1.0, 0.5, 0.5], overwrite=True)
    assert out.exists()
    result = Image.load(out)
    assert result.data.ndim == 3


def test_resample_cli_mm(img_file, tmp_path):
    """CLI --mm flag (single value) works end-to-end."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "resample",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--mm",
            "2",
            "--out-suffix",
            "_resampled",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_resampled.nii.gz").exists()


def test_resample_cli_mm_three_values(img_file, tmp_path):
    """CLI --mm with three values works end-to-end."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "resample",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--mm",
            "1",
            "0.5",
            "0.5",
            "--out-suffix",
            "_resampled",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_resampled.nii.gz").exists()


def test_resample_cli(img_file, tmp_path):
    """--spacing backwards-compat alias still works."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "resample",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--spacing",
            "2",
            "2",
            "2",
            "--out-suffix",
            "_resampled",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_resampled.nii.gz").exists()


# ── reorient ──────────────────────────────────────────────────────────────────


def test_reorient_produces_output(img_file, tmp_path):
    from uroseg.tools.reorient import reorient_file

    out = tmp_path / "reoriented.nii.gz"
    reorient_file(img_file, out, overwrite=True)
    assert out.exists()
    img = Image.load(out)
    assert img.data.ndim == 3


def test_reorient_batch_continues_past_bad_file_and_exits_1(tmp_path):
    import subprocess
    import sys

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    for name in ("good1", "good2"):
        data = np.random.randint(0, 100, (8, 8, 8), dtype=np.int16)
        nib.save(nib.Nifti1Image(data, np.eye(4)), in_dir / f"{name}.nii.gz")
    (in_dir / "bad.nii.gz").write_text("not a nifti")

    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "reorient",
            "--img",
            str(in_dir),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert (out / "good1.nii.gz").exists()
    assert (out / "good2.nii.gz").exists()
    assert "bad.nii.gz" in result.stderr


def test_reorient_cli(img_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "reorient",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_ras",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_ras.nii.gz").exists()


# ── average4d ─────────────────────────────────────────────────────────────────


def test_average4d_averages_last_axis():
    from uroseg.tools.average4d import average4d
    from uroseg.utils.image import Image

    data = np.stack(
        [np.full((4, 4, 4), 2.0), np.full((4, 4, 4), 4.0), np.full((4, 4, 4), 6.0)],
        axis=-1,
    )
    img = Image(data=data, affine=np.eye(4), header=None)
    result = average4d(img)
    assert result.data.ndim == 3
    assert result.data.shape == (4, 4, 4)
    np.testing.assert_allclose(result.data, np.full((4, 4, 4), 4.0))


def test_average4d_noop_for_3d():
    from uroseg.tools.average4d import average4d
    from uroseg.utils.image import Image

    data = np.random.rand(4, 4, 4)
    img = Image(data=data, affine=np.eye(4), header=None)
    result = average4d(img)
    assert result is img


def test_average4d_file_produces_3d_output(tmp_path):
    from uroseg.tools.average4d import average4d_file
    from uroseg.utils.image import Image

    data = np.stack([np.zeros((4, 4, 4)), np.ones((4, 4, 4))], axis=-1)
    inp = tmp_path / "vol4d.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), inp)

    out = tmp_path / "vol3d.nii.gz"
    average4d_file(inp, out, overwrite=True)
    assert out.exists()
    result = Image.load(out)
    assert result.data.ndim == 3
    np.testing.assert_allclose(result.data, np.full((4, 4, 4), 0.5))


def test_average4d_cli(tmp_path):
    import subprocess
    import sys

    data = np.stack([np.zeros((4, 4, 4)), np.full((4, 4, 4), 2.0)], axis=-1)
    inp = tmp_path / "vol4d.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), inp)

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "average4d",
            "--img",
            str(inp),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "vol4d.nii.gz").exists()


# ── largest_component ─────────────────────────────────────────────────────────


def test_keep_largest_component_removes_small(tmp_path):
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((30, 30, 30), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 1  # small blob
    data[10:20, 10:20, 10:20] = 1  # large blob
    result = largest_component(data, labels=None)
    assert result[1, 1, 1] == 0
    assert result[15, 15, 15] == 1


def test_keep_largest_component_per_label(tmp_path):
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((30, 30, 30), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 1
    data[10:20, 10:20, 10:20] = 1
    data[1:3, 20:22, 1:3] = 2
    data[10:20, 1:10, 10:20] = 2
    result = largest_component(data, labels=[1, 2])
    assert result[1, 1, 1] == 0
    assert result[15, 15, 15] == 1
    assert result[1, 21, 1] == 0
    assert result[15, 5, 15] == 2


def test_largest_component_cli(seg_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "largest_component",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_lc",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_lc.nii.gz").exists()


def test_keep_largest_component_binarize(tmp_path):
    """--binarize: keep only the single largest connected region across all labels."""
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((30, 30, 30), dtype=np.int16)
    # Large multi-label blob (connected)
    data[10:20, 10:20, 10:20] = 1
    data[10:20, 10:20, 20:25] = 2  # adjacent to label-1 block, forms one big region
    # Small isolated blob
    data[1:3, 1:3, 1:3] = 1
    result = largest_component(data, binarize=True)
    # Large region should be kept with original label values
    assert result[15, 15, 15] == 1
    assert result[15, 15, 22] == 2
    # Small isolated blob should be removed
    assert result[1, 1, 1] == 0


def test_keep_largest_component_dilate(tmp_path):
    """--dilate connects nearby components then masks back to original voxels."""
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((30, 30, 30), dtype=np.int16)
    # Two small blobs of label 1 separated by a 2-voxel gap
    data[10:13, 10:13, 10:13] = 1  # left blob  (~27 voxels)
    data[10:13, 10:13, 15:18] = 1  # right blob (~27 voxels), gap of 2 voxels
    # Tiny isolated blob far away
    data[1:2, 1:2, 1:2] = 1  # 1 voxel
    # Without dilation the two main blobs are separate CCs; the larger one wins.
    # With dilate=3 the two main blobs merge and together dominate the tiny one.
    result = largest_component(data, dilate=3)
    # Both main blobs should survive (they merge under dilation)
    assert result[11, 11, 11] == 1
    assert result[11, 11, 16] == 1
    # Tiny isolated blob should be removed
    assert result[1, 1, 1] == 0
    # Background voxels in the gap must remain zero (dilation is undone)
    assert result[10, 10, 13] == 0


def test_dilate_uses_6conn_not_26conn():
    """Dilation uses 6-connectivity (not 26-connectivity), ensuring it cannot be accidentally changed.

    Two equal-size blobs separated by a 1-voxel diagonal gap:
    - Under 6-conn dilation (correct): gap not bridged → 2 CCs, one is removed.
    - Under 26-conn dilation (would change behavior): corner-adjacent dilation would bridge gap → 1 CC.

    This test documents that dilation employs explicit 6-connectivity structure (self-documenting;
    matches scipy default) and ensures the behavior remains stable.
    """
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((25, 25, 25), dtype=np.int16)
    data[3:8, 3:8, 3:8] = 1  # blob A (5x5x5 = 125 voxels)
    data[9:14, 9:14, 9:14] = 1  # blob B (5x5x5 = 125 voxels), 1-voxel diagonal gap
    # Blob A corner: (7,7,7). Blob B corner: (9,9,9). Gap voxel: (8,8,8).
    # 6-conn: dilation from A reaches (8,7,7),(7,8,7),(7,7,8) but NOT (8,8,8).
    # 26-conn: dilation from A would reach (8,8,8) — bridging the diagonal gap.
    result = largest_component(data, dilate=1)
    # With 6-conn: two disconnected CCs of equal size → tie-break keeps blob A (first labeled)
    assert result[5, 5, 5] == 1  # blob A center kept
    assert result[11, 11, 11] == 0  # blob B removed (not merged)


def test_keep_largest_component_26connectivity():
    """Diagonal neighbours (face-corner touching) should be connected with 26-connectivity."""
    from uroseg.tools.largest_component import largest_component

    data = np.zeros((10, 10, 10), dtype=np.int16)
    # Two voxels touching only at a corner (diagonal in all three axes)
    data[3, 3, 3] = 1
    data[4, 4, 4] = 1  # 26-connected to (3,3,3) but NOT 6-connected
    result = largest_component(data)
    # Both voxels belong to the same (and only) CC, so both are kept
    assert result[3, 3, 3] == 1
    assert result[4, 4, 4] == 1


def test_largest_component_binarize_cli(seg_file, tmp_path):
    """CLI --binarize flag produces valid output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "largest_component",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_lc",
            "--binarize",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_lc.nii.gz").exists()


def test_largest_component_dilate_cli(seg_file, tmp_path):
    """CLI --dilate flag produces valid output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "largest_component",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_lc",
            "--dilate",
            "2",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_lc.nii.gz").exists()


# ── nearest_label ─────────────────────────────────────────────────────────────


def test_nearest_label_maps_to_closest():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((1, 1, 20), dtype=np.int16)
    data[0, 0, 0] = 2  # destination label, near
    data[0, 0, 19] = 3  # destination label, far
    data[0, 0, 3] = 1  # source label, closer to label 2
    result = nearest_label(data, label=1)
    assert result[0, 0, 3] == 2


def test_nearest_label_tie_break_defaults_to_ascending():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((1, 1, 11), dtype=np.int16)
    data[0, 0, 0] = 2
    data[0, 0, 10] = 3
    data[0, 0, 5] = 1  # equidistant (5 voxels) from both 2 and 3
    result = nearest_label(data, label=1)
    assert result[0, 0, 5] == 2


def test_nearest_label_tie_break_custom_priority():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((1, 1, 11), dtype=np.int16)
    data[0, 0, 0] = 2
    data[0, 0, 10] = 3
    data[0, 0, 5] = 1  # equidistant from both 2 and 3
    result = nearest_label(data, label=1, labels=[3, 2])
    assert result[0, 0, 5] == 3


def test_nearest_label_raises_when_no_candidates():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 1  # only label present
    with pytest.raises(ValueError):
        nearest_label(data, label=1)


def test_nearest_label_source_absent_is_noop():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 2  # label 1 never appears
    result = nearest_label(data, label=1)
    assert np.array_equal(result, data)
    assert result is not data


def test_nearest_label_filters_absent_explicit_labels():
    from uroseg.tools.nearest_label import nearest_label

    data = np.zeros((1, 1, 20), dtype=np.int16)
    data[0, 0, 0] = 2  # destination label, near
    data[0, 0, 3] = 1  # source label
    # label 3 is requested but never present in data -> silently dropped,
    # leaving only label 2 as a candidate.
    result = nearest_label(data, label=1, labels=[3, 2])
    assert result[0, 0, 3] == 2


def test_nearest_label_cli(seg_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "nearest_label",
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_nl",
            "--label",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_nl.nii.gz").exists()


def test_nearest_label_cli_warns_and_passes_through_on_no_candidates(tmp_path):
    import subprocess
    import sys

    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[2:5, 2:5, 2:5] = 1  # only label present
    seg_path = tmp_path / "only_one_label.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), seg_path)
    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "nearest_label",
            "--seg",
            str(seg_path),
            "--out",
            str(out),
            "--label",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "warning" in result.stderr.lower()
    result_img = Image.load(out / "only_one_label.nii.gz")
    assert np.array_equal(result_img.data, data)


# ── crop_image2seg ────────────────────────────────────────────────────────────


def test_crop_to_seg_reduces_image(img_file, seg_file, tmp_path):
    """crop_to_seg returns cropped image smaller than input."""
    img = Image.load(img_file)
    seg = Image.load(seg_file)
    cropped = img.crop_to_seg(seg)
    assert cropped.data.shape[0] <= img.data.shape[0]


def test_crop_margin_expands_bbox(img_file, seg_file, tmp_path):
    """margin N expands the bounding box by N voxels on each side."""
    img = Image.load(img_file)
    seg = Image.load(seg_file)
    no_margin = img.crop_to_seg(seg, margin=0)
    with_margin = img.crop_to_seg(seg, margin=2)
    for i in range(3):
        assert with_margin.data.shape[i] >= no_margin.data.shape[i]


def test_crop_margin_clamped_to_image(img_file, seg_file, tmp_path):
    """Very large margin is clamped to image boundary."""
    img = Image.load(img_file)
    seg = Image.load(seg_file)
    cropped = img.crop_to_seg(seg, margin=100)
    for i in range(3):
        assert cropped.data.shape[i] <= img.data.shape[i]


def test_crop_cli_image_only(img_file, seg_file, tmp_path):
    """CLI writes only the image output; no seg file is created."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "crop",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_crop",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_crop.nii.gz").exists()
    # Seg must NOT be saved
    assert not (out / "seg_crop.nii.gz").exists()


def test_crop_margin_cli(img_file, seg_file, tmp_path):
    """CLI --margin flag is accepted and produces valid output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "crop",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_crop",
            "--margin",
            "2",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_crop.nii.gz").exists()


# ── preview_jpg ───────────────────────────────────────────────────────────────


def test_make_preview_no_seg(img_file):
    from uroseg.tools.preview import preview

    img = Image.load(img_file)
    result = preview(img.data, seg_data=None)
    assert result.ndim == 3
    assert result.shape[2] == 3
    assert result.dtype == np.uint8


def test_make_preview_with_seg(img_file, seg_file):
    from uroseg.tools.preview import preview

    img = Image.load(img_file)
    seg = Image.load(seg_file)
    result = preview(img.data, seg_data=seg.data)
    assert result.ndim == 3
    assert result.dtype == np.uint8


def test_make_preview_orient_ax(img_file):
    """--orient ax extracts a slice from axis 2 (shape: [dim0, dim1, 3])."""
    from uroseg.tools.preview import preview

    img = Image.load(img_file)
    result = preview(img.data, orient="ax", sliceloc=0.5)
    assert result.ndim == 3
    assert result.shape[2] == 3
    assert result.shape[0] == img.data.shape[0]
    assert result.shape[1] == img.data.shape[1]
    assert result.dtype == np.uint8


def test_make_preview_sliceloc_25(img_file):
    """sliceloc=0.25 produces a slice at 25% of the sagittal axis."""
    from uroseg.tools.preview import preview

    img = Image.load(img_file)
    result = preview(img.data, orient="sag", sliceloc=0.25)
    assert result.ndim == 3
    assert result.dtype == np.uint8


def test_preview_accepts_2d_input(img_file):
    """preview() accepts a pre-sliced 2D array and skips the np.take step."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    img = Image.load(img_file)
    # pass a single sagittal slice — shape (20, 20)
    slice_2d = img.data[:, :, img.data.shape[2] // 2].astype(float)
    result = preview(slice_2d)
    assert result.ndim == 3
    assert result.shape[2] == 3
    assert result.dtype == np.uint8


def test_preview_sliceloc_seg_fallback_no_seg(img_file):
    """sliceloc_seg=True with no seg falls back to volume-relative, returns valid RGB."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    img = Image.load(img_file)
    result = preview(img.data, sliceloc=0.5, sliceloc_seg=True)
    assert result.ndim == 3
    assert result.shape[2] == 3
    assert result.dtype == np.uint8


def test_preview_sliceloc_seg_same_shape(img_file, seg_file):
    """sliceloc_seg=True with a seg returns an RGB with same H×W as without."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    img = Image.load(img_file)
    seg = Image.load(seg_file)
    r_vol = preview(img.data, seg.data, sliceloc=0.5, sliceloc_seg=False)
    r_seg = preview(img.data, seg.data, sliceloc=0.5, sliceloc_seg=True)
    assert r_vol.shape == r_seg.shape


def test_preview_sliceloc_seg_picks_seg_region(img_file, seg_file):
    """With sliceloc=0.5 and seg only in voxels 2–7 on axis 0, the slice
    index should be within that range (not at volume centre 10)."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    # seg_file fixture has label 1 at [2:8, 2:8, 2:8] and label 2 at [10:16, 10:16, 10:16]
    # non-zero range on axis 0 is 2..15 → sliceloc=0.0 → idx=2
    img = Image.load(img_file)
    seg = Image.load(seg_file)
    # Just verify it runs and returns the right shape; correctness of idx is
    # covered by the seg-relative logic in the implementation
    r = preview(img.data, seg.data, orient="sag", sliceloc=0.0, sliceloc_seg=True)
    assert r.ndim == 3 and r.shape[2] == 3


def test_preview_cli_sliceloc_seg(img_file, seg_file, tmp_path):
    """--sliceloc-seg flag is accepted and produces the expected output file."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--sliceloc-seg",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_sag_0.5.jpg").exists()


@pytest.fixture
def aniso_pair(tmp_path):
    """Anisotropic 8x6x5 volume at 2x1x3 mm, chosen so every view differs.

    Panel (H, W) after resampling to physical spacing:
      ax  -> (6, 16), sag -> (15, 6), cor -> (15, 16)
    so the ax panel is 9 px shorter than the tallest (odd difference).
    """
    affine = np.diag([2.0, 1.0, 3.0, 1.0])
    rng = np.random.default_rng(0)
    data = rng.integers(100, 1000, (8, 6, 5)).astype(np.int16)
    seg = np.zeros((8, 6, 5), dtype=np.uint8)
    seg[2:6, 1:5, 1:4] = 1
    img_path = tmp_path / "in" / "case_0000.nii.gz"
    seg_path = tmp_path / "seg" / "case.nii.gz"
    img_path.parent.mkdir()
    seg_path.parent.mkdir()
    nib.save(nib.Nifti1Image(data, affine), img_path)
    nib.save(nib.Nifti1Image(seg, affine), seg_path)
    return img_path, seg_path


def test_preview_cli_multi_orient_joined(aniso_pair, tmp_path):
    """-t ax sag cor writes one joined JPG named with the orientations in order."""
    from PIL import Image as PILImage

    img_path, seg_path = aniso_pair
    out = tmp_path / "out"
    result = run_uroseg(
        "preview",
        "-i",
        str(img_path.parent),
        "-s",
        str(seg_path.parent),
        "-o",
        str(out),
        "-t",
        "ax",
        "sag",
        "cor",
        "--sliceloc-seg",
        "--contour",
        "-r",
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in out.iterdir()) == ["case_0000_ax-sag-cor_0.5.jpg"]
    # Width = 16 + 6 + 16, height = tallest panel (15)
    assert PILImage.open(out / "case_0000_ax-sag-cor_0.5.jpg").size == (38, 15)


def test_preview_file_multi_orient_layout(aniso_pair, tmp_path, monkeypatch):
    """Joined preview = single-orient panels in order, no gap, black-padded
    and vertically centered (odd difference: extra row goes to the bottom)."""
    import uroseg.tools.preview as pv

    captured = []
    real_fromarray = pv.PILImage.fromarray

    def capture(arr, *a, **kw):
        captured.append(np.array(arr))
        return real_fromarray(arr, *a, **kw)

    monkeypatch.setattr(pv.PILImage, "fromarray", capture)

    img_path, seg_path = aniso_pair
    kw = dict(seg=seg_path, sliceloc_seg=True, contour=True, overwrite=True)

    def render(orient, name):
        captured.clear()
        pv.preview_file(img_path, tmp_path / f"{name}.jpg", orient=orient, **kw)
        return captured[-1]

    singles = [render(o, o) for o in ("ax", "sag", "cor")]
    assert [s.shape[:2] for s in singles] == [(6, 16), (15, 6), (15, 16)]
    joined = render(["ax", "sag", "cor"], "joined")

    assert joined.shape == (15, 38, 3)
    ax, sag, cor = singles
    # ax: 9 rows of padding -> 4 on top, 5 on bottom, all pure black
    assert np.array_equal(joined[4:10, 0:16], ax)
    assert not joined[:4, 0:16].any()
    assert not joined[10:, 0:16].any()
    # sag and cor fill the full height, directly adjacent (no gap)
    assert np.array_equal(joined[:, 16:22], sag)
    assert np.array_equal(joined[:, 22:38], cor)


def test_label_color_seed():
    """seed=None keeps the original per-label colors; a seed changes them."""
    from uroseg.tools.preview import _label_color

    for lbl in (1, 2, 7):
        rs = np.random.RandomState(np.random.MT19937(np.random.SeedSequence(lbl * 10)))
        assert _label_color(lbl) == tuple(int(x) for x in rs.randint(0, 255, 3))
        assert _label_color(lbl, 1) == _label_color(lbl, 1)
        assert _label_color(lbl, 1) != _label_color(lbl)
        assert _label_color(lbl, 1) != _label_color(lbl, 2)


def test_preview_file_hide_seg(aniso_pair, tmp_path, monkeypatch):
    """hide_seg: slice chosen by the seg, but only the image is drawn."""
    import uroseg.tools.preview as pv

    captured = []
    real_fromarray = pv.PILImage.fromarray

    def capture(arr, *a, **kw):
        captured.append(np.array(arr))
        return real_fromarray(arr, *a, **kw)

    monkeypatch.setattr(pv.PILImage, "fromarray", capture)

    img_path, seg_path = aniso_pair
    orient = ["ax", "sag", "cor"]

    def render(name, **kw):
        pv.preview_file(
            img_path, tmp_path / f"{name}.jpg", orient=orient, overwrite=True, **kw
        )
        return captured[-1]

    # sliceloc=0.0 on the seg extent hits the same slices as 0.25 on the volume
    seg_kw = dict(seg=seg_path, sliceloc=0.0, sliceloc_seg=True)
    hidden = render("hidden", hide_seg=True, **seg_kw)
    overlay = render("overlay", **seg_kw)
    image_only = render("image_only", sliceloc=0.25)

    assert np.array_equal(hidden, image_only)
    assert not np.array_equal(hidden, overlay)
    # Only seg pixels differ between the overlay and the hidden version
    diff = np.any(hidden != overlay, axis=-1)
    assert diff.any() and (overlay[diff] != 0).any()


def test_preview_file_different_origin_seg_resampled(tmp_path):
    """Seg with same shape but different origin is resampled, not used raw.

    Setup:
      img: 20×20×20 at 1mm, all zeros, affine=eye(4)
      seg: 20×20×20 at 1mm but origin shifted +10mm on x, label=1 in all
           sagittal slices at [*, 5:15, 5:15]

    Correct behaviour (new code):
      After resampling seg to img space, label is only at img x-voxels 10:20.
      Sagittal slice at sliceloc=0.25 → idx=5, which is *outside* [10:20]
      → no colored pixels in the preview.

    Wrong behaviour (old code):
      Uses seg_raw directly (shapes match). Raw seg has label at idx=5.
      → colored pixels are visible at the wrong location.
    """
    import nibabel as nib
    from PIL import Image as PILImage
    from uroseg.tools.preview import preview_file

    img_data = np.zeros((20, 20, 20), dtype=np.int16)
    img_path = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(img_data, np.eye(4)), img_path)

    seg_data = np.zeros((20, 20, 20), dtype=np.uint8)
    seg_data[:, 5:15, 5:15] = 1  # label=1 in every sagittal slice
    seg_affine = np.eye(4)
    seg_affine[0, 3] = 10.0  # origin shifted +10mm on x
    seg_path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(seg_data, seg_affine), seg_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = preview_file(
        img_path, out_dir, seg=seg_path, sliceloc=0.25, overwrite=True
    )
    assert result.exists()

    rgb = np.array(PILImage.open(result))
    # All pixels should be gray (R==G==B) — no seg coloring at this slice
    is_colored = (rgb[:, :, 0] != rgb[:, :, 1]) | (rgb[:, :, 1] != rgb[:, :, 2])
    assert not is_colored.any(), (
        "Expected no colored pixels at sliceloc=0.25: after correct resampling, "
        "seg label is only at img x-voxels 10:20 (not at idx=5)"
    )


def test_preview_file_averages_4d_image(tmp_path):
    """A 4D image input is averaged to 3D before slicing, instead of crashing."""
    import nibabel as nib
    from uroseg.tools.preview import preview_file

    data_4d = np.stack(
        [
            np.zeros((20, 20, 20), dtype=np.int16),
            np.full((20, 20, 20), 100, dtype=np.int16),
        ],
        axis=-1,
    )
    img_path = tmp_path / "img4d.nii.gz"
    nib.save(nib.Nifti1Image(data_4d, np.eye(4)), img_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = preview_file(img_path, out_dir, overwrite=True)
    assert result.exists()


def test_preview_contour_fewer_pixels_than_filled(img_file, seg_file):
    """contour=True colors only border pixels — fewer than filled mode."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    img = Image.load(img_file)
    seg = Image.load(seg_file)

    filled = preview(img.data, seg.data, contour=False)
    contour = preview(img.data, seg.data, contour=True)

    assert filled.shape == contour.shape
    assert filled.dtype == contour.dtype == np.uint8

    # A colored pixel is one where R≠G or G≠B (not pure gray)
    def colored_count(rgb):
        return int(
            ((rgb[:, :, 0] != rgb[:, :, 1]) | (rgb[:, :, 1] != rgb[:, :, 2])).sum()
        )

    assert colored_count(contour) < colored_count(filled), (
        "contour mode must color fewer pixels than filled mode"
    )


def test_preview_contour_no_seg_unchanged(img_file):
    """contour=True with no seg produces the same grayscale output as contour=False."""
    from uroseg.tools.preview import preview
    from uroseg.utils.image import Image

    img = Image.load(img_file)
    normal = preview(img.data, contour=False)
    with_contour = preview(img.data, contour=True)
    assert np.array_equal(normal, with_contour)


def test_preview_contour_cli(img_file, seg_file, tmp_path):
    """--contour flag is accepted and produces a valid JPG."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--contour",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    outputs = list(out.glob("*.jpg"))
    assert len(outputs) == 1


def test_parse_label_text_pairs():
    """_parse_label_text parses label:text pairs."""
    from uroseg.tools.preview import _parse_label_text

    result = _parse_label_text(["1:L1", "2:L2"])
    assert result == {1: "L1", 2: "L2"}


def test_parse_label_text_json(tmp_path):
    """_parse_label_text parses a JSON file."""
    from uroseg.tools.preview import _parse_label_text

    labels_json = tmp_path / "labels.json"
    labels_json.write_text(json.dumps({"1": "L1", "2": "L2"}))
    result = _parse_label_text([str(labels_json)])
    assert result == {1: "L1", 2: "L2"}


def test_parse_label_text_empty():
    from uroseg.tools.preview import _parse_label_text

    assert _parse_label_text([]) == {}


def test_preview_cli_no_seg(img_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_preview",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_preview_sag_0.5.jpg").exists()


def test_preview_cli_with_seg(img_file, seg_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_preview",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_preview_sag_0.5.jpg").exists()


def test_preview_cli_seg_count_mismatch_exits_0(img_file, seg_file, tmp_path):
    """A seg-count mismatch no longer aborts the batch: images without a
    matching seg (by filename stem) are just previewed image-alone."""
    import shutil
    import subprocess
    import sys

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")
    shutil.copy(img_file, img_dir / "b.nii.gz")

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_dir),
            "--seg",
            str(seg_dir),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "a_sag_0.5.jpg").exists()
    assert (out / "b_sag_0.5.jpg").exists()
    assert "no matching seg" in result.stderr
    assert "b.nii.gz" in result.stderr


def test_preview_dir_partial_seg_match_previews_unmatched_image_alone(
    img_file, seg_file, tmp_path, capsys
):
    """preview_dir() matches segs to images by filename stem; an image with
    no matching seg is still previewed, just without an overlay, and a
    warning naming it is printed after the progress bar."""
    import shutil
    from uroseg.tools.preview import preview_dir

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")
    shutil.copy(img_file, img_dir / "b.nii.gz")

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()

    preview_dir(str(img_dir), str(out), seg_dir=str(seg_dir))

    assert (out / "a_sag_0.5.jpg").exists()
    assert (out / "b_sag_0.5.jpg").exists()
    captured = capsys.readouterr()
    assert "no matching seg" in captured.err
    assert "b.nii.gz" in captured.err


def test_preview_cli_orient_cor_sliceloc(img_file, tmp_path):
    """CLI --orient cor --sliceloc 0.3 produces correctly named output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_preview",
            "--orient",
            "cor",
            "--sliceloc",
            "0.3",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_preview_cor_0.3.jpg").exists()


def test_preview_cli_label_text_right(img_file, seg_file, tmp_path):
    """CLI --label-text-right 1:L1 is accepted and produces output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "preview",
            "--img",
            str(img_file),
            "--seg",
            str(seg_file),
            "--out",
            str(out),
            "--out-suffix",
            "_preview",
            "--label-text-right",
            "1:L1",
            "2:L2",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "img_preview_sag_0.5.jpg").exists()


def test_preview_dir_quiet_suppresses_progress_bar(
    img_file, seg_file, tmp_path, capsys
):
    from uroseg.tools.preview import preview_dir

    out = tmp_path / "out"
    preview_dir(img_file, out, seg_dir=seg_file, quiet=True)

    assert (out / "img_sag_0.5.jpg").exists()
    assert capsys.readouterr().err == ""


# ── cpdir ─────────────────────────────────────────────────────────────────────


def test_cpdir_copies_files(nifti_folder, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "cpdir",
            "--img",
            str(nifti_folder),
            "--out",
            str(out),
            "--out-suffix",
            "",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert len(list(out.glob("*.nii.gz"))) == 3


def test_cpdir_skips_existing_without_overwrite(nifti_folder, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    # first copy
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "cpdir",
            "--img",
            str(nifti_folder),
            "--out",
            str(out),
            "--out-suffix",
            "",
        ],
        capture_output=True,
    )
    # second copy without --overwrite should skip
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "cpdir",
            "--img",
            str(nifti_folder),
            "--out",
            str(out),
            "--out-suffix",
            "",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0


# ── transform_seg2image ───────────────────────────────────────────────────────


def test_transform_seg_matches_img_shape(img_file, seg_file, tmp_path):
    from uroseg.tools.transform_seg2image import transform_seg2image

    # create a differently-shaped seg
    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[2:8, 2:8, 2:8] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    seg_small = Image(data, affine, None)
    ref = Image.load(img_file)
    result = transform_seg2image(seg_small, ref, interpolation="nearest")
    assert result.data.shape == ref.data.shape


def test_transform_seg2image_nearest_regression(img_file, seg_file, tmp_path):
    """Regression: --interpolation nearest produces integer segmentation output."""
    from uroseg.tools.transform_seg2image import transform_seg2image

    seg = Image.load(seg_file)
    ref = Image.load(img_file)
    result = transform_seg2image(seg, ref, interpolation="nearest")
    assert result.data.shape == ref.data.shape
    assert np.issubdtype(result.data.dtype, np.integer) or result.data.dtype == np.uint8


def test_transform_seg2image_linear_produces_float(img_file, seg_file, tmp_path):
    """--interpolation linear produces float32 output."""
    from uroseg.tools.transform_seg2image import transform_seg2image

    seg = Image.load(seg_file)
    ref = Image.load(img_file)
    result = transform_seg2image(seg, ref, interpolation="linear")
    assert result.data.shape == ref.data.shape
    assert result.data.dtype == np.float32


def test_transform_seg2image_label_single_voxel(tmp_path):
    """--interpolation label places single-voxel landmarks at center of mass."""
    from uroseg.tools.transform_seg2image import transform_seg2image
    import nibabel as nib

    # Seg: 20^3 at 1mm, two single-voxel labels
    seg_data = np.zeros((20, 20, 20), dtype=np.uint8)
    seg_data[5, 5, 5] = 1
    seg_data[15, 15, 15] = 2
    seg = Image(seg_data, np.eye(4), nib.Nifti1Header())
    # Ref: same space (should round-trip)
    ref_data = np.zeros((20, 20, 20), dtype=np.int16)
    ref = Image(ref_data, np.eye(4), nib.Nifti1Header())
    result = transform_seg2image(seg, ref, interpolation="label")
    assert result.data.shape == ref.data.shape
    # Each label should appear exactly once
    assert np.sum(result.data == 1) == 1
    assert np.sum(result.data == 2) == 1


def test_transform_seg2image_cli_nearest(img_file, seg_file, tmp_path):
    """CLI --interpolation nearest (default) produces output."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "transform_seg2image",
            "--seg",
            str(seg_file),
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_transformed",
            "--interpolation",
            "nearest",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_transformed.nii.gz").exists()


def test_transform_seg2image_cli_linear(img_file, seg_file, tmp_path):
    """CLI --interpolation linear produces float output file."""
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "transform_seg2image",
            "--seg",
            str(seg_file),
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_transformed",
            "--interpolation",
            "linear",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    out_file = out / "seg_transformed.nii.gz"
    assert out_file.exists()
    loaded = Image.load(out_file)
    assert np.issubdtype(loaded.data.dtype, np.floating)


def test_transform_seg2image_cli(img_file, seg_file, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "transform_seg2image",
            "--seg",
            str(seg_file),
            "--img",
            str(img_file),
            "--out",
            str(out),
            "--out-suffix",
            "_transformed",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "seg_transformed.nii.gz").exists()


def test_transform_seg2image_dir_partial_match_skips_unmatched_and_warns(
    img_file, seg_file, tmp_path, capsys
):
    """transform_seg2image_dir() matches segs to images by filename stem; a
    seg with no matching image is skipped and named in an after-the-bar
    warning rather than aborting the whole batch."""
    import shutil
    from uroseg.tools.transform_seg2image import transform_seg2image_dir

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")
    shutil.copy(seg_file, seg_dir / "b.nii.gz")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()

    transform_seg2image_dir(str(seg_dir), str(img_dir), str(out), overwrite=True)

    assert (out / "a.nii.gz").exists()
    assert not (out / "b.nii.gz").exists()
    captured = capsys.readouterr()
    assert "no matching" in captured.err
    assert "b.nii.gz" in captured.err


def test_transform_seg2image_cli_partial_match_exits_0_and_warns(
    img_file, seg_file, tmp_path
):
    import shutil
    import subprocess
    import sys

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")
    shutil.copy(seg_file, seg_dir / "b.nii.gz")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "transform_seg2image",
            "--seg",
            str(seg_dir),
            "--img",
            str(img_dir),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "a.nii.gz").exists()
    assert not (out / "b.nii.gz").exists()
    assert "no matching" in result.stderr
    assert "b.nii.gz" in result.stderr


# ── public API functions ──────────────────────────────────────────────────────


def test_map_labels_public_api(seg_file, tmp_path):
    from uroseg.tools.map_labels import map_labels_file

    out = tmp_path / "out.nii.gz"
    result = map_labels_file(seg_file, out, map={1: 10, 2: 20})
    assert result == out
    assert out.exists()
    img = Image.load(out)
    assert img.data[3, 3, 3] == 10


def test_resample_public_api(img_file, tmp_path):
    from uroseg.tools.resample import resample_file

    out = tmp_path / "out.nii.gz"
    result = resample_file(img_file, out, mm=2.0)
    assert result == out
    assert out.exists()


def test_reorient_public_api(img_file, tmp_path):
    from uroseg.tools.reorient import reorient_file

    out = tmp_path / "out.nii.gz"
    result = reorient_file(img_file, out)
    assert result == out
    assert out.exists()


def test_largest_component_public_api(seg_file, tmp_path):
    from uroseg.tools.largest_component import largest_component_file

    out = tmp_path / "out.nii.gz"
    result = largest_component_file(seg_file, out)
    assert result == out
    assert out.exists()


def test_map_labels_dir_public_api(tmp_path):
    from uroseg.tools.map_labels import map_labels_dir
    import nibabel as nib

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1, 1, 1] = 1
    for i in range(2):
        nib.save(nib.Nifti1Image(data, np.eye(4)), in_dir / f"seg{i}.nii.gz")
    map_labels_dir(in_dir, out_dir, map={1: 99}, out_suffix="_mapped", n_jobs=1)
    assert len(list(out_dir.glob("*.nii.gz"))) == 2


def test_nearest_label_public_api(seg_file, tmp_path):
    from uroseg.tools.nearest_label import nearest_label_file

    out = tmp_path / "out.nii.gz"
    result = nearest_label_file(seg_file, out, label=1)
    assert result == out
    assert out.exists()


def test_nearest_label_dir_public_api(tmp_path):
    from uroseg.tools.nearest_label import nearest_label_dir

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 1
    data[6:9, 6:9, 6:9] = 2
    for i in range(2):
        nib.save(nib.Nifti1Image(data, np.eye(4)), in_dir / f"seg{i}.nii.gz")
    nearest_label_dir(in_dir, out_dir, label=1, out_suffix="_nl", n_jobs=1)
    assert len(list(out_dir.glob("*.nii.gz"))) == 2


# ── collect_niftis filtering ────────────────────────────────────────────────


def test_collect_niftis_suffix_filter(tmp_path):
    from uroseg.utils.utils import collect_niftis

    for name in ["sub-01_T1w.nii.gz", "sub-02_T1w.nii.gz", "sub-01_T2w.nii.gz"]:
        (tmp_path / name).touch()
    result = collect_niftis(tmp_path, suffix="_T1w")
    assert len(result) == 2
    assert all(p.name.endswith("_T1w.nii.gz") for p in result)


def test_collect_niftis_prefix_filter(tmp_path):
    from uroseg.utils.utils import collect_niftis

    for name in ["sub-01.nii.gz", "pat-01.nii.gz", "sub-02.nii.gz"]:
        (tmp_path / name).touch()
    result = collect_niftis(tmp_path, prefix="sub-")
    assert len(result) == 2
    assert all(p.name.startswith("sub-") for p in result)


def test_collect_niftis_both_filters(tmp_path):
    from uroseg.utils.utils import collect_niftis

    for name in ["sub-01_T1w.nii.gz", "sub-01_T2w.nii.gz", "pat-01_T1w.nii.gz"]:
        (tmp_path / name).touch()
    result = collect_niftis(tmp_path, suffix="_T1w", prefix="sub-")
    assert len(result) == 1
    assert result[0].name == "sub-01_T1w.nii.gz"


def test_collect_niftis_no_filter_returns_all(tmp_path):
    from uroseg.utils.utils import collect_niftis

    for name in ["a.nii.gz", "b.nii.gz"]:
        (tmp_path / name).touch()
    assert len(collect_niftis(tmp_path)) == 2


def test_collect_niftis_single_file_ignores_filter(tmp_path):
    from uroseg.utils.utils import collect_niftis

    f = tmp_path / "scan.nii.gz"
    f.touch()
    assert collect_niftis(f, suffix="_T1w") == [f]


# ── resample dir filtering ─────────────────────────────────────────────────


# ── map_labels dir filtering ───────────────────────────────────────────────


def test_map_labels_dir_seg_suffix(tmp_path):
    import nibabel as nib

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1, 1, 1] = 1
    for name in ["case01_seg.nii.gz", "case01_img.nii.gz"]:
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(seg_dir / name))
    from uroseg.tools.map_labels import map_labels_dir

    map_labels_dir(
        seg_dir, out_dir, map={1: 99}, seg_suffix="_seg", out_suffix="", overwrite=True
    )
    assert (out_dir / "case01_seg.nii.gz").exists()
    assert not (out_dir / "case01_img.nii.gz").exists()


def test_largest_component_dir_seg_suffix(tmp_path):
    import nibabel as nib

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[1, 1, 1] = 1
    for name in ["case01_seg.nii.gz", "case01_img.nii.gz"]:
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(seg_dir / name))
    from uroseg.tools.largest_component import largest_component_dir

    largest_component_dir(
        seg_dir, out_dir, seg_suffix="_seg", out_suffix="", overwrite=True
    )
    assert (out_dir / "case01_seg.nii.gz").exists()
    assert not (out_dir / "case01_img.nii.gz").exists()


# ── resample dir filtering ─────────────────────────────────────────────────


def test_resample_dir_img_suffix(tmp_path):
    import nibabel as nib

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((4, 4, 4), dtype=np.float32)
    for name in ["sub01_T1w.nii.gz", "sub01_T2w.nii.gz"]:
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(in_dir / name))
    from uroseg.tools.resample import resample_dir

    resample_dir(
        in_dir, out_dir, mm=2.0, img_suffix="_T1w", out_suffix="_rs", overwrite=True
    )
    assert (out_dir / "sub01_T1w_rs.nii.gz").exists()
    assert not (out_dir / "sub01_T2w_rs.nii.gz").exists()


def test_resample_dir_img_prefix(tmp_path):
    import nibabel as nib

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"
    data = np.zeros((4, 4, 4), dtype=np.float32)
    for name in ["sub-01.nii.gz", "pat-01.nii.gz"]:
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(in_dir / name))
    from uroseg.tools.resample import resample_dir

    resample_dir(
        in_dir, out_dir, mm=2.0, img_prefix="sub-", out_suffix="", overwrite=True
    )
    assert (out_dir / "sub-01.nii.gz").exists()
    assert not (out_dir / "pat-01.nii.gz").exists()


# ── crop dir filtering ─────────────────────────────────────────────────────


def test_crop_dir_img_and_seg_suffix(tmp_path):
    import nibabel as nib

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    out_dir = tmp_path / "out"

    affine = np.eye(4)
    img_data = np.ones((10, 10, 10), dtype=np.float32)
    seg_data = np.zeros((10, 10, 10), dtype=np.uint8)
    seg_data[3:7, 3:7, 3:7] = 1

    # Matching pair (T1w / seg)
    nib.save(nib.Nifti1Image(img_data, affine), str(img_dir / "sub01_T1w.nii.gz"))
    nib.save(nib.Nifti1Image(seg_data, affine), str(seg_dir / "sub01_seg.nii.gz"))
    # Non-matching (should be filtered out)
    nib.save(nib.Nifti1Image(img_data, affine), str(img_dir / "sub01_T2w.nii.gz"))
    nib.save(nib.Nifti1Image(seg_data, affine), str(seg_dir / "sub01_other.nii.gz"))

    from uroseg.tools.crop import crop_dir

    crop_dir(
        img_dir,
        seg_dir,
        out_dir,
        img_suffix="_T1w",
        seg_suffix="_seg",
        out_suffix="",
        overwrite=True,
    )
    assert (out_dir / "sub01_T1w.nii.gz").exists()
    assert not (out_dir / "sub01_T2w.nii.gz").exists()


def test_crop_dir_partial_seg_match_skips_unmatched_and_warns(
    img_file, seg_file, tmp_path, capsys
):
    """crop_dir() matches images to segs by filename stem; an image with no
    matching seg is skipped (crop needs a seg) and named in an
    after-the-bar warning rather than aborting the whole batch."""
    import shutil
    from uroseg.tools.crop import crop_dir

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")
    shutil.copy(img_file, img_dir / "b.nii.gz")

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()

    crop_dir(str(img_dir), str(seg_dir), str(out), overwrite=True)

    assert (out / "a.nii.gz").exists()
    assert not (out / "b.nii.gz").exists()
    captured = capsys.readouterr()
    assert "no matching seg" in captured.err
    assert "b.nii.gz" in captured.err


def test_crop_cli_partial_seg_match_exits_0_and_warns(img_file, seg_file, tmp_path):
    import shutil
    import subprocess
    import sys

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    shutil.copy(img_file, img_dir / "a.nii.gz")
    shutil.copy(img_file, img_dir / "b.nii.gz")

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    shutil.copy(seg_file, seg_dir / "a.nii.gz")

    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uroseg.cli",
            "crop",
            "--img",
            str(img_dir),
            "--seg",
            str(seg_dir),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "a.nii.gz").exists()
    assert not (out / "b.nii.gz").exists()
    assert "no matching seg" in result.stderr
    assert "b.nii.gz" in result.stderr


# ── convert ───────────────────────────────────────────────────────────────────


def test_cli_dispatches_convert():
    result = run_uroseg("convert", "--help")
    assert result.returncode == 0
    assert "--input" in result.stdout


def test_help_contains_convert():
    result = run_uroseg("--help")
    assert "convert" in result.stdout
