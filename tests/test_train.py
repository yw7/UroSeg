from __future__ import annotations
import json
import os
from unittest.mock import patch, MagicMock
import numpy as np
import nibabel as nib
import pytest


@pytest.fixture(autouse=True)
def _stub_nnunetv2(monkeypatch):
    """nnunetv2 is not installed in the dev environment; stub it so
    smauglab.add_trainer can be imported without ModuleNotFoundError."""
    import sys

    monkeypatch.setitem(sys.modules, "nnunetv2", MagicMock())


@pytest.fixture(autouse=True)
def _stub_aug_config_validation():
    """Real SmaugLab validation runs in a clean interpreter in
    test_bundled_aug_config_is_valid_smauglab: other test modules swap
    sys.modules entries, which can leave SmaugLab's registry empty here."""
    with patch("smauglab.config.validate_file", return_value=[]):
        yield


@pytest.fixture
def prostate_model():
    from uroseg.models.prostate import Prostate

    return Prostate()


@pytest.fixture
def bladder_model():
    from uroseg.models.bladder import Bladder

    return Bladder()


@pytest.fixture
def images_tr_dir(tmp_path):
    d = tmp_path / "imagesTr"
    d.mkdir()
    for i in range(3):
        data = np.zeros((10, 10, 10), dtype=np.int16)
        nib.save(nib.Nifti1Image(data, np.eye(4)), d / f"case_{i:03d}_0000.nii.gz")
    return d


# ── normalize_labels ─────────────────────────────────────────────────────────


def test_normalize_labels_canonical_passthrough():
    from uroseg.utils.utils import normalize_labels

    inp = {"background": 0, "disc": [1, 2, 3], "disc_C2_C3": 2}
    assert normalize_labels(inp) == inp


def test_normalize_labels_old_int_key_format():
    from uroseg.utils.utils import normalize_labels

    result = normalize_labels({"0": "background", "1": "prostate", "2": "pz"})
    assert result == {"background": 0, "prostate": 1, "pz": 2}


def test_normalize_labels_comma_key():
    from uroseg.utils.utils import normalize_labels

    result = normalize_labels({"1,2,3": "prostate", "2": "pz"})
    assert result["prostate"] == [1, 2, 3]
    assert result["pz"] == 2


def test_normalize_labels_range_key():
    from uroseg.utils.utils import normalize_labels

    result = normalize_labels({"1-4": "disc", "2": "C2_C3"})
    assert result["disc"] == [1, 2, 3, 4]
    assert result["C2_C3"] == 2


def test_normalize_labels_mixed_formats():
    from uroseg.utils.utils import normalize_labels

    result = normalize_labels(
        {
            "background": 0,
            "prostate": [1, 2, 3, 4],
            "prostate_pz": 2,
        }
    )
    assert result["background"] == 0
    assert result["prostate"] == [1, 2, 3, 4]
    assert result["prostate_pz"] == 2


# ── extract_dataset_id ────────────────────────────────────────────────────────


def test_extract_dataset_id_parses_correctly():
    from uroseg.nnunet.helpers import extract_dataset_id

    assert extract_dataset_id("Dataset001_Prostate") == 1
    assert extract_dataset_id("Dataset010_Bladder") == 10
    assert extract_dataset_id("Dataset123_Kidney") == 123


def test_extract_dataset_id_raises_on_bad_format():
    from uroseg.nnunet.helpers import extract_dataset_id

    with pytest.raises(ValueError, match="Invalid nnunet_task"):
        extract_dataset_id("ProstateBadName")


# ── generate_dataset_json ─────────────────────────────────────────────────────


def test_generate_dataset_json_simple(bladder_model, images_tr_dir):
    from uroseg.nnunet.helpers import generate_dataset_json

    result = generate_dataset_json(bladder_model, images_tr_dir)
    assert result["channel_names"] == {"0": "MRI"}
    assert result["labels"] == {"background": 0, "bladder": 1}
    assert result["numTraining"] == 3
    assert result["file_ending"] == ".nii.gz"
    assert "regions_class_order" not in result


def test_generate_dataset_json_with_regions(prostate_model, images_tr_dir):
    from uroseg.nnunet.helpers import generate_dataset_json

    result = generate_dataset_json(prostate_model, images_tr_dir)
    assert result["regions_class_order"] == [1, 2, 3]
    assert result["channel_names"] == {"0": "MRI"}


# ── setup_nnunet_env ──────────────────────────────────────────────────────────


def test_setup_nnunet_env_sets_vars(tmp_path):
    from uroseg.nnunet.helpers import setup_env

    setup_env(tmp_path)
    assert os.environ["nnUNet_raw"] == str(tmp_path / "nnUNet" / "raw")
    assert os.environ["nnUNet_preprocessed"] == str(
        tmp_path / "nnUNet" / "preprocessed"
    )
    assert os.environ["nnUNet_results"] == str(tmp_path / "nnUNet" / "results")
    assert os.environ["nnUNet_exports"] == str(tmp_path / "nnUNet" / "exports")


# ── main() integration — subprocess mocked ───────────────────────────────────


def test_train_generates_dataset_json(tmp_path):
    from uroseg.nnunet.train import main
    from uroseg.models.base import SegModel

    # Scaffold the raw data directory
    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset001_Prostate"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    for i in range(2):
        data = np.zeros((10, 10, 10), dtype=np.int16)
        nib.save(
            nib.Nifti1Image(data, np.eye(4)), images_tr / f"case_{i:03d}_0000.nii.gz"
        )

    # Also create preprocessed dir so plan_and_preprocess is skipped
    preprocessed_dir = tmp_path / "nnUNet" / "preprocessed" / "Dataset001_Prostate"
    preprocessed_dir.mkdir(parents=True)

    # Create a model object with specific labels for this test
    class ProstateSubModel(SegModel):
        name = "prostate"
        description = "Prostate MRI-T2"
        weights_url = "https://example.com/prostate.zip"
        labels = {"background": 0, "prostate": [1], "prostate_sub": 1}

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset001_Prostate"
    mock_module.MODEL = ProstateSubModel()

    with (
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.nnunet.train.subprocess.run") as mock_run,
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module
        mock_run.return_value = None

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "prostate",
                "--fold",
                "0",
                "--training-dir",
                str(tmp_path),
            ],
        ):
            main()

    dataset_json_path = raw_dir / "dataset.json"
    assert dataset_json_path.exists()
    with open(dataset_json_path) as f:
        data = json.load(f)
    assert data["numTraining"] == 2
    assert data["regions_class_order"] == [1]  # prostate: [1] triggers regions
    assert data["file_ending"] == ".nii.gz"


_TRAINER = "nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres"


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("validation", [False, True])
def test_train_calls_nnunet_train(tmp_path, checkpoint, validation):
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        images_tr / "case_000_0000.nii.gz",
    )
    preprocessed_dir = tmp_path / "nnUNet" / "preprocessed" / "Dataset010_Bladder"
    preprocessed_dir.mkdir(parents=True)

    fold = tmp_path / "nnUNet" / "results" / raw_dir.name / _TRAINER / "fold_0"
    (fold / "validation").mkdir(parents=True)
    if checkpoint:
        (fold / "checkpoint_final.pth").touch()
    if validation:
        (fold / "validation" / "summary.json").write_text("{}")

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with (
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.nnunet.train.subprocess.run") as mock_run,
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module
        mock_run.return_value = None

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--fold",
                "0",
                "--training-dir",
                str(tmp_path),
            ],
        ):
            main()

    called_cmds = [call_args[0][0] for call_args in mock_run.call_args_list]
    train_calls = [cmd for cmd in called_cmds if cmd[0] == "nnUNetv2_train"]
    if checkpoint and validation:
        assert not train_calls
        return
    assert len(train_calls) == 1
    train_cmd = train_calls[0]
    assert "10" in train_cmd  # dataset_id
    assert "3d_fullres" in train_cmd
    assert "0" in train_cmd  # fold
    assert "nnUNetTrainerDAExtGPU" in train_cmd


def test_resume_predictions_and_export(tmp_path):
    import zipfile
    from uroseg.nnunet.train import main

    root = tmp_path / "nnUNet"
    task = "Dataset010_Bladder"
    raw = root / "raw" / task
    fold = root / "results" / task / _TRAINER / "fold_0"
    test = fold / "test"
    pre = root / "preprocessed" / task
    exports = root / "exports"
    for folder in (raw / "imagesTr", raw / "imagesTs", raw / "labelsTs",
                   fold / "validation", test, pre / "nnUNetPlans_3d_fullres", exports):
        folder.mkdir(parents=True)
    (fold / "validation" / "summary.json").write_text("{}")
    (fold / "checkpoint_final.pth").touch()
    (pre / "splits_final.json").write_text("[]")
    (pre / "dataset_fingerprint.json").write_text("{}")
    (pre / "nnUNetPlans.json").write_text("{}")
    for case in ("case_a", "case_b"):
        (raw / "imagesTs" / f"{case}_0000.nii.gz").touch()
        (raw / "labelsTs" / f"{case}.nii.gz").touch()
    (test / "case_a.nii.gz").touch()
    prefix = f"{task}__{_TRAINER}__fold_0_"
    for stamp in ("2026_10_2_09_15_31", "2026_10_2_09_15_30", "2026_9_30_18_00_00"):
        (fold / f"training_log_{stamp}.txt").touch()
    latest = exports / f"{prefix}20261002.zip"
    older = exports / f"{prefix}20260930.zip"
    for path in (latest, older):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("model", b"weights")

    with (
        patch("sys.argv", ["uroseg", "bladder", "-d", str(tmp_path)]),
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.nnunet.train.generate_dataset_json", return_value={}),
        patch("uroseg.utils.utils.load_model_module", return_value=MagicMock(NNUNET_TASK=task)),
        patch("uroseg.nnunet.train.subprocess.run") as run,
    ):
        main()
        commands = [call.args[0] for call in run.call_args_list]
        assert [c[0] for c in commands] == ["nnUNetv2_predict", "nnUNetv2_evaluate_folder"]
        assert "--continue_prediction" in commands[0]

        (test / "case_b.nii.gz").touch()
        (test / "summary.json").write_text("{}")
        run.reset_mock()
        main()
        main()
        run.assert_not_called()

        (fold / "training_log_2026_10_2_09_15_32.txt").touch()
        main()
        run.assert_not_called()

        (fold / "training_log_2026_10_3_08_00_00.txt").touch()
        main()
        run.assert_called_once()
        cmd = run.call_args.args[0]
        assert cmd[0] == "nnUNetv2_export_model_to_zip"
        assert cmd[cmd.index("-o") + 1] == str(exports / f"{prefix}20261003.zip")

    with zipfile.ZipFile(older) as archive:
        assert archive.namelist() == ["model"]
    with zipfile.ZipFile(latest) as archive:
        assert sorted(archive.namelist()) == sorted([
            "model", f"{task}/dataset_files.json", f"{task}/splits_final.json",
            f"{task}/{_TRAINER}/fold_0/test/summary.json",
        ])


def test_train_skips_preprocess_if_done(tmp_path):
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        images_tr / "case_000_0000.nii.gz",
    )
    # Scaffold fully-preprocessed state so all three prep steps are skipped
    preprocessed_dir = tmp_path / "nnUNet" / "preprocessed" / "Dataset010_Bladder"
    preprocessed_dir.mkdir(parents=True)
    (preprocessed_dir / "dataset_fingerprint.json").write_text("{}")
    (preprocessed_dir / "nnUNetPlans.json").write_text("{}")
    # No labelsTr → n_labels=0; empty data dir → n_npz=0=n_pkl → counts match → skip
    (preprocessed_dir / "nnUNetPlans_3d_fullres").mkdir()

    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with (
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.nnunet.train.subprocess.run") as mock_run,
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module
        mock_run.return_value = None

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--fold",
                "0",
                "--training-dir",
                str(tmp_path),
            ],
        ):
            main()

    called_cmds = [c[0][0] for c in mock_run.call_args_list]
    assert "nnUNetv2_extract_fingerprint" not in called_cmds
    assert "nnUNetv2_plan_experiment" not in called_cmds
    assert "nnUNetv2_preprocess" not in called_cmds


def test_train_sets_aug_config_env(tmp_path):
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        images_tr / "case_000_0000.nii.gz",
    )
    (tmp_path / "nnUNet" / "preprocessed" / "Dataset010_Bladder").mkdir(parents=True)

    import shutil
    from importlib.resources import files
    import uroseg.resources.smauglab as aug_res

    aug_cfg = tmp_path / "aug.json"
    shutil.copy(str(files(aug_res) / "transform_params_gpu.json"), aug_cfg)

    captured_env = {}

    def capture_run(cmd, **kwargs):
        if cmd[0] == "nnUNetv2_train":
            captured_env["SMAUGLAB_PARAMS_JSON"] = os.environ.get(
                "SMAUGLAB_PARAMS_JSON"
            )

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with (
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.nnunet.train.subprocess.run", side_effect=capture_run),
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--fold",
                "0",
                "--training-dir",
                str(tmp_path),
                "--aug-config",
                str(aug_cfg),
            ],
        ):
            main()

    assert captured_env.get("SMAUGLAB_PARAMS_JSON") == str(aug_cfg.resolve())


def test_train_rejects_flat_auglab_config(tmp_path):
    """A pre-SmaugLab flat config fails fast, before any nnU-Net job or trainer copy."""
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        images_tr / "case_000_0000.nii.gz",
    )
    auglab_cfg = tmp_path / "auglab.json"
    auglab_cfg.write_text('{"FlipTransform": {"probability": 0.5}}')
    problems = ["unknown top-level key 'FlipTransform'"]

    called = []

    def capture_run(cmd, **kwargs):
        called.append(cmd[0])

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with (
        patch("smauglab.add_trainer.add_trainer") as mock_add_trainer,
        patch("smauglab.config.validate_file", return_value=problems),
        patch("uroseg.nnunet.train.subprocess.run", side_effect=capture_run),
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--training-dir",
                str(tmp_path),
                "--auglab-config",
                str(auglab_cfg),
            ],
        ):
            with pytest.raises(SystemExit, match="Invalid SmaugLab config"):
                main()

    # Unprocessed dataset: fingerprint/plan/preprocess would all run otherwise.
    assert called == []
    mock_add_trainer.assert_not_called()


def test_train_rejects_missing_aug_config(tmp_path):
    """A missing config path gives the config diagnostic, not a traceback."""
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    images_tr = raw_dir / "imagesTr"
    images_tr.mkdir(parents=True)
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        images_tr / "case_000_0000.nii.gz",
    )
    auglab_cfg = tmp_path / "missing.json"

    called = []

    def capture_run(cmd, **kwargs):
        called.append(cmd[0])

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with (
        patch("smauglab.add_trainer.add_trainer") as mock_add_trainer,
        patch(
            "smauglab.config.validate_file",
            side_effect=FileNotFoundError(2, "No such file or directory"),
        ),
        patch("uroseg.nnunet.train.subprocess.run", side_effect=capture_run),
        patch("uroseg.utils.utils.load_model_module") as mock_load_module,
    ):
        mock_load_module.return_value = mock_module

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--training-dir",
                str(tmp_path),
                "--auglab-config",
                str(auglab_cfg),
            ],
        ):
            with pytest.raises(SystemExit, match="cannot read file"):
                main()

    # Unprocessed dataset: fingerprint/plan/preprocess would all run otherwise.
    assert called == []
    mock_add_trainer.assert_not_called()


def test_bundled_aug_config_is_valid_smauglab(tmp_path):
    """The bundled config passes SmaugLab's strict validator, and a flat
    AugLab-era config does not. Run in a fresh interpreter (see the stub
    fixture above)."""
    import subprocess
    import sys
    from importlib.resources import files
    import uroseg.resources.smauglab as aug_res

    bundled = str(files(aug_res) / "transform_params_gpu.json")
    flat = tmp_path / "flat.json"
    flat.write_text('{"FlipTransform": {"probability": 0.5}}')
    code = (
        "import sys, json\n"
        "from smauglab.config import validate_file\n"
        "print(json.dumps([validate_file(p) for p in sys.argv[1:]]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, bundled, str(flat)],
        capture_output=True,
        text=True,
        check=True,
    )
    bundled_problems, flat_problems = json.loads(out.stdout.strip().splitlines()[-1])
    assert bundled_problems == []
    assert flat_problems


def test_train_fails_when_no_images_tr(tmp_path):
    from uroseg.nnunet.train import main
    from uroseg.models.bladder import Bladder

    # Create a mock module
    mock_module = MagicMock()
    mock_module.NNUNET_TASK = "Dataset010_Bladder"
    mock_module.MODEL = Bladder()

    with patch("uroseg.utils.utils.load_model_module") as mock_load_module:
        mock_load_module.return_value = mock_module

        import sys

        with patch.object(
            sys,
            "argv",
            [
                "uroseg",
                "bladder",
                "--fold",
                "0",
                "--training-dir",
                str(tmp_path),
            ],
        ):
            with pytest.raises((FileNotFoundError, SystemExit)):
                main()


def test_train_cli_help():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "uroseg.cli", "train", "nnunet", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "organ" in result.stdout
    assert "--fold" in result.stdout
    assert "--aug-config" in result.stdout


# ── nnunet.helpers tests ────────────────────────────────────────────────────


def test_helpers_setup_env_sets_vars(tmp_path):
    from uroseg.nnunet.helpers import setup_env

    setup_env(tmp_path)
    assert os.environ["nnUNet_raw"] == str(tmp_path / "nnUNet" / "raw")
    assert os.environ["nnUNet_preprocessed"] == str(
        tmp_path / "nnUNet" / "preprocessed"
    )
    assert os.environ["nnUNet_results"] == str(tmp_path / "nnUNet" / "results")
    assert os.environ["nnUNet_exports"] == str(tmp_path / "nnUNet" / "exports")


def test_helpers_extract_dataset_id():
    from uroseg.nnunet.helpers import extract_dataset_id

    assert extract_dataset_id("Dataset101_prostate") == 101
    assert extract_dataset_id("Dataset010_Bladder") == 10


def test_helpers_extract_dataset_id_bad_format():
    from uroseg.nnunet.helpers import extract_dataset_id

    with pytest.raises(ValueError):
        extract_dataset_id("BadName")


# ── new --training-dir/-d tests ───────────────────────────────────────────────


def test_train_nnunet_main_accepts_training_dir(tmp_path):
    """--training-dir/-d sets the raw data location; separate from --data-dir."""
    from uroseg.nnunet.train import main
    from uroseg.models.base import NNUNetSegModel
    from unittest.mock import patch, MagicMock
    import sys

    class FakeModel(NNUNetSegModel):
        name = "bladder"
        description = ""
        weights_url = ""
        labels = {"background": 0, "bladder": 1}
        nnunet_task = "Dataset010_Bladder"

    training_dir = tmp_path / "train"
    raw_dir = training_dir / "nnUNet" / "raw" / "Dataset010_Bladder"
    (raw_dir / "imagesTr").mkdir(parents=True)
    import nibabel as nib
    import numpy as np

    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        raw_dir / "imagesTr" / "case_000_0000.nii.gz",
    )

    with (
        patch("uroseg.nnunet.train.subprocess.run"),
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.utils.utils.load_model_module") as mock_load,
    ):
        mock_load.return_value = MagicMock(
            MODEL=FakeModel(), NNUNET_TASK="Dataset010_Bladder"
        )
        with patch.object(sys, "argv", ["uroseg", "bladder", "-d", str(training_dir)]):
            main()


def test_train_nnunet_default_training_dir_is_cwd(tmp_path, monkeypatch):
    """Default --training-dir is current working directory."""
    from uroseg.nnunet.train import main
    from uroseg.models.base import NNUNetSegModel
    from unittest.mock import patch, MagicMock
    import sys

    class FakeModel(NNUNetSegModel):
        name = "bladder"
        description = ""
        weights_url = ""
        labels = {"background": 0, "bladder": 1}
        nnunet_task = "Dataset010_Bladder"

    monkeypatch.chdir(tmp_path)
    raw_dir = tmp_path / "nnUNet" / "raw" / "Dataset010_Bladder"
    (raw_dir / "imagesTr").mkdir(parents=True)
    import nibabel as nib
    import numpy as np

    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.int16), np.eye(4)),
        raw_dir / "imagesTr" / "case_000_0000.nii.gz",
    )

    with (
        patch("uroseg.nnunet.train.subprocess.run"),
        patch("smauglab.add_trainer.add_trainer"),
        patch("uroseg.utils.utils.load_model_module") as mock_load,
    ):
        mock_load.return_value = MagicMock(
            MODEL=FakeModel(), NNUNET_TASK="Dataset010_Bladder"
        )
        with patch.object(sys, "argv", ["uroseg", "bladder"]):
            main()
