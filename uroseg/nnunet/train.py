from __future__ import annotations
import argparse
import datetime
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import uroseg.utils.utils as _utils
from uroseg.utils.utils import data_dir_help
from uroseg.nnunet.helpers import setup_env, extract_dataset_id, generate_dataset_json


def _count_files(directory: Path, pattern: str) -> int:
    if not directory.exists():
        return 0
    return len(list(directory.glob(pattern)))


#: Env var SmaugLab's trainer reads its augmentation config from.
AUG_CONFIG_ENV = "SMAUGLAB_PARAMS_JSON"
#: Earlier names, honoured if a user already exported one.
_LEGACY_AUG_CONFIG_ENVS = ("SMAUGLAB_PARAMS_GPU_JSON", "AUGLAB_PARAMS_GPU_JSON")


def _resolve_aug_config(cli_path: str | None) -> str:
    """CLI flag, then an exported env var, then the bundled UroSeg config."""
    if cli_path:
        return str(Path(cli_path).resolve())
    for name in (AUG_CONFIG_ENV, *_LEGACY_AUG_CONFIG_ENVS):
        if os.environ.get(name):
            return os.environ[name]
    from importlib.resources import files as _res_files
    import uroseg.resources.smauglab as _aug_res

    return str(_res_files(_aug_res) / "transform_params_gpu.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="uroseg train nnunet",
        description="Train a UroSeg model with nnU-Net and SmaugLab augmentation.",
    )
    parser.add_argument("organ", help="Organ name matching uroseg/models/<organ>.py")
    parser.add_argument(
        "--fold",
        "-f",
        type=int,
        default=0,
        help="nnU-Net fold number (0–4, default: 0)",
    )
    parser.add_argument(
        "--aug-config",
        "--auglab-config",
        dest="aug_config",
        default=None,
        help="Path to a SmaugLab augmentation config JSON (optional; "
        "default: the bundled UroSeg config)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Training device (default: cuda)",
    )
    parser.add_argument(
        "--gpus", type=int, default=1, help="Number of GPUs (default: 1)"
    )
    parser.add_argument(
        "--training-dir",
        "-d",
        default=None,
        help="Directory containing training data (default: current dir). "
        "Raw data expected at <training-dir>/nnUNet/raw/<task>/",
    )
    parser.add_argument("--data-dir", default=None, help=data_dir_help())
    args = parser.parse_args()

    mod = _utils.load_model_module(args.organ)
    training_path = (
        Path(args.training_dir).resolve() if args.training_dir else Path.cwd()
    )
    setup_env(training_path)

    nnunet_task = mod.NNUNET_TASK
    dataset_id = extract_dataset_id(nnunet_task)

    raw_dir = training_path / "nnUNet" / "raw" / nnunet_task
    images_tr = raw_dir / "imagesTr"
    labels_tr = raw_dir / "labelsTr"

    if not images_tr.exists():
        print(
            f"Error: training images directory not found: {images_tr}\n"
            f"Place training images in {images_tr}/ (filename pattern: <case>_0000.nii.gz)",
            file=sys.stderr,
        )
        sys.exit(1)

    dataset_json = generate_dataset_json(mod.MODEL, images_tr)
    (raw_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    print(f"Generated {raw_dir / 'dataset.json'}")

    try:
        from smauglab.add_trainer import add_trainer as _add_trainer
        from smauglab.config import validate_file as _validate_aug_config
    except ImportError:
        sys.exit(
            "Training requires SmaugLab. Install it with: pip install 'uroseg[train]'"
        )

    aug_config = _resolve_aug_config(args.aug_config)
    try:
        problems = _validate_aug_config(aug_config)
    except OSError as e:
        problems = [f"cannot read file: {e}"]
    if problems:
        sys.exit(
            f"Invalid SmaugLab config {aug_config}:\n  - "
            + "\n  - ".join(problems)
            + "\nFlat AugLab configs must be converted to the sectioned SmaugLab "
            "format; see uroseg/resources/smauglab/transform_params_gpu.json."
        )
    os.environ[AUG_CONFIG_ENV] = aug_config

    # overwrite=True: an older AugLab copy of this trainer module may already sit
    # inside nnunetv2 under the same file name, and it imports the old `auglab`.
    _add_trainer("nnUNetTrainerDAExt", overwrite=True)

    preprocessed_dir = training_path / "nnUNet" / "preprocessed" / nnunet_task

    if not (preprocessed_dir / "dataset_fingerprint.json").exists():
        print("Extracting dataset fingerprint...")
        subprocess.run(
            ["nnUNetv2_extract_fingerprint", "-d", str(dataset_id)], check=True
        )

    if not (preprocessed_dir / "nnUNetPlans.json").exists():
        print("Planning experiment...")
        subprocess.run(["nnUNetv2_plan_experiment", "-d", str(dataset_id)], check=True)

    plans_file = preprocessed_dir / "nnUNetPlans.json"
    data_identifier = "nnUNetPlans_3d_fullres"
    if plans_file.exists():
        plans = json.loads(plans_file.read_text())
        identifier = (
            plans.get("configurations", {}).get("3d_fullres", {}).get("data_identifier")
        )
        if identifier:
            data_identifier = identifier
    preprocessed_data_dir = preprocessed_dir / data_identifier

    n_labels = _count_files(labels_tr, "*.nii.gz")
    n_pkl = _count_files(preprocessed_data_dir, "*.pkl")
    if not preprocessed_data_dir.exists() or n_pkl != n_labels:
        reason = (
            f"{preprocessed_data_dir.name} not found"
            if not preprocessed_data_dir.exists()
            else f"{n_pkl} .pkl vs {n_labels} labels in labelsTr"
        )
        print(f"Preprocessing dataset (3d_fullres) [{reason}]...")
        subprocess.run(
            ["nnUNetv2_preprocess", "-d", str(dataset_id), "-c", "3d_fullres"],
            check=True,
        )
    else:
        print(f"Preprocessing already done ({n_pkl} samples), skipping.")

    results_dir = training_path / "nnUNet" / "results"
    exports_dir = training_path / "nnUNet" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    trainer_tag = "nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres"

    n_npy = _count_files(preprocessed_data_dir, "*.npy")
    n_npz = _count_files(preprocessed_data_dir, "*.npz")
    train_cmd = [
        "nnUNetv2_train",
        str(dataset_id),
        "3d_fullres",
        str(args.fold),
        "-tr",
        "nnUNetTrainerDAExtGPU",
        "--c",
        "-device",
        args.device,
    ]
    if n_npy == 2 * n_npz and n_npz > 0:
        train_cmd.append("--use_compressed")
    fold_dir = results_dir / nnunet_task / trainer_tag / f"fold_{args.fold}"
    validation = fold_dir / "validation" / "summary.json"
    if not validation.is_file() or not (fold_dir / "checkpoint_final.pth").is_file():
        print(f"Starting training (dataset {dataset_id}, fold {args.fold})...")
        subprocess.run(train_cmd, check=True)

    prefix = f"{nnunet_task}__{trainer_tag}__fold_{args.fold}_"
    timestamps = []
    for log in fold_dir.glob("training_log_*.txt"):
        try:
            timestamps.append(datetime.datetime.strptime(log.stem, "training_log_%Y_%m_%d_%H_%M_%S"))
        except ValueError:
            continue
    date_tag = (max(timestamps).strftime("%Y%m%d_%H%M%S") if timestamps
                else datetime.date.today().strftime("%Y%m%d"))
    zip_path = exports_dir / f"{prefix}{date_tag}.zip"
    if not zip_path.is_file():
        (results_dir / nnunet_task / "ensembles").mkdir(parents=True, exist_ok=True)
        print(f"Exporting model to {zip_path}...")
        subprocess.run(
            [
                "nnUNetv2_export_model_to_zip",
                "-d",
                str(dataset_id),
                "-o",
                str(zip_path),
                "-c",
                "3d_fullres",
                "-f",
                str(args.fold),
                "-tr",
                "nnUNetTrainerDAExtGPU",
            ],
            check=True,
        )

    images_ts = raw_dir / "imagesTs"
    labels_ts = raw_dir / "labelsTs"
    test_pred_dir = fold_dir / "test"
    cases = {img.name.rsplit("_", 1)[0] for img in images_ts.glob("*.nii.gz")}
    if any(not (test_pred_dir / f"{case}.nii.gz").is_file() for case in cases):
        test_pred_dir.mkdir(parents=True, exist_ok=True)
        print("Predicting on test set...")
        subprocess.run(
            [
                "nnUNetv2_predict",
                "--continue_prediction",
                "-d",
                str(dataset_id),
                "-i",
                str(images_ts),
                "-o",
                str(test_pred_dir),
                "-f",
                str(args.fold),
                "-c",
                "3d_fullres",
                "-tr",
                "nnUNetTrainerDAExtGPU",
            ],
            check=True,
        )

    summary_json = test_pred_dir / "summary.json"
    if cases and not summary_json.is_file():
        if labels_ts.exists() and _count_files(labels_ts, "*.nii.gz") > 0:
            trainer_results_dir = results_dir / nnunet_task / trainer_tag
            print("Evaluating test predictions...")
            subprocess.run(
                [
                    "nnUNetv2_evaluate_folder",
                    str(labels_ts),
                    str(test_pred_dir),
                    "-djfile",
                    str(trainer_results_dir / "dataset.json"),
                    "-pfile",
                    str(trainer_results_dir / "plans.json"),
                ],
                check=True,
            )

    dataset_listing = results_dir / nnunet_task / "dataset_files.json"
    (results_dir / nnunet_task).mkdir(parents=True, exist_ok=True)
    listing: dict[str, list[str]] = {}
    for item in sorted(raw_dir.iterdir()):
        if item.is_dir():
            listing[item.name] = sorted(f.name for f in item.iterdir())
    dataset_listing.write_text(json.dumps(listing, indent=2))

    splits_json = preprocessed_dir / "splits_final.json"
    with zipfile.ZipFile(zip_path, "a") as zf:
        for path in (summary_json, dataset_listing, splits_json):
            root = preprocessed_dir.parent if path == splits_json else results_dir
            name = path.relative_to(root).as_posix()
            if path.is_file() and name not in zf.namelist():
                zf.write(path, arcname=name)

    print("\nTraining complete.")
    print(f"  Model: {results_dir / nnunet_task / trainer_tag / f'fold_{args.fold}'}")
    print(f"  Export: {zip_path}")
