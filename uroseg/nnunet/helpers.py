from __future__ import annotations
import contextlib
import io
import os
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from uroseg.utils.image import Image

if TYPE_CHECKING:
    import numpy as np

    from uroseg.models.base import SegModel


def setup_env(data_dir: Path) -> None:
    nnunet_dir = data_dir / "nnUNet"
    os.environ["nnUNet_raw"] = str(nnunet_dir / "raw")
    os.environ["nnUNet_preprocessed"] = str(nnunet_dir / "preprocessed")
    os.environ["nnUNet_results"] = str(nnunet_dir / "results")
    os.environ["nnUNet_exports"] = str(nnunet_dir / "exports")


@contextlib.contextmanager
def _suppress_nnunet():
    """Silence nnunet env-var warnings, per-case prints, and Python warnings."""
    env_keys = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    saved = {}
    for k in env_keys:
        saved[k] = os.environ.get(k)
        if k not in os.environ:
            os.environ[k] = ""
    buf = io.StringIO()
    try:
        with (
            warnings.catch_warnings(),
            contextlib.redirect_stdout(buf),
            contextlib.redirect_stderr(buf),
        ):
            warnings.simplefilter("ignore")
            yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _default_trainer_class(*args, **kwargs):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    return nnUNetTrainer


# nnunetv2 <=2.6 looks the trainer up via recursive_find_python_class(folder, name, module);
# >=2.7 uses recursive_find_trainer_class_by_name(name).
_TRAINER_LOOKUP_NAMES = (
    "recursive_find_python_class",
    "recursive_find_trainer_class_by_name",
)


def _init_predictor(model_dir: Path, fold: int = 0, device: str = "cuda"):
    """Create and initialize an nnUNetPredictor (suppresses nnunet output)."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    elif device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    fold_dir, checkpoint_name = _resolve_fold_dir(model_dir, fold)
    with _suppress_nnunet():
        from nnunetv2.inference import predict_from_raw_data as _pfrd
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        # Checkpoints record the training trainer (e.g. nnUNetTrainerDAExtGPU from
        # SmaugLab, formerly AugLab). Only the network architecture is needed at
        # inference and it is identical in the default nnUNetTrainer, so SmaugLab
        # is not required.
        for name in _TRAINER_LOOKUP_NAMES:
            if hasattr(_pfrd, name):
                setattr(_pfrd, name, _default_trainer_class)

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device(device),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        predictor.initialize_from_trained_model_folder(
            str(fold_dir),
            use_folds=(fold,),
            checkpoint_name=checkpoint_name,
        )
    return predictor


def _run_inference(predictor, img: Image) -> np.ndarray:
    """Run predict_single_npy_array on img (already 1mm canonical). Suppresses output."""
    import numpy as np

    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    # nnunet (SimpleITK) expects [C, z, y, x]; nibabel canonical is [x, y, z] — transpose
    data = np.ascontiguousarray(np.transpose(img.data, (2, 1, 0)))
    input_array = data[np.newaxis].astype(np.float32)
    with _suppress_nnunet():
        seg_array = predictor.predict_single_npy_array(
            input_array, {"spacing": spacing}
        )
    # transpose result back from [z, y, x] to nibabel [x, y, z]
    return np.ascontiguousarray(np.transpose(seg_array, (2, 1, 0)))


def extract_dataset_id(nnunet_task: str) -> int:
    match = re.match(r"Dataset(\d+)_", nnunet_task)
    if not match:
        raise ValueError(
            f"Invalid nnunet_task format: {nnunet_task!r} — expected 'DatasetNNN_Name'"
        )
    return int(match.group(1))


def generate_dataset_json(model: SegModel, images_tr: Path) -> dict:
    from uroseg.utils.utils import normalize_labels

    labels = normalize_labels(model.labels)

    all_values: set[int] = set()
    has_regions = False
    for v in labels.values():
        if isinstance(v, list):
            all_values.update(int(x) for x in v)
            has_regions = True
        elif int(v) != 0:
            all_values.add(int(v))

    dataset: dict = {
        "channel_names": {"0": "MRI"},
        "labels": labels,
        "numTraining": len(list(images_tr.glob("*.nii.gz"))),
        "file_ending": ".nii.gz",
    }
    if has_regions:
        dataset["regions_class_order"] = sorted(all_values)
    return dataset


def _resolve_fold_dir(model_dir: Path, fold: int) -> tuple[Path, str]:
    """Return (trainer_dir, checkpoint_name) for the given fold."""
    fold_matches = sorted(model_dir.glob(f"**/fold_{fold}"))
    trainer_dir = fold_matches[0].parent if fold_matches else model_dir
    for name in ("checkpoint_best.pth", "checkpoint_final.pth"):
        if (trainer_dir / f"fold_{fold}" / name).exists():
            return trainer_dir, name
    return trainer_dir, "checkpoint_best.pth"


def run_predict_array(
    model_dir: Path,
    img: Image,
    fold: int = 0,
    device: str = "cuda",
) -> Image:
    """Run nnunet inference on an in-memory Image. Returns seg Image in same space as input."""
    predictor = _init_predictor(model_dir, fold=fold, device=device)
    seg_array = _run_inference(predictor, img)
    return Image(data=seg_array, affine=img.affine, header=img.header)
