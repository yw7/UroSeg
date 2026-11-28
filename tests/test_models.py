from __future__ import annotations
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


def test_extract_release_id():
    from uroseg.models.base import _extract_release_id

    url = "https://github.com/x/releases/download/r20260101/X.zip"
    assert _extract_release_id(url) == "r20260101"


def test_find_model_dir_newest_first(tmp_path):
    from uroseg.models.base import _find_model_dir

    (tmp_path / "prostate" / "r20260101").mkdir(parents=True)
    (tmp_path / "prostate" / "r20260201").mkdir(parents=True)
    result = _find_model_dir("prostate", tmp_path)
    assert result.name == "r20260201"


def test_find_model_dir_not_found(tmp_path):
    from uroseg.models.base import _find_model_dir

    with pytest.raises(FileNotFoundError):
        _find_model_dir("nonexistent", tmp_path)


def test_resolve_model_dir_uses_exact_release_from_weights_url(tmp_path):
    """_resolve_model_dir must pick the release pinned by weights_url, not just the newest on disk."""
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = "https://h/releases/download/r2/x.zip"
        labels = {}

    (tmp_path / "x" / "r1").mkdir(parents=True)  # older release, already installed
    (tmp_path / "x" / "r2").mkdir(parents=True)  # matches weights_url

    result = M()._resolve_model_dir(tmp_path)
    assert result.name == "r2"


def test_resolve_model_dir_raises_when_pinned_release_missing(tmp_path):
    """Without auto_install, a stale/missing pinned release raises instead of using an old one."""
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = "https://h/releases/download/r2/x.zip"
        labels = {}

    (tmp_path / "x" / "r1").mkdir(parents=True)  # only the old release is present

    with pytest.raises(FileNotFoundError):
        M()._resolve_model_dir(tmp_path)


def test_resolve_model_dir_auto_installs_pinned_release(tmp_path):
    """With auto_install=True, a missing pinned release is downloaded via install()."""
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = "https://h/releases/download/r2/x.zip"
        labels = {}

    (tmp_path / "x" / "r1").mkdir(parents=True)  # stale release already present

    def fake_install(self, data_dir):
        (data_dir / "x" / "r2").mkdir(parents=True)

    with patch.object(SegModel, "install", fake_install):
        result = M()._resolve_model_dir(tmp_path, auto_install=True)
    assert result.name == "r2"


def test_resolve_model_dir_falls_back_to_find_model_dir_when_no_url(tmp_path):
    """Models without a weights_url keep using _find_model_dir's newest-on-disk logic."""
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

    (tmp_path / "x" / "r1").mkdir(parents=True)

    result = M()._resolve_model_dir(tmp_path)
    assert result.name == "r1"


def test_segmodel_install_skips_when_no_url(tmp_path, capsys):
    from uroseg.models.base import SegModel

    class EmptyModel(SegModel):
        name = "test"
        description = "d"
        weights_url = ""
        labels = {}

    EmptyModel().install(tmp_path)
    assert "skip" in capsys.readouterr().out.lower()


def test_segmodel_install_skips_when_already_installed(tmp_path, capsys):
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = "https://h/releases/download/r1/x.zip"
        labels = {}

    (tmp_path / "x" / "r1").mkdir(parents=True)
    M().install(tmp_path)
    assert "already installed" in capsys.readouterr().out.lower()


def test_nnunet_segmodel_is_segmodel():
    from uroseg.models.base import SegModel, NNUNetSegModel

    assert issubclass(NNUNetSegModel, SegModel)


def test_segmodel_init_predictor_raises_not_implemented():
    """init_predictor() raises NotImplementedError on the base class."""
    from uroseg.models.base import SegModel

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

    with pytest.raises(NotImplementedError):
        M().init_predictor(Path("/tmp"), fold=0, device="cpu")


def test_segmodel_predict_image_raises_not_implemented():
    """predict_image() raises NotImplementedError on the base class."""
    import numpy as np
    import nibabel as nib
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

    data = np.zeros((5, 5, 5), dtype=np.float32)
    img = Image(
        data=data, affine=np.eye(4), header=nib.Nifti1Image(data, np.eye(4)).header
    )
    with pytest.raises(NotImplementedError):
        M().predict_image(None, img)


def test_segmodel_predict_raises_via_init_predictor(tmp_path):
    """predict() propagates NotImplementedError from init_predictor()."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import patch
    from uroseg.models.base import SegModel

    inp = tmp_path / "a.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.float32), np.eye(4)), str(inp)
    )

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        with pytest.raises(NotImplementedError):
            M().predict(inp, tmp_path / "out")


def test_label_groups_derives_general_and_specific():
    from uroseg.models.base import _label_groups
    from uroseg.models.prostate import Prostate

    assert _label_groups(Prostate.labels) == {1: [2, 3]}


def test_label_groups_empty_without_list_entries():
    from uroseg.models.base import _label_groups
    from uroseg.models.bladder import Bladder

    assert _label_groups(Bladder.labels) == {}


def test_segmodel_predict_applies_largest_component(tmp_path):
    """predict() calls keep_largest_component when post_largest_component=True."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(inp))

    seg_data = np.zeros((8, 8, 8), dtype=np.uint8)
    seg_data[3:5, 3:5, 3:5] = 1

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}
        post_largest_component = True

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            return Image(
                data=seg_data.copy(),
                affine=np.eye(4),
                header=nib.Nifti1Image(seg_data, np.eye(4)).header,
            )

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out")
    assert out.exists()


def test_segmodel_predict_applies_nearest_label(tmp_path):
    """predict() remaps general labels to the nearest specific label when post_nearest_label=True."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(inp))

    seg_data = np.zeros((8, 8, 8), dtype=np.uint8)
    seg_data[0, 0, 0] = 2  # specific label, near
    seg_data[0, 0, 7] = 3  # specific label, far
    seg_data[0, 0, 1] = 1  # general label, closer to 2

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {"background": 0, "whole": [1, 2, 3], "a": 2, "b": 3}
        post_nearest_label = True

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            return Image(
                data=seg_data.copy(),
                affine=np.eye(4),
                header=nib.Nifti1Image(seg_data, np.eye(4)).header,
            )

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out", iso=True)
    result = Image.load(out)
    assert result.data[0, 0, 1] == 2
    assert 1 not in np.unique(result.data)


def test_segmodel_predict_nearest_label_warns_instead_of_crashing_when_no_candidates_survive(
    tmp_path, capsys
):
    """When post_largest_component drops every specific-label voxel (leaving only the
    general label in the surviving component), nearest_label() would raise ValueError
    (no candidates to map to). predict() must not crash: it should warn to stderr and
    leave that source label's voxels untouched instead."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(inp))

    seg_data = np.zeros((8, 8, 8), dtype=np.uint8)
    # Large connected block of the general label (64 voxels) -> the kept component.
    seg_data[0:4, 0:4, 0:4] = 1
    # Tiny, disconnected specific-label voxel far away -> dropped by largest_component.
    seg_data[7, 7, 7] = 2

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {"background": 0, "whole": [1, 2, 3], "a": 2, "b": 3}
        post_largest_component = True
        post_nearest_label = True

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            return Image(
                data=seg_data.copy(),
                affine=np.eye(4),
                header=nib.Nifti1Image(seg_data, np.eye(4)).header,
            )

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out", iso=True)  # must not raise

    stderr = capsys.readouterr().err
    assert "Warning" in stderr
    assert str(inp) in stderr

    result = Image.load(out)
    assert 1 in np.unique(result.data)  # source label left untouched, not crashed
    assert 2 not in np.unique(result.data)  # was dropped by largest_component, not nearest_label


def test_segmodel_predict_skips_nearest_label_when_flag_false(tmp_path):
    """post_nearest_label defaults to False: the general label is left untouched
    even though _label_groups(labels) would find a group to remap."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(inp))

    seg_data = np.zeros((8, 8, 8), dtype=np.uint8)
    seg_data[0, 0, 0] = 2
    seg_data[0, 0, 1] = 1  # general label; would map to 2 if the flag were on

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {"background": 0, "whole": [1, 2, 3], "a": 2, "b": 3}
        # post_nearest_label left at the SegModel default (False)

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            return Image(
                data=seg_data.copy(),
                affine=np.eye(4),
                header=nib.Nifti1Image(seg_data, np.eye(4)).header,
            )

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out", iso=True)
    result = Image.load(out)
    assert result.data[0, 0, 1] == 1


def test_segmodel_predict_iso_false_resamples_back(tmp_path):
    """predict() with iso=False resamples seg back to original affine."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(inp))

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            # img is already 1mm — return seg in that space
            seg_data = np.zeros_like(img.data, dtype=np.uint8)
            return Image(data=seg_data, affine=img.affine, header=img.header)

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out", iso=False)
    result = Image.load(out)
    np.testing.assert_allclose(np.abs(result.affine[0, 0]), 2.0, atol=0.2)


def test_segmodel_predict_iso_true_keeps_model_space(tmp_path):
    """predict() with iso=True leaves seg in 1mm space."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    data = np.ones((8, 8, 8), dtype=np.float32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    inp = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(inp))

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            seg_data = np.zeros_like(img.data, dtype=np.uint8)
            return Image(data=seg_data, affine=img.affine, header=img.header)

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        out = M().predict(inp, tmp_path / "out", iso=True)
    result = Image.load(out)
    np.testing.assert_allclose(np.abs(result.affine[0, 0]), 1.0, atol=0.2)


def test_nnunet_predict_image_calls_run_inference(tmp_path):
    """NNUNetSegModel.predict_image calls _run_inference and returns Image."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import patch, MagicMock
    from uroseg.models.base import NNUNetSegModel
    from uroseg.utils.image import Image

    class TestModel(NNUNetSegModel):
        name = "test"
        description = ""
        weights_url = ""
        labels = {}
        nnunet_task = "Dataset999_Test"

    data = np.ones((8, 8, 8), dtype=np.float32)
    img = Image(
        data=data, affine=np.eye(4), header=nib.Nifti1Image(data, np.eye(4)).header
    )
    fake_seg = np.zeros((8, 8, 8), dtype=np.uint8)

    with patch(
        "uroseg.nnunet.helpers._run_inference", return_value=fake_seg
    ) as mock_infer:
        result = TestModel().predict_image(MagicMock(), img)

    assert isinstance(result, Image)
    mock_infer.assert_called_once()
    np.testing.assert_array_equal(result.data, fake_seg)


def test_segmodel_predict_dir_writes_outputs(tmp_path):
    import nibabel as nib
    import numpy as np
    from unittest.mock import MagicMock, patch
    from uroseg.models.base import SegModel
    from uroseg.utils.image import Image

    for name in ("a.nii.gz", "b.nii.gz"):
        nib.save(
            nib.Nifti1Image(np.zeros((5, 5, 5), dtype=np.float32), np.eye(4)),
            tmp_path / name,
        )

    class M(SegModel):
        name = "x"
        description = ""
        weights_url = ""
        labels = {}

        def init_predictor(self, model_dir, fold=0, device="cuda"):
            return MagicMock()

        def predict_image(self, predictor, img):
            return Image(
                data=np.zeros_like(img.data, dtype=np.uint8),
                affine=img.affine,
                header=img.header,
            )

    with (
        patch("uroseg.models.base._find_model_dir", return_value=tmp_path),
        patch("uroseg.models.base._resolve_data_dir", return_value=tmp_path),
    ):
        M().predict_dir(tmp_path, tmp_path / "out")

    assert len(list((tmp_path / "out").glob("*.nii.gz"))) == 2


def test_prostate_class_attrs():
    from uroseg.models.prostate import Prostate

    p = Prostate()
    assert p.name == "prostate"
    assert p.nnunet_task == "Dataset101_prostate"
    assert p.labels["background"] == 0
    assert isinstance(p.labels["prostate"], list)
    assert p.post_nearest_label is True


def test_bladder_class_attrs():
    from uroseg.models.bladder import Bladder

    b = Bladder()
    assert b.name == "bladder"
    assert b.labels["bladder"] == 1


def test_get_model_returns_prostate():
    from uroseg.models import get_model
    from uroseg.models.prostate import Prostate

    m = get_model("prostate")
    assert isinstance(m, Prostate)
    assert m.name == "prostate"


def test_list_models():
    from uroseg.models import list_models

    models = list_models()
    assert "prostate" in models
    assert "bladder" in models


def test_get_model_unknown_raises():
    from uroseg.models import get_model

    with pytest.raises(ValueError, match="Unknown model"):
        get_model("nonexistent_xyz")


def test_prostate_main_is_callable():
    from uroseg.models.prostate import main

    assert callable(main)


def test_compat_model_attr():
    from uroseg.models.prostate import MODEL, NNUNET_TASK

    assert MODEL.name == "prostate"
    assert NNUNET_TASK == "Dataset101_prostate"


def test_run_predict_array_returns_image(tmp_path):
    """run_predict_array calls predict_single_npy_array and returns Image in same space."""
    import sys
    import numpy as np
    import nibabel as nib
    from uroseg.utils.image import Image
    from uroseg.nnunet.helpers import run_predict_array

    # Build a fake model_dir with fold_0 subdir so glob finds it
    fold_dir = tmp_path / "trainer" / "fold_0"
    fold_dir.mkdir(parents=True)

    data = np.ones((10, 10, 10), dtype=np.float32)
    affine = np.eye(4)
    img = Image(data=data, affine=affine, header=nib.Nifti1Image(data, affine).header)

    fake_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    fake_seg[3:7, 3:7, 3:7] = 1

    mock_predictor = MagicMock()
    mock_predictor.predict_single_npy_array.return_value = fake_seg

    # Create mock for nnunetv2 module hierarchy
    mock_nnunetv2 = MagicMock()
    mock_nnunetv2.inference.predict_from_raw_data.nnUNetPredictor = MagicMock(
        return_value=mock_predictor
    )

    with patch.dict(
        sys.modules,
        {
            "nnunetv2": mock_nnunetv2,
            "nnunetv2.inference": mock_nnunetv2.inference,
            "nnunetv2.inference.predict_from_raw_data": mock_nnunetv2.inference.predict_from_raw_data,
        },
    ):
        result = run_predict_array(tmp_path, img, fold=0, device="cpu")

    assert isinstance(result, Image)
    assert result.data.shape == (10, 10, 10)
    np.testing.assert_array_equal(result.data, fake_seg)
    np.testing.assert_array_equal(result.affine, img.affine)

    # Verify predict_single_npy_array was called with (1, z, y, x) and spacing tuple
    call_args = mock_predictor.predict_single_npy_array.call_args
    assert call_args[0][0].shape == (1, 10, 10, 10)  # (1, z, y, x)
    assert call_args[0][1]["spacing"] == (1.0, 1.0, 1.0)


def test_suppress_nnunet_silences_print(capsys):
    """_suppress_nnunet redirects stdout so prints are hidden."""
    from uroseg.nnunet.helpers import _suppress_nnunet

    with _suppress_nnunet():
        print("should be hidden")
    captured = capsys.readouterr()
    assert captured.out == ""


def test_suppress_nnunet_sets_env_vars():
    """_suppress_nnunet sets dummy env vars for nnunet keys."""
    import os
    from uroseg.nnunet.helpers import _suppress_nnunet

    keys = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    for k in keys:
        os.environ.pop(k, None)
    with _suppress_nnunet():
        for k in keys:
            assert os.environ.get(k) == ""


def test_suppress_nnunet_restores_env(monkeypatch):
    """_suppress_nnunet restores original env var values on exit."""
    import os
    from uroseg.nnunet.helpers import _suppress_nnunet

    monkeypatch.setenv("nnUNet_raw", "original_value")
    with _suppress_nnunet():
        pass
    assert os.environ["nnUNet_raw"] == "original_value"


def test_init_predictor_initializes_from_folder(tmp_path):
    """_init_predictor calls initialize_from_trained_model_folder on the predictor."""
    import sys
    from unittest.mock import MagicMock, patch
    from uroseg.nnunet.helpers import _init_predictor

    fold_dir = tmp_path / "trainer" / "fold_0"
    fold_dir.mkdir(parents=True)
    (fold_dir / "checkpoint_final.pth").touch()

    mock_predictor = MagicMock()
    mock_nnunet = MagicMock()
    mock_nnunet.nnUNetPredictor.return_value = mock_predictor

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.device.return_value = MagicMock()

    with patch.dict(
        sys.modules,
        {
            "torch": mock_torch,
            "nnunetv2": MagicMock(),
            "nnunetv2.inference": MagicMock(),
            "nnunetv2.inference.predict_from_raw_data": mock_nnunet,
        },
    ):
        result = _init_predictor(tmp_path, fold=0, device="cpu")

    assert result is mock_predictor
    mock_predictor.initialize_from_trained_model_folder.assert_called_once()


def test_init_predictor_overrides_trainer_lookup(tmp_path):
    """Both the nnunetv2 <=2.6 and >=2.7 trainer lookups are replaced."""
    import sys
    from unittest.mock import MagicMock, patch
    from uroseg.nnunet.helpers import _default_trainer_class, _init_predictor

    fold_dir = tmp_path / "trainer" / "fold_0"
    fold_dir.mkdir(parents=True)

    mock_nnunet = MagicMock()
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False

    with patch.dict(
        sys.modules,
        {
            "torch": mock_torch,
            "nnunetv2": MagicMock(),
            "nnunetv2.inference": MagicMock(predict_from_raw_data=mock_nnunet),
            "nnunetv2.inference.predict_from_raw_data": mock_nnunet,
        },
    ):
        _init_predictor(tmp_path, fold=0, device="cpu")

    assert mock_nnunet.recursive_find_python_class is _default_trainer_class
    assert mock_nnunet.recursive_find_trainer_class_by_name is _default_trainer_class


def test_run_inference_calls_predict_single(tmp_path):
    """_run_inference passes (1,z,y,x) array to nnunet; returns seg in nibabel [x,y,z] shape."""
    import numpy as np
    import nibabel as nib
    from unittest.mock import MagicMock
    from uroseg.utils.image import Image
    from uroseg.nnunet.helpers import _run_inference

    data = np.ones((8, 8, 8), dtype=np.float32)
    img = Image(
        data=data, affine=np.eye(4), header=nib.Nifti1Image(data, np.eye(4)).header
    )
    # mock returns [z, y, x] as nnunet would
    mock_seg = np.zeros((8, 8, 8), dtype=np.uint8)

    mock_predictor = MagicMock()
    mock_predictor.predict_single_npy_array.return_value = mock_seg

    result = _run_inference(mock_predictor, img)

    call_args = mock_predictor.predict_single_npy_array.call_args
    assert call_args[0][0].shape == (1, 8, 8, 8)  # (1, z, y, x)
    assert call_args[0][1]["spacing"] == (1.0, 1.0, 1.0)
    assert result.shape == (8, 8, 8)  # transposed back to [x, y, z]
    np.testing.assert_array_equal(result, mock_seg)  # isotropic: transpose is identity
