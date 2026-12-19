import json
import os
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, MagicMock

from uroseg.nnunet import train


class ResumeTests(TestCase):
    def test_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "nnUNet"
            task = "Dataset101_prostate"
            raw = root / "raw" / task
            results = root / "results"
            model = results / task / "nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres"
            fold = model / "fold_0"
            output = fold / "test"
            for folder in (raw / "imagesTr", raw / "imagesTs", raw / "labelsTs", output):
                folder.mkdir(parents=True)
            checkpoint = fold / "checkpoint_final.pth"
            label = raw / "labelsTs" / "a.nii.gz"
            pred = output / label.name
            summary = output / "summary.json"
            for path in (checkpoint, model / "dataset.json", model / "plans.json",
                         raw / "imagesTs" / "a_0000.nii.gz", label, pred):
                path.write_bytes(b"fixture")

            other = output / "b.nii.gz"
            for path in (raw / "imagesTs" / "b_0000.nii.gz", raw / "labelsTs" / other.name, other):
                path.write_bytes(b"current")
            calls = []

            def run(cmd, check):
                calls.append(cmd[0])
                if cmd[0] == "nnUNetv2_predict":
                    self.assertIn("--continue_prediction", cmd)
                    self.assertFalse(pred.exists())
                    self.assertEqual(other.read_bytes(), b"current")
                    pred.write_bytes(b"prediction")
                elif cmd[0] == "nnUNetv2_evaluate_folder":
                    summary.write_text(json.dumps({
                        "mean": {}, "metric_per_case": [{"prediction_file": str(p)} for p in (pred, other)]
                    }))
                elif cmd[0] == "nnUNetv2_export_model_to_zip":
                    with zipfile.ZipFile(cmd[cmd.index("-o") + 1], "w") as z:
                        for path in (checkpoint, model / "dataset.json", model / "plans.json"):
                            z.write(path, path.relative_to(results))
                else:
                    self.fail(cmd)

            config = MagicMock()
            config.validate_file.return_value = []
            with (
                patch.dict(os.environ),
                patch.dict(sys.modules, {"smauglab.add_trainer": MagicMock(), "smauglab.config": config}),
                patch.object(sys, "argv", ["train", "prostate", "-d", tmp, "--aug-config", "config.json"]),
                patch.object(train._utils, "load_model_module", return_value=MagicMock(NNUNET_TASK=task)),
                patch.object(train, "generate_dataset_json", return_value={}),
                patch.object(train.subprocess, "run", side_effect=run),
            ):
                # Geometry errors should come from nnU-Net without re-predicting.
                with patch.object(train.subprocess, "run", side_effect=ValueError("shape mismatch")) as failed:
                    with self.assertRaisesRegex(ValueError, "shape mismatch"):
                        train.main()
                    self.assertEqual(failed.call_args.args[0][0], "nnUNetv2_evaluate_folder")
                train.main()
                self.assertEqual(calls, ["nnUNetv2_evaluate_folder", "nnUNetv2_export_model_to_zip"])
                calls.clear()
                train.main()
                self.assertEqual(calls, [])
                os.utime(summary, (1, 1))
                train.main()
                self.assertEqual(calls, ["nnUNetv2_evaluate_folder"])
                calls.clear()
                pred.unlink()
                train.main()
                self.assertEqual(calls, ["nnUNetv2_predict", "nnUNetv2_evaluate_folder"])
                with zipfile.ZipFile(next((root / "exports").glob("*.zip"))) as z:
                    self.assertEqual(z.namelist().count(summary.relative_to(results).as_posix()), 1)

                calls.clear()
                (model / "plans.json").write_bytes(b"changed")
                os.utime(pred, (1, 1))
                train.main()
                self.assertEqual(calls, ["nnUNetv2_predict", "nnUNetv2_evaluate_folder",
                                         "nnUNetv2_export_model_to_zip"])

                calls.clear()
                next((root / "exports").glob("*.zip")).write_bytes(b"broken")
                train.main()
                self.assertEqual(calls, ["nnUNetv2_export_model_to_zip"])
