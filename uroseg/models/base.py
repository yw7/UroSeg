from __future__ import annotations
import argparse
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from uroseg.utils.batch import ItemResult, format_report, has_failures
from uroseg.utils.image import Image, save_nifti_seg
from uroseg.tools.average4d import average4d
from uroseg.tools.transform_seg2image import transform_seg2image
from uroseg.tools.largest_component import largest_component
from uroseg.tools.nearest_label import nearest_label


def _extract_release_id(url: str) -> str:
    return url.rstrip("/").split("/")[-2]


def _download_zip(url: str, tmp_dir: Path) -> Path:
    zip_name = url.split("/")[-1]
    zip_path = tmp_dir / zip_name
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=zip_name) as bar:

        def reporthook(count, block_size, total_size):
            if total_size > 0:
                bar.total = total_size
            bar.update(block_size)

        try:
            urllib.request.urlretrieve(url, zip_path, reporthook=reporthook)
        except urllib.error.HTTPError as e:
            print(
                f"\nDownload failed: HTTP {e.code} {e.reason}\n  URL: {url}",
                file=sys.stderr,
            )
            sys.exit(1)
        except urllib.error.URLError as e:
            print(f"\nDownload failed: {e.reason}\n  URL: {url}", file=sys.stderr)
            sys.exit(1)
        except OSError as e:
            print(f"\nDownload failed: {e}\n  URL: {url}", file=sys.stderr)
            sys.exit(1)
    return zip_path


def _extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    zip_path.unlink()


def _find_model_dir(name: str, data_dir: Path) -> Path:
    model_root = data_dir / name
    if not model_root.exists():
        raise FileNotFoundError(
            f"Model '{name}' not found under {data_dir}.\n"
            f"Run: uroseg install --model {name}"
        )
    releases = sorted(
        (d for d in model_root.iterdir() if d.is_dir()),
        reverse=True,
    )
    if not releases:
        raise FileNotFoundError(
            f"No releases found for model '{name}' under {model_root}."
        )
    return releases[0]


def _resolve_data_dir() -> Path:
    from uroseg.utils.utils import resolve_data_path

    return resolve_data_path()


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    """Add standard inference args to a parser (used by each model's CLI)."""
    from uroseg.utils.utils import add_common_args, data_dir_help

    parser.add_argument("img", help="Input image file or folder")
    parser.add_argument(
        "out",
        nargs="?",
        default=None,
        help="Output file or folder. "
        "Default for single-file input: <stem>_<model>.nii.gz next to input. "
        "Default for folder input: current directory.",
    )
    parser.add_argument(
        "--fold", "-f", type=int, default=0, help="nnU-Net fold (default: 0)"
    )
    parser.add_argument(
        "--device", "-d", default="cuda", choices=["cuda", "cpu", "mps"]
    )
    parser.add_argument(
        "--iso",
        action="store_true",
        default=False,
        help="Leave output in 1mm canonical space (default: resample back to input)",
    )
    parser.add_argument("--out-suffix", default="", help="Output filename suffix")
    parser.add_argument("--out-prefix", default="", help="Output filename prefix")
    parser.add_argument("--data-dir", default=None, help=data_dir_help())
    parser.add_argument("--results-dir", type=Path, help="Use local nnUNet/results instead of installed weights")
    add_common_args(parser)


def _label_groups(labels: dict) -> dict[int, list[int]]:
    """List-valued entries in a labels dict encode {general: [general, specific...]}."""
    return {v[0]: v[1:] for v in labels.values() if isinstance(v, list) and len(v) > 1}


class SegModel:
    name: str
    description: str
    weights_url: str
    labels: dict
    post_largest_component: bool = False
    post_nearest_label: bool = False

    def install(self, data_dir: Path) -> None:
        if not self.weights_url:
            print(f"  {self.name}: no weights_url — skipping.")
            return
        release_id = _extract_release_id(self.weights_url)
        dest = data_dir / self.name / release_id
        if dest.exists():
            print(f"  {self.name}: already installed at {dest}")
            return
        print(f"  Downloading {self.name}...")
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = _download_zip(self.weights_url, Path(tmp))
            _extract_zip(zip_path, dest)
        print(f"  Done. Weights installed at {dest}")

    def _resolve_model_dir(self, data_dir: Path, auto_install: bool = False) -> Path:
        """Return the weights dir matching this model's current weights_url.

        Unlike _find_model_dir (which just picks the newest release folder
        present on disk), this checks the exact release id encoded in
        weights_url so a code update to a newer release is detected even if
        an older release is already installed.
        """
        if not self.weights_url:
            return _find_model_dir(self.name, data_dir)
        release_id = _extract_release_id(self.weights_url)
        expected_dir = data_dir / self.name / release_id
        if not expected_dir.exists():
            if not auto_install:
                raise FileNotFoundError(
                    f"Model '{self.name}' not installed at version {release_id}.\n"
                    f"Run: uroseg install --model {self.name}"
                )
            print(f"Model '{self.name}' not installed or out of date — downloading...")
            self.install(data_dir)
        return expected_dir

    def init_predictor(self, model_dir: Path, fold: int = 0, device: str = "cuda"):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement init_predictor()"
        )

    def predict_image(self, predictor, img: Image) -> Image:
        """Pure inference on img (canonical 1mm). Returns seg in model space."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement predict_image()"
        )

    def predict(
        self,
        input: Path | str,
        output_dir: Path | str,
        fold: int = 0,
        device: str = "cuda",
        iso: bool = False,
    ) -> Path:
        """Single-file Python API: load → canonical+1mm → infer → post-process → save."""
        input_path = Path(input)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / input_path.name
        model_dir = self._resolve_model_dir(_resolve_data_dir())
        predictor = self.init_predictor(model_dir, fold=fold, device=device)
        self._predict_batch(predictor, [input_path], iso, dest_fn=lambda _: out_path)
        return out_path

    def _predict_batch(
        self, predictor, inputs: list, iso: bool, dest_fn, collect_errors: bool = False
    ) -> list[ItemResult]:
        """Inner loop shared by predict, predict_dir and predict_cli.

        With collect_errors, a failing input is recorded and the batch continues;
        otherwise the exception propagates (single-file, fail-fast).
        """
        results = []
        for inp in inputs:
            out_path = Path(dest_fn(inp))
            try:
                self._predict_one(predictor, inp, iso, out_path)
                error = None
            except Exception as exc:  # noqa: BLE001 - report, don't abort the batch
                if not collect_errors:
                    raise
                error = f"{type(exc).__name__}: {exc}"
            results.append(ItemResult(out_path, [], error))
        return results

    def _predict_one(self, predictor, inp, iso: bool, out_path: Path) -> None:
        """Predict a single input and write the segmentation to out_path."""
        img_orig = average4d(Image.load(inp))
        img_1mm = img_orig.as_canonical().resample((1.0, 1.0, 1.0))
        seg = self.predict_image(predictor, img_1mm)
        if self.post_largest_component:
            seg.data = largest_component(seg.data, binarize=True)
        if self.post_nearest_label:
            for source, targets in _label_groups(self.labels).items():
                try:
                    seg.data = nearest_label(seg.data, source, labels=targets)
                except ValueError as e:
                    print(f"Warning: {inp}: {e}", file=sys.stderr)
        if not iso:
            seg = transform_seg2image(seg, img_orig)
        save_nifti_seg(seg.data, seg.affine, seg.header, str(out_path))

    def predict_dir(
        self,
        input_dir: Path,
        output_dir: Path,
        fold: int = 0,
        device: str = "cuda",
        iso: bool = False,
    ) -> None:
        """Batch Python API: predict all NIfTIs in a directory, predictor init once."""
        from uroseg.utils.utils import collect_niftis

        inputs = collect_niftis(Path(input_dir))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = self._resolve_model_dir(_resolve_data_dir())
        predictor = self.init_predictor(model_dir, fold=fold, device=device)
        self._predict_batch(
            predictor,
            inputs,
            iso,
            dest_fn=lambda inp: output_dir / inp.name,
        )

    def _resolve_output(self, args, inputs: list) -> tuple:
        """Return (dest_fn, display_path) based on input/output args."""
        from uroseg.utils.utils import build_output_path, strip_nifti_ext

        single = Path(args.img).is_file()
        out_arg = args.out

        if out_arg is None and single:
            inp = inputs[0]
            name = strip_nifti_ext(inp.name)
            out_file = (
                inp.parent
                / f"{args.out_prefix}{name}{args.out_suffix}_{self.name}.nii.gz"
            )
            return (lambda _: out_file), out_file

        if single and out_arg is not None and not Path(out_arg).is_dir():
            s = out_arg
            if s.endswith(".nii") and not s.endswith(".nii.gz"):
                s += ".gz"
            elif not s.endswith(".nii.gz"):
                s += ".nii.gz"
            out_file = Path(s)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            return (lambda _: out_file), out_file

        out_dir = Path(out_arg if out_arg is not None else ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        return (
            lambda inp: build_output_path(
                inp, out_dir, args.out_prefix, args.out_suffix
            ),
            out_dir,
        )

    def predict_cli(self, args) -> None:
        """CLI prediction: auto-install (or update to the pinned release), tqdm progress, predictor init once."""
        from uroseg.utils.utils import collect_niftis, resolve_data_path

        if getattr(args, "results_dir", None) is not None:
            dataset = args.results_dir / self.nnunet_task
            folds = list(dataset.glob(f"*/fold_{args.fold}"))
            if len(folds) != 1:
                sys.exit(f"Expected one model for fold {args.fold} in {dataset}, found {len(folds)}")
            model_dir = folds[0].parent
        else:
            model_dir = self._resolve_model_dir(resolve_data_path(args.data_dir), auto_install=True)
        inputs = collect_niftis(args.img)
        if not inputs:
            print(f"No NIfTI files found in {args.img}", file=sys.stderr)
            sys.exit(1)
        dest_fn, display_out = self._resolve_output(args, inputs)
        predictor = self.init_predictor(model_dir, fold=args.fold, device=args.device)
        filtered = [
            inp for inp in inputs if args.overwrite or not dest_fn(inp).exists()
        ]
        results = self._predict_batch(
            predictor,
            tqdm(filtered, desc=f"uroseg {self.name}", disable=args.quiet),
            args.iso,
            dest_fn=dest_fn,
            collect_errors=True,
        )
        if not args.quiet:
            print(
                f"Segmentation{'s' if len(inputs) > 1 else ''} saved to {display_out}"
            )
            report = format_report(f"uroseg {self.name}", results)
            if report:
                print(report, file=sys.stderr)
        if has_failures(results):
            sys.exit(1)

    @classmethod
    def cli_main(cls) -> None:
        """Entry point for each model's CLI. Call as `MyModel.cli_main()` from main()."""
        parser = argparse.ArgumentParser(
            prog=f"uroseg {cls.name}", description=cls.description
        )
        add_inference_args(parser)
        args = parser.parse_args()
        cls().predict_cli(args)


class NNUNetSegModel(SegModel):
    nnunet_task: str

    def init_predictor(self, model_dir: Path, fold: int = 0, device: str = "cuda"):
        from uroseg.nnunet.helpers import _init_predictor

        return _init_predictor(model_dir, fold=fold, device=device)

    def predict_image(self, predictor, img: Image) -> Image:
        """Pure inference on img (canonical 1mm). Returns seg in 1mm canonical space."""
        from uroseg.nnunet.helpers import _run_inference

        seg_array = _run_inference(predictor, img)
        return Image(data=seg_array, affine=img.affine, header=img.header)
