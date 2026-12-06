from __future__ import annotations
import sys

# Subcommand name → module exposing a main() that parses the remaining argv.
_TOOL_MODULES = {
    "average4d": "uroseg.tools.average4d",
    "map": "uroseg.tools.map_labels",
    "resample": "uroseg.tools.resample",
    "preview": "uroseg.tools.preview",
    "crop": "uroseg.tools.crop",
    "largest_component": "uroseg.tools.largest_component",
    "nearest_label": "uroseg.tools.nearest_label",
    "reorient": "uroseg.tools.reorient",
    "cpdir": "uroseg.tools.cpdir",
    "transform_seg2image": "uroseg.tools.transform_seg2image",
    "volume": "uroseg.tools.volume",
    "dcminfo": "uroseg.tools.dcminfo",
    "convert": "uroseg.tools.convert",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "list"):
        from uroseg.tools.list_models import show_help

        show_help()
        return

    cmd = sys.argv[1]

    if cmd == "install":
        sys.argv = sys.argv[:1] + sys.argv[2:]
        _run_install()
    elif cmd == "predict":
        sys.argv = sys.argv[:1] + sys.argv[2:]
        _predict_dispatch_wrapper()
    elif cmd == "train":
        sys.argv = sys.argv[:1] + sys.argv[2:]
        _train_dispatch_wrapper()
    elif cmd in _TOOL_MODULES:
        import importlib

        sys.argv = sys.argv[:1] + sys.argv[2:]
        importlib.import_module(_TOOL_MODULES[cmd]).main()
    elif cmd.startswith("-"):
        print(f"Unknown option: {cmd}. Run 'uroseg --help' for help.", file=sys.stderr)
        sys.exit(1)
    else:
        _dispatch_pipeline(cmd)


def _run_install() -> None:
    import argparse
    from uroseg.models import get_model, list_models
    from uroseg.utils.utils import resolve_data_path, data_dir_help

    parser = argparse.ArgumentParser(
        description="Download and install UroSeg model weights."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--model",
        nargs="+",
        metavar="MODEL",
        help="One or more organ model names (e.g. prostate bladder)",
    )
    group.add_argument(
        "--all", action="store_true", help="Install all available models"
    )
    parser.add_argument("--data-dir", default=None, help=data_dir_help())
    args = parser.parse_args()
    data_path = resolve_data_path(args.data_dir)
    names = list_models() if args.all else args.model
    print(f"Installing {len(names)} model(s) to {data_path}...")
    for name in names:
        get_model(name).install(data_path)


def _train_dispatch_wrapper() -> None:
    _ENGINES = {"nnunet": "Train with nnU-Net + SmaugLab"}
    _HELP = "Usage: uroseg train <engine> ORGAN [options]\nEngines:\n  nnunet    Train with nnU-Net + SmaugLab"
    argv = sys.argv[1:]
    if argv and argv[0] in ("-h", "--help"):
        print(_HELP)
        sys.exit(0)
    if not argv:
        print(_HELP, file=sys.stderr)
        sys.exit(1)
    engine = argv[0]
    if engine not in _ENGINES:
        print(f"Unknown engine: '{engine}'\n{_HELP}", file=sys.stderr)
        sys.exit(1)
    sys.argv = sys.argv[:1] + sys.argv[2:]
    if engine == "nnunet":
        from uroseg.nnunet.train import main as run

        run()


def _predict_dispatch_wrapper() -> None:
    from uroseg.models import list_models

    _HELP = (
        "Usage: uroseg predict <model> [options]\n"
        f"Models: {', '.join(sorted(list_models()))}"
    )
    argv = sys.argv[1:]
    if argv and argv[0] in ("-h", "--help"):
        print(_HELP)
        sys.exit(0)
    if not argv:
        print(_HELP, file=sys.stderr)
        sys.exit(1)
    _dispatch_model(argv[0])


def _dispatch_model(model: str) -> None:
    import importlib
    from uroseg.models import list_models

    if model not in list_models():
        print(
            f"Unknown model or subcommand: '{model}'\n"
            f"Run 'uroseg --help' to see available models and commands.",
            file=sys.stderr,
        )
        sys.exit(1)
    sys.argv = sys.argv[:1] + sys.argv[2:]
    mod = importlib.import_module(f"uroseg.models.{model}")
    mod.main()


def _dispatch_pipeline(name: str) -> None:
    import importlib
    from uroseg.pipelines import list_pipelines

    if name not in list_pipelines():
        print(
            f"Unknown model or subcommand: '{name}'\n"
            f"Run 'uroseg --help' to see available models and commands.",
            file=sys.stderr,
        )
        sys.exit(1)
    sys.argv = sys.argv[:1] + sys.argv[2:]
    mod = importlib.import_module(f"uroseg.pipelines.{name}")
    mod.main()


if __name__ == "__main__":
    main()
