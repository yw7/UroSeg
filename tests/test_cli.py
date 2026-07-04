import subprocess
import sys


def run_uroseg(*args):
    result = subprocess.run(
        [sys.executable, "-m", "uroseg.cli", *args], capture_output=True, text=True
    )
    return result


def test_list_shows_models():
    result = run_uroseg("list")
    assert result.returncode == 0
    assert "prostate" in result.stdout
    assert "bladder" in result.stdout


def test_list_prints_model_names(capsys):
    from uroseg.tools.list_models import main

    main()
    out = capsys.readouterr().out
    assert "prostate" in out
    assert "bladder" in out


def test_no_args_shows_help_exits_zero():
    result = run_uroseg()
    assert result.returncode == 0
    assert "prostate" in result.stdout
    assert "train nnunet" in result.stdout


def test_help_flag_exits_zero():
    for flag in ("-h", "--help"):
        result = run_uroseg(flag)
        assert result.returncode == 0
        assert "prostate" in result.stdout
        assert "resample" in result.stdout


def test_help_contains_commands():
    result = run_uroseg("--help")
    assert "resample" in result.stdout
    assert "train nnunet" in result.stdout
    assert "install" in result.stdout
    assert "crop" in result.stdout
    assert "predict <model>" in result.stdout


def test_list_redirects_to_help():
    help_result = run_uroseg("--help")
    list_result = run_uroseg("list")
    assert list_result.returncode == 0
    assert list_result.stdout == help_result.stdout
    # no-args and -h/-help must also produce identical output
    assert run_uroseg().stdout == help_result.stdout
    assert run_uroseg("-h").stdout == help_result.stdout


def test_unknown_flag_exits_nonzero():
    result = run_uroseg("--unknown-flag")
    assert result.returncode != 0


def test_unknown_model_exits_nonzero():
    result = run_uroseg("nonexistent_model", "--img", "x", "--out", "y")
    assert result.returncode != 0
    assert "Unknown model" in result.stderr


def test_predict_no_model_exits_nonzero():
    result = run_uroseg("predict")
    assert result.returncode != 0
    assert "Usage: uroseg predict" in result.stderr


def test_predict_help_exits_zero():
    result = run_uroseg("predict", "-h")
    assert result.returncode == 0
    assert "Usage: uroseg predict" in result.stdout


def test_predict_unknown_model_exits_nonzero():
    result = run_uroseg("predict", "nonexistent_model")
    assert result.returncode != 0
    assert "Unknown model" in result.stderr


def test_predict_dispatches_to_raw_model_parser():
    """`uroseg predict prostate --help` shows the raw-inference parser (--fold etc)."""
    result = run_uroseg("predict", "prostate", "--help")
    assert result.returncode == 0
    assert "--fold" in result.stdout


def test_bare_model_name_dispatches_to_pipeline_parser():
    """`uroseg prostate --help` shows the pipeline parser (segment + volumes)."""
    result = run_uroseg("prostate", "--help")
    assert result.returncode == 0
    assert "volumes" in result.stdout.lower()


def test_list_cli():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "uroseg.cli", "list"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "prostate" in result.stdout
    assert "bladder" in result.stdout


def test_train_no_engine_exits_nonzero():
    result = run_uroseg("train")
    assert result.returncode != 0
    assert "Engines:" in result.stderr  # new train.py prints _HELP to stderr


def test_train_unknown_engine_exits_nonzero():
    result = run_uroseg("train", "foo", "kidney")
    assert result.returncode != 0
    assert "Unknown engine" in result.stderr


def test_train_help_exits_zero():
    result = run_uroseg("train", "-h")
    assert result.returncode == 0
    assert (
        "Engines:" in result.stdout
    )  # new train.py prints _HELP; old argparse doesn't print 'Engines:'


def test_cli_uses_new_tool_paths():
    """Verify CLI still dispatches map/resample/etc correctly after tools/ move."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "uroseg.cli", "map", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--seg" in result.stdout or "--seg" in result.stderr


def test_cli_dispatches_dcminfo():
    result = run_uroseg("dcminfo", "--help")
    assert result.returncode == 0
    assert "--input" in result.stdout


def test_help_contains_dcminfo():
    result = run_uroseg("--help")
    assert "dcminfo" in result.stdout
