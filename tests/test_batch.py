from __future__ import annotations
from pathlib import Path

_ITK_SAMPLE = (
    "WARNING: In D:\\a\\SimpleITK\\...\\itkImageSeriesReader.hxx, line 478\n"
    "ImageSeriesReader (000002DD5CCD80E0): Non uniform sampling or missing "
    "slices detected,  maximum nonuniformity:53.0357\n"
)


def _ok_worker(inp, out):
    Path(out).write_text("ok")
    return Path(out)


def _raises_on_bad(inp, out):
    if "bad" in str(inp):
        raise ValueError("boom")
    Path(out).write_text("ok")
    return Path(out)


def _warns_worker(inp, out):
    import sys

    print("ImageSeriesReader (0xabc): something odd", file=sys.stderr)
    Path(out).write_text("ok")
    return Path(out)


def test_extract_warnings_pulls_itk_message():
    from uroseg.utils.batch import _extract_warnings

    msgs = _extract_warnings(_ITK_SAMPLE)
    assert msgs == [
        "Non uniform sampling or missing slices detected,  "
        "maximum nonuniformity:53.0357"
    ]


def test_extract_warnings_empty_for_clean_text():
    from uroseg.utils.batch import _extract_warnings

    assert _extract_warnings("") == []
    assert _extract_warnings("\n  \n") == []


def test_extract_warnings_includes_stray_lines():
    from uroseg.utils.batch import _extract_warnings

    assert _extract_warnings("some stray print") == ["some stray print"]


def test_format_report_empty_when_all_clean():
    from uroseg.utils.batch import ItemResult, format_report

    results = [ItemResult(Path("a.nii.gz"), [], None)]
    assert format_report("uroseg reorient", results) == ""


def test_format_report_lists_warnings_and_failures():
    from uroseg.utils.batch import ItemResult, format_report

    results = [
        ItemResult(Path("a.nii.gz"), ["odd spacing"], None),
        ItemResult(Path("c.nii.gz"), [], "ValueError: boom"),
    ]
    report = format_report("uroseg reorient", results)
    assert "1 warning(s)" in report and "1 failure(s)" in report
    assert "a.nii.gz: odd spacing" in report
    assert "c.nii.gz: ValueError: boom" in report


def test_has_failures():
    from uroseg.utils.batch import ItemResult, has_failures

    assert has_failures([ItemResult(Path("a"), [], None)]) is False
    assert has_failures([ItemResult(Path("a"), [], "err")]) is True


def test_run_map_all_succeed(tmp_path):
    from uroseg.utils.batch import has_failures, run_map

    args = [(tmp_path / "i1", tmp_path / "o1"), (tmp_path / "i2", tmp_path / "o2")]
    results = run_map(_ok_worker, args, desc="t", quiet=True, n_jobs=1)

    assert has_failures(results) is False
    assert (tmp_path / "o1").exists() and (tmp_path / "o2").exists()


def test_run_map_isolates_failing_item(tmp_path):
    from uroseg.utils.batch import has_failures, run_map

    args = [
        (tmp_path / "good1", tmp_path / "good1.out"),
        (tmp_path / "bad", tmp_path / "bad.out"),
        (tmp_path / "good2", tmp_path / "good2.out"),
    ]
    results = run_map(_raises_on_bad, args, desc="t", quiet=True, n_jobs=1)

    assert has_failures(results) is True
    failures = [r for r in results if r.error]
    assert len(failures) == 1
    assert failures[0].output == tmp_path / "bad.out"
    assert "boom" in failures[0].error
    # the good items still produced their outputs
    assert (tmp_path / "good1.out").exists()
    assert (tmp_path / "good2.out").exists()


def test_run_map_captures_stderr_as_warning(tmp_path):
    from uroseg.utils.batch import run_map

    args = [(tmp_path / "i", tmp_path / "o")]
    results = run_map(_warns_worker, args, desc="t", quiet=True, n_jobs=1)

    assert results[0].warnings == ["something odd"]
