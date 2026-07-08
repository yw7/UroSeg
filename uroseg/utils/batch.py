from __future__ import annotations
import contextlib
import functools
import io
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tqdm.contrib.concurrent import process_map

# ITK/GDCM warnings look like "ClassName (0x1a2b): the actual message".
_ITK_MESSAGE_RE = re.compile(r"^\w+ \([0-9A-Fa-fx]+\): (.+)$")


@dataclass
class ItemResult:
    """Outcome of processing one batch item."""

    output: Path
    warnings: list[str]
    error: str | None


@contextlib.contextmanager
def _capture_stderr():
    """Redirect the real stderr (fd 2) into a buffer for the duration of the block.

    ITK writes its warnings from C++ straight to fd 2, so a Python-level
    ``redirect_stderr`` misses them. Degrades to a no-op when stderr has no real
    file descriptor (e.g. under some test capture harnesses).
    """
    captured = io.StringIO()
    try:
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        yield captured
        return

    saved_fd = os.dup(stderr_fd)
    tmp = tempfile.TemporaryFile(mode="w+b")
    sys.stderr.flush()
    os.dup2(tmp.fileno(), stderr_fd)
    try:
        yield captured
    finally:
        sys.stderr.flush()
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)
        tmp.seek(0)
        captured.write(tmp.read().decode("utf-8", "replace"))
        tmp.close()


def _extract_warnings(text: str) -> list[str]:
    """Extract human-readable warning messages from captured stderr text."""
    messages = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("WARNING: In "):
            continue
        match = _ITK_MESSAGE_RE.match(line)
        messages.append(match.group(1) if match else line)
    return messages


def _run_item(func: Callable, out_index: int, args: tuple) -> ItemResult:
    """Run one item, catching its exceptions and capturing its stderr warnings."""
    output = Path(args[out_index])
    with _capture_stderr() as captured:
        try:
            func(*args)
            error = None
        except Exception as exc:  # noqa: BLE001 - report, don't abort the batch
            error = f"{type(exc).__name__}: {exc}"
    return ItemResult(output, _extract_warnings(captured.getvalue()), error)


def run_map(
    func: Callable,
    arg_tuples: list[tuple],
    *,
    desc: str,
    quiet: bool,
    n_jobs: int,
    out_index: int = -1,
) -> list[ItemResult]:
    """Map func over arg_tuples in parallel, isolating each item.

    A failing item is recorded rather than aborting the run; per-item stderr
    warnings are captured. After the bar, a combined report is printed (unless
    quiet). Returns one ItemResult per input tuple.
    """
    results = process_map(
        functools.partial(_run_item, func, out_index),
        arg_tuples,
        max_workers=n_jobs,
        disable=quiet,
        desc=desc,
    )
    if not quiet:
        report = format_report(desc, results)
        if report:
            print(report, file=sys.stderr)
    return results


def format_report(desc: str, results: list[ItemResult]) -> str:
    """Render the after-the-bar summary of warnings and failures (empty if none)."""
    warned = [r for r in results if r.warnings]
    failed = [r for r in results if r.error]
    if not warned and not failed:
        return ""

    lines = [f"{desc}: {len(warned)} warning(s), {len(failed)} failure(s)"]
    if warned:
        lines.append("  warnings:")
        for r in warned:
            for msg in r.warnings:
                lines.append(f"    {r.output.name}: {msg}")
    if failed:
        lines.append("  failures:")
        for r in failed:
            lines.append(f"    {r.output.name}: {r.error}")
    return "\n".join(lines)


def has_failures(results: list[ItemResult]) -> bool:
    """True if any item recorded an error."""
    return any(r.error for r in results)
