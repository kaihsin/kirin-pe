"""Smoke test: every walkthrough example still runs.

The behavior is tested in-process by the other test modules. Examples run in
their own process, from their own folder, because they import helper modules by
name and the step-by-step drafts each register their own scf rules.
"""
import pathlib
import subprocess
import sys

import pytest

EXAMPLES_DIR = pathlib.Path(__file__).parent.parent / "examples"
EXAMPLES = [
    # the step-by-step versions from the discussion
    "steps/demo.py",
    "steps/demo_generic.py",
    "steps/demo_native.py",
    # the kirin_pe framework
    "demo_regress.py",
    "demo_pe.py",
    "demo_values.py",
    "demo_plain.py",
    "check_no_interp.py",
    "demo_newstmt.py",
    "demo_thirdparty.py",
    "demo_starimport.py",
    "demo_impl_control.py",
    "demo_export.py",
]


@pytest.mark.parametrize("example", EXAMPLES)
def test_example(example):
    path = EXAMPLES_DIR / example
    r = subprocess.run([sys.executable, path.name], cwd=path.parent,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
