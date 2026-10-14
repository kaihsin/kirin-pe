import contextlib
import json
import os
import subprocess
import sys

import pytest
from kirin import interp


@pytest.fixture
def count_kirin_evals(monkeypatch):
    """Context manager yielding the list of Kirin statements evaluated inside it."""

    @contextlib.contextmanager
    def count():
        calls, orig = [], interp.InterpreterABC.frame_eval

        def spy(self, frame, node):
            calls.append(node.name)
            return orig(self, frame, node)

        with monkeypatch.context() as m:
            m.setattr(interp.InterpreterABC, "frame_eval", spy)
            yield calls

    return count


@pytest.fixture
def run_fresh(tmp_path, monkeypatch):
    """Work in `tmp_path`, and run code in a brand-new interpreter that sees our sys.path.

    The returned function runs `code` and returns its JSON stdout. Exported modules
    import the test dialects by name, so the child processes (including the check
    inside `kirin_pe.export`) inherit this process's import path.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))

    def run(code):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    return run
