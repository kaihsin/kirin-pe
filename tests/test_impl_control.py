"""Impls with real Python control flow: if/elif/else, for, while, effects in branches."""
import pytest
from kirin.prelude import structural_no_opt

import kirin_pe as pe
from testdialects import ctl
from testdialects.ctl import horner, newton_sqrt, piece, report, safe_norm

PARAMS = ("x", "mode", "n", "verbose")


@structural_no_opt.add(ctl.d)
def kern(x: float, mode: int, n: int, verbose: int):
    a = safe_norm(x)
    b = piece(a, mode)
    c = horner(b, n)
    d = newton_sqrt(c)
    return report(d - 2.0, verbose)


def interp_run(**full):
    ctl.LOG.clear()
    return kern(*[full[p] for p in PARAMS]), list(ctl.LOG)


def residual_run(f, static, **full):
    ctl.LOG.clear()
    return f(*[full[p] for p in PARAMS if p not in static]), list(ctl.LOG)


CASES = [dict(mode=1, n=3, verbose=1),  # everything but x static
         dict(mode=0),                   # n and verbose dynamic
         dict()]                         # only the kernel is fixed
SAMPLE = dict(x=0.3, mode=1, n=3, verbose=1)


@pytest.mark.parametrize("static", CASES, ids=str)
def test_matches_interpreter(static):
    f = pe.specialize(kern, **static)
    for x in (-150.0, -2.0, 0.3, 4.0, 250.0):
        for extra in (dict(mode=2, n=4, verbose=0), dict(mode=0, n=0, verbose=1)):
            full = {"x": x, **extra, **static}
            assert residual_run(f, static, **full) == interp_run(**full), full


@pytest.mark.parametrize("static", CASES, ids=str)
def test_no_kirin_evaluation_at_run_time(static, count_kirin_evals):
    f = pe.specialize(kern, **static)
    with count_kirin_evals() as calls:
        residual_run(f, static, **{**SAMPLE, **static})
    assert calls == []


def test_static_branches_pruned_and_loops_unrolled():
    src = pe.specialize(kern, mode=1, n=3, verbose=1).__source__
    assert "mode" not in src and "verbose" not in src  # if/elif/else on statics pruned
    assert "horner_inl" not in src                     # static for loop unrolled
    assert "LOG.append('pos')" not in src              # untaken effect branch dropped


def test_dynamic_control_flow_compiles_to_helpers():
    src = pe.specialize(kern).__source__
    assert "def horner_inl(" in src       # dynamic for loop
    assert "def newton_sqrt_inl(" in src  # while loop
    assert "if mode == 0:" in src         # dynamic if/elif/else stays residual


@pytest.mark.parametrize("i, static", list(enumerate(CASES)), ids=str)
def test_export_runs_in_fresh_process(i, static, run_fresh):
    f = pe.specialize(kern, **static)
    path = f"out_control_{i}.py"
    pe.export(f, path, state=pe.ExportState.IMPORT)
    full = {**SAMPLE, **static}
    args = [full[p] for p in PARAMS if p not in static]
    out = run_fresh(f"import runpy, json; from testdialects import ctl;"
                    f"m = runpy.run_path({path!r});"
                    f"r = m['kern_spec'](*{args!r}); print(json.dumps([r, ctl.LOG]))")
    r, log = interp_run(**full)
    assert out == [r, [list(e) if isinstance(e, tuple) else e for e in log]]
