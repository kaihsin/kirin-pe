import json, subprocess, sys
from kirin import interp
from kirin.prelude import structural_no_opt
import kirin_pe as pe
import ctl
from ctl import safe_norm, piece, horner, newton_sqrt, report

dsl = structural_no_opt.add(ctl.d)

@dsl
def kern(x: float, mode: int, n: int, verbose: int):
    a = safe_norm(x)
    b = piece(a, mode)
    c = horner(b, n)
    d = newton_sqrt(c)
    return report(d - 2.0, verbose)


def interp_run(x, mode, n, verbose):
    ctl.LOG.clear()
    r = kern(x, mode, n, verbose)
    return r, list(ctl.LOG)


cases = [dict(mode=1, n=3, verbose=1),   # everything but x static
         dict(mode=0),                    # n and verbose dynamic
         dict()]                          # only the kernel is fixed
xs = [-150.0, -2.0, 0.3, 4.0, 250.0]
for i, static in enumerate(cases):
    f = pe.specialize(kern, **static)
    print(f"=== static = {static}\n{f.__source__}")
    dyn = [p for p in ("x", "mode", "n", "verbose") if p not in static]
    for x in xs:
        for extra in [dict(mode=2, n=4, verbose=0), dict(mode=0, n=0, verbose=1)]:
            full = {"x": x, **extra, **static}
            ctl.LOG.clear()
            got = f(*[full[p] for p in dyn]), list(ctl.LOG)
            assert got == interp_run(**full), (static, full, got)

    # no Kirin statement evaluation at run time
    calls, orig = [], interp.InterpreterABC.frame_eval
    interp.InterpreterABC.frame_eval = lambda s, fr, nd: (calls.append(nd), orig(s, fr, nd))[1]
    f(*[{"x": 0.3, "mode": 1, "n": 3, "verbose": 1}[p] for p in dyn])
    interp.InterpreterABC.frame_eval = orig
    assert calls == [], calls

    # export and run in a fresh process
    path = f"out_control_{i}.py"
    pe.export(f, path, state=pe.ExportState.IMPORT)
    full = {"x": 0.3, "mode": 1, "n": 3, "verbose": 1, **static}
    args = [full[p] for p in dyn]
    code = (f"import runpy, json, ctl; m = runpy.run_path({path!r});"
            f"r = m['kern_spec'](*{args!r}); print(json.dumps([r, ctl.LOG]))")
    out = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True,
                                    text=True, check=True).stdout)
    expect = interp_run(**full)
    assert out == [expect[0], [list(e) if isinstance(e, tuple) else e for e in expect[1]]]
    print(f"--> matches interpreter, 0 Kirin evaluations at run time, exported to {path}\n")
