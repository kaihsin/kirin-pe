"""export: residuals as standalone modules, checked in a fresh process."""
import pytest

import kirin_pe as pe
from testdialects import branchy, nosource, plain
from test_thirdparty import kern_star


def test_star_imports_become_imports(run_fresh):
    f = pe.specialize(kern_star, c=-2.0)
    src = pe.export(f, "out_starimport.py")
    assert "from testdialects.thirdparty import norm" in src
    got = run_fresh("import runpy, json; m = runpy.run_path('out_starimport.py');"
                    "print(json.dumps([m['kern_star_spec'](x) for x in (-3.0, 0.5, 2.0)]))")
    assert got == [kern_star(x, -2.0) for x in (-3.0, 0.5, 2.0)]


def test_mutable_module_state_refused_by_default(run_fresh):
    g = pe.specialize(plain.kernel, n=2, lo=-1.0, hi=2.0)
    with pytest.raises(pe.ExportError, match="mutable global testdialects.plain.LOG"):
        pe.export(g, "out_plain.py")


def test_state_import_binds_the_target_processs_global(run_fresh):
    g = pe.specialize(plain.kernel, n=2, lo=-1.0, hi=2.0)
    src = pe.export(g, "out_plain.py", state=pe.ExportState.IMPORT)
    assert "from testdialects.plain import LOG" in src
    got = run_fresh("import runpy, json; from testdialects import plain;"
                    "m = runpy.run_path('out_plain.py'); t = plain.Tape();"
                    "r = m['kernel_spec'](t, 0.4, 5); print(json.dumps([r, t.ops, plain.LOG]))")
    r, ops, log = plain.run_interp(0.4, 5)
    assert got == [r, [list(o) for o in ops], log]


def test_state_pickle_embeds_a_snapshot(run_fresh):
    plain.LOG[:] = [1.5]
    g = pe.specialize(plain.kernel, n=2, lo=-1.0, hi=2.0)
    src = pe.export(g, "out_plain_pickle.py", state=pe.ExportState.PICKLE)
    assert "from testdialects.plain import LOG" not in src
    got = run_fresh("import runpy, json; from testdialects import plain;"
                    "m = runpy.run_path('out_plain_pickle.py');"
                    "m['kernel_spec'](plain.Tape(), 0.4, 2); print(json.dumps([m['LOG'], plain.LOG]))")
    assert got[0][0] == 1.5 and len(got[0]) == 2  # the snapshot, plus this run's record
    assert got[1] == []                           # the real global is untouched


def test_static_object_is_pickled(run_fresh):
    shared = plain.Tape()
    shared.rx(0.125)
    h = pe.specialize(plain.kernel, tape=shared, n=2, lo=-1.0, hi=2.0)
    src = pe.export(h, "out_static_tape.py", state=pe.ExportState.IMPORT)
    assert "_DATA = _pickle.loads(" in src
    got = run_fresh("import runpy, json; m = runpy.run_path('out_static_tape.py');"
                    "m['kernel_spec'](0.4, 3); print(json.dumps(next(iter(m['_DATA'].values())).ops))")
    assert len(got) == 1 + 3  # the snapshot's op, plus 3 from this run


def test_branchy_impl_is_exportable(run_fresh):
    k = pe.specialize(branchy.kern)
    pe.export(k, "out_branchy.py")
    got = run_fresh("import runpy, json; m = runpy.run_path('out_branchy.py');"
                    "print(json.dumps([m['kern_spec'](x) for x in (-3.0, 50.0, 500.0)]))")
    assert got == [branchy.kern(x) for x in (-3.0, 50.0, 500.0)]


def test_impl_without_source_falls_back_and_is_refused(run_fresh):
    k = pe.specialize(nosource.kern)
    assert any(n.endswith("_impl") for n in k.__globals__)
    for x in (-1.0, 2.0):
        assert k(x) == nosource.kern(x)
    with pytest.raises(pe.ExportError, match="fell back to Kirin's interpreter"):
        pe.export(k, "out_nosource.py")


def test_rejects_non_residuals(tmp_path):
    with pytest.raises(TypeError):
        pe.export(lambda x: x, tmp_path / "out.py")


def test_rejects_unknown_state(tmp_path):
    f = pe.specialize(branchy.kern)
    with pytest.raises(ValueError):
        pe.export(f, tmp_path / "out.py", state="bogus")


def test_state_accepts_plain_strings(run_fresh):
    g = pe.specialize(plain.kernel, n=2, lo=-1.0, hi=2.0)
    assert pe.export(g, "a.py", state="import") == pe.export(g, "b.py", state=pe.ExportState.IMPORT)
