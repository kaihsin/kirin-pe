"""Impls that call library code we know nothing about: it never sees a Dyn."""
import pytest
from kirin import interp, ir, lowering, types
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt

import kirin_pe as pe
from testdialects import thirdparty
from testdialects import tp_impls  # noqa: F401  registers the star-import impls
from testdialects.tp_dialect import d as tp2, k_norm, k_phase

d = ir.Dialect("tp")


@statement(dialect=d)
class Norm(ir.Statement):
    name = "norm"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class Phase(ir.Statement):
    name = "phase"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@lowering.wraps(Norm)
def norm(x: float) -> float: ...
@lowering.wraps(Phase)
def phase(x: float) -> float: ...


@d.register
class Impl(interp.MethodTable):
    @interp.impl(Norm)
    def norm(self, _, frame, stmt):
        return (thirdparty.norm(frame.get(stmt.x)),)  # isinstance dispatch inside

    @interp.impl(Phase)
    def phase(self, _, frame, stmt):
        return (thirdparty.phase(frame.get(stmt.x)),)  # attribute access inside


@structural_no_opt.add(d)
def k1(x: float, c: float):
    return norm(x) + norm(c)


@structural_no_opt.add(d)
def k2(x: float):
    return phase(x)


@structural_no_opt.add(tp2)
def kern_star(x: float, c: float):
    return k_norm(x) + k_phase(x) + k_norm(c)


def test_isinstance_dispatch_runs_at_run_time():
    f = pe.specialize(k1, c=-2.0)
    assert "thirdparty.norm(x)" in f.__source__
    assert "2.0" in f.__source__  # norm(c) on the static input is folded
    for x in (-3.0, 0.5):
        assert f(x) == k1(x, -2.0)


def test_attribute_access_runs_at_run_time():
    f = pe.specialize(k2)
    assert "thirdparty.phase(x)" in f.__source__
    assert f(1.5) == k2(1.5)


@pytest.mark.parametrize("x", [-3.0, 0.5, 2.0])
def test_star_imported_functions(x):
    f = pe.specialize(kern_star, c=-2.0)
    assert "norm(x)" in f.__source__ and "phase(x)" in f.__source__
    assert f(x) == kern_star(x, -2.0)
