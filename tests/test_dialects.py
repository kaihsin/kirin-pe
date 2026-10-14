"""User dialects: plain impls, the value API, and statement-level primitives."""
import pytest
from kirin import interp, ir, lowering, types
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt

import kirin_pe as pe
from testdialects import plain, prims, values

XS, KS = (-3.0, 0.0, 0.4, 2.5), (0, 1, 4)


# ---- plain impls (no kirin_pe API) and the value API share one kernel shape
@pytest.fixture(params=[plain, values], ids=["plain", "values"])
def dialect(request):
    return request.param


def test_matches_interpreter_with_effects(dialect):
    dialect.LOG.clear()
    f = pe.specialize(dialect.kernel, n=2, lo=-1.0, hi=2.0)
    assert dialect.LOG == [], "effects must not run during specialization"
    for x in XS:
        for k in KS:
            assert dialect.run_residual(f, x, k) == dialect.run_interp(x, k)


def test_static_runtime_object_is_lifted_not_mutated(dialect):
    shared = dialect.Tape()
    g = pe.specialize(dialect.kernel, tape=shared, n=2, lo=-1.0, hi=2.0)
    assert shared.ops == []
    g(0.4, 3)
    assert len(shared.ops) == 3


def test_no_kirin_evaluation_at_run_time(dialect, count_kirin_evals):
    f = pe.specialize(dialect.kernel, n=2, lo=-1.0, hi=2.0)
    expected = dialect.run_interp(0.4, 5)
    with count_kirin_evals() as calls:
        got = dialect.run_residual(f, 0.4, 5)
    assert calls == []
    assert got == expected


def test_value_api_residual():
    src = pe.specialize(values.kernel, n=2, lo=-1.0, hi=2.0).__source__
    assert "np_sin(x)" in src                 # NumPy ufunc via __array_ufunc__
    assert "max(" in src and "min(" in src    # staged min / max
    assert "if v" in src and "else" in src    # staged where
    assert "tape.rx(" in src and "tape.measure()" in src  # @dynamic methods
    assert "log(" in src                      # staged effect


# ---- statement-level registration: pe.primitive on a PrimitiveTable
def test_primitives_match_interpreter_with_effects():
    prims.LOG.clear()
    f = pe.specialize(prims.kernel, n=2, lo=-1.0, hi=2.0)
    assert prims.LOG == [], "the effect must not run during specialization"
    for x in XS:
        for k in (0, 1, 5):
            prims.LOG.clear()
            expected, log = prims.kernel(x, 2, k, -1.0, 2.0), list(prims.LOG)
            prims.LOG.clear()
            assert f(x, k) == expected and prims.LOG == log


def test_primitive_syntax_and_effect_call():
    src = pe.specialize(prims.kernel, n=2, lo=-1.0, hi=2.0).__source__
    assert "min(max(" in src
    assert "record(" in src


# ---- a new statement needs no specialization code at all
d = ir.Dialect("newstmt")


@statement(dialect=d)
class Smoothstep(ir.Statement):
    name = "smoothstep"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    e0: ir.SSAValue = info.argument(types.Float)
    e1: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class Sign(ir.Statement):
    name = "sign"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@lowering.wraps(Smoothstep)
def smoothstep(x: float, e0: float, e1: float) -> float: ...
@lowering.wraps(Sign)
def sign(x: float) -> float: ...


@d.register  # only the normal "main" method table
class Concrete(interp.MethodTable):
    @interp.impl(Smoothstep)
    def smoothstep(self, _, frame, stmt):
        x, e0, e1 = frame.get_values(stmt.args)
        t = (x - e0) / (e1 - e0)
        return (t * t * (3.0 - 2.0 * t),)

    @interp.impl(Sign)
    def sign(self, _, frame, stmt):
        x = frame.get(stmt.x)
        return (1.0 if x > 0 else -1.0,)


@structural_no_opt.add(d)
def newstmt_kernel(x: float, a: float, b: float):
    return smoothstep(x, a, b) * sign(x)


def test_new_statement_without_specialization_code():
    f = pe.specialize(newstmt_kernel, a=1.0, b=3.0)
    for x in (-2.0, 0.5, 2.0):
        assert f(x) == newstmt_kernel(x, 1.0, 3.0)
