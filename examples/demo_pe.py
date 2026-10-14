"""A user-defined dialect, specialized with kirin_pe."""

import math as pymath
import timeit

from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt
from kirin.dialects import math

import kirin_pe as pe

# ---------------------------------------------------------------- the dialect
sig = ir.Dialect("sig")


@statement(dialect=sig)
class Lerp(ir.Statement):
    name = "lerp"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    a: ir.SSAValue = info.argument(types.Float)
    b: ir.SSAValue = info.argument(types.Float)
    t: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=sig)
class Clamp(ir.Statement):
    name = "clamp"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    lo: ir.SSAValue = info.argument(types.Float)
    hi: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=sig)
class Record(ir.Statement):
    name = "record"
    traits = frozenset({lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@lowering.wraps(Lerp)
def lerp(a: float, b: float, t: float) -> float: ...
@lowering.wraps(Clamp)
def clamp(x: float, lo: float, hi: float) -> float: ...
@lowering.wraps(Record)
def record(x: float) -> float: ...


LOG = []


# ------------------------------------------- semantics: the normal method table
@sig.register
class SigConcrete(interp.MethodTable):
    @interp.impl(Lerp)
    def lerp(self, _, frame, stmt):
        a, b, t = frame.get_values(stmt.args)
        return (a + (b - a) * t,)

    @interp.impl(Clamp)
    def clamp(self, _, frame, stmt):
        x, lo, hi = frame.get_values(stmt.args)
        return (min(max(x, lo), hi),)

    @interp.impl(Record)
    def record(self, _, frame, stmt):
        x = frame.get(stmt.x)
        LOG.append(x)
        return (x,)


# --------------------------- the *only* specialization code the user writes
@sig.register(key="specialize")
class SigPrims(pe.PrimitiveTable):
    # Lerp: nothing to register, its impl is plain arithmetic.

    # Clamp's impl compares values, so declare it a primitive and spell it natively.
    @pe.primitive(Clamp, syntax="min(max({}, {}), {})")
    def clamp(self, x, lo, hi):
        return min(max(x, lo), hi)

    # Record has a side effect: it must run at run time, never while specializing.
    @pe.primitive(Record, effect=True)
    def record(self, x):
        LOG.append(x)
        return x


@math.dialect.register(key="specialize")
class MathPrims(pe.PrimitiveTable):
    sin = pe.primitive(math.stmts.sin, pymath.sin)  # residual calls math.sin directly


# ---------------------------------------------------------------- the kernel
kernel_dsl = structural_no_opt.add(sig)


@kernel_dsl
def kernel(x: float, n: int, k: int, lo: float, hi: float):
    acc = x
    for i in range(n):                       # static n: unrolled
        acc = lerp(acc, math.sin(acc), 0.25)
    for j in range(k):                       # dynamic k: real Python loop
        acc = clamp(acc * 1.5 + j, lo, hi)
    acc = record(acc)                        # effect: run time only
    return acc


if __name__ == "__main__":
    f = pe.specialize(kernel, n=2, lo=-1.0, hi=2.0)
    print(f.__source__)
    assert LOG == [], "the effect must not run during specialization"

    for x in [-3.0, 0.0, 0.4, 2.5]:
        for k in [0, 1, 5]:
            LOG.clear(); expected = kernel(x, 2, k, -1.0, 2.0); log_i = list(LOG)
            LOG.clear(); got = f(x, k)
            assert got == expected and LOG == log_i, (x, k, got, expected)
    print("residual matches the Kirin interpreter, including the effect log")

    t_i = timeit.timeit(lambda: kernel(0.4, 2, 50, -1.0, 2.0), number=200) / 200
    t_r = timeit.timeit(lambda: f(0.4, 50), number=20000) / 20000
    print(f"k=50: interpreter {t_i*1e6:.0f} us/call | residual {t_r*1e6:.1f} us/call")
