"""Plain Kirin: impls written as ordinary Python, no kirin_pe API anywhere in the dialect."""

import math as pymath
import timeit

from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt
from kirin.dialects import math

import kirin_pe as pe

# ============================================================ run-time pieces
LOG = []


class Tape:  # an ordinary class
    def __init__(self):
        self.ops = []

    def rx(self, theta: float) -> None:
        self.ops.append(("rx", theta))

    def measure(self) -> float:
        return sum(t for _, t in self.ops)


# ============================================================ the dialect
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
class Sign(ir.Statement):
    name = "sign"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=sig)
class Wave(ir.Statement):
    name = "wave"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    amp: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=sig)
class Record(ir.Statement):
    name = "record"
    traits = frozenset({lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=sig)
class Rx(ir.Statement):
    name = "rx"
    traits = frozenset({lowering.FromPythonCall()})
    tape: ir.SSAValue = info.argument(types.PyClass(Tape))
    theta: ir.SSAValue = info.argument(types.Float)


@statement(dialect=sig)
class Measure(ir.Statement):
    name = "measure"
    traits = frozenset({lowering.FromPythonCall()})
    tape: ir.SSAValue = info.argument(types.PyClass(Tape))
    result: ir.ResultValue = info.result(types.Float)


@lowering.wraps(Lerp)
def lerp(a: float, b: float, t: float) -> float: ...
@lowering.wraps(Clamp)
def clamp(x: float, lo: float, hi: float) -> float: ...
@lowering.wraps(Sign)
def sign(x: float) -> float: ...
@lowering.wraps(Wave)
def wave(x: float, amp: float) -> float: ...
@lowering.wraps(Record)
def record(x: float) -> float: ...
@lowering.wraps(Rx)
def rx(tape: Tape, theta: float) -> None: ...
@lowering.wraps(Measure)
def measure(tape: Tape) -> float: ...


# ============== the ONLY implementation: an ordinary "main" method table.
@sig.register
class SigImpl(interp.MethodTable):
    @interp.impl(Lerp)
    def lerp(self, _, frame, stmt):
        a, b, t = frame.get_values(stmt.args)
        return (a + (b - a) * t,)

    @interp.impl(Clamp)
    def clamp(self, _, frame, stmt):
        x, lo, hi = frame.get_values(stmt.args)
        return (min(max(x, lo), hi),)

    @interp.impl(Sign)
    def sign(self, _, frame, stmt):
        x = frame.get(stmt.x)
        return (1.0 if x > 0 else -1.0,)

    @interp.impl(Wave)
    def wave(self, _, frame, stmt):
        x, amp = frame.get_values(stmt.args)
        return (pymath.sin(x) * amp,)

    @interp.impl(Record)
    def record(self, _, frame, stmt):
        x = frame.get(stmt.x)
        LOG.append(x)
        return (x,)

    @interp.impl(Rx)
    def rx(self, _, frame, stmt):
        frame.get(stmt.tape).rx(frame.get(stmt.theta))
        return ()

    @interp.impl(Measure)
    def measure(self, _, frame, stmt):
        return (frame.get(stmt.tape).measure(),)


# ============================================================ the kernel
@structural_no_opt.add(sig)
def kernel(tape: Tape, x: float, n: int, k: int, lo: float, hi: float):
    acc = x
    for i in range(n):                        # static n: unrolled
        acc = lerp(acc, wave(acc, 0.5), 0.25)
    for j in range(k):                        # dynamic k: real Python loop
        acc = clamp(acc * 1.5 + j, lo, hi) * sign(acc)
        rx(tape, acc)
    acc = record(acc)
    return measure(tape) + math.sin(acc)


def run_interp(x, k):
    t = Tape(); LOG.clear()
    return kernel(t, x, 2, k, -1.0, 2.0), t.ops, list(LOG)


def run_residual(f, x, k):
    t = Tape(); LOG.clear()
    return f(t, x, k), t.ops, list(LOG)


if __name__ == "__main__":
    f = pe.specialize(kernel, n=2, lo=-1.0, hi=2.0)
    print(f.__source__)
    assert LOG == [], "effects must not run during specialization"

    for x in [-3.0, 0.0, 0.4, 2.5]:
        for k in [0, 1, 4]:
            assert run_residual(f, x, k) == run_interp(x, k), (x, k)
    print("residual == interpreter: results, tape ops and effect log")

    # a static run-time object is lifted, not mutated during specialization
    shared = Tape()
    g = pe.specialize(kernel, tape=shared, n=2, lo=-1.0, hi=2.0)
    assert shared.ops == []
    g(0.4, 3)
    assert len(shared.ops) == 3
    print("static Tape was lifted: untouched at specialization, used at run time")

    t_i = timeit.timeit(lambda: run_interp(0.4, 50), number=200) / 200
    t_r = timeit.timeit(lambda: run_residual(f, 0.4, 50), number=5000) / 5000
    print(f"k=50: interpreter {t_i*1e6:.0f} us/call | residual {t_r*1e6:.1f} us/call")
