"""A dialect whose impls use real Python control flow."""
from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from testdialects.thirdparty import norm

d = ir.Dialect("ctl")
LOG = []


@statement(dialect=d)
class SafeNorm(ir.Statement):
    name = "safe_norm"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class Piece(ir.Statement):
    name = "piece"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    mode: ir.SSAValue = info.argument(types.Int)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class Horner(ir.Statement):
    name = "horner"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    n: ir.SSAValue = info.argument(types.Int)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class NewtonSqrt(ir.Statement):
    name = "newton_sqrt"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)


@statement(dialect=d)
class Report(ir.Statement):
    name = "report"
    traits = frozenset({lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    verbose: ir.SSAValue = info.argument(types.Int)
    result: ir.ResultValue = info.result(types.Float)

@lowering.wraps(SafeNorm)
def safe_norm(x: float) -> float: ...
@lowering.wraps(Piece)
def piece(x: float, mode: int) -> float: ...
@lowering.wraps(Horner)
def horner(x: float, n: int) -> float: ...
@lowering.wraps(NewtonSqrt)
def newton_sqrt(x: float) -> float: ...
@lowering.wraps(Report)
def report(x: float, verbose: int) -> float: ...


@d.register
class Impl(interp.MethodTable):
    @interp.impl(SafeNorm)                      # early return + library call
    def safe_norm(self, _, frame, stmt):
        x = frame.get(stmt.x)
        if x > 100.0:
            return (0.0,)
        return (norm(x),)

    @interp.impl(Piece)                         # if/elif/else on an argument
    def piece(self, _, frame, stmt):
        x, mode = frame.get_values(stmt.args)
        if mode == 0:
            return (x * 2.0,)
        elif mode == 1:
            return (x + 1.0,)
        else:
            return (-x,)

    @interp.impl(Horner)                        # for loop
    def horner(self, _, frame, stmt):
        x, n = frame.get_values(stmt.args)
        acc = 0.0
        for i in range(n):
            acc = acc * x + (i + 1)
        return (acc,)

    @interp.impl(NewtonSqrt)                          # while loop
    def newton_sqrt(self, _, frame, stmt):
        x = frame.get(stmt.x)
        if x <= 0.0:
            return (0.0,)
        y = x
        while abs(y * y - x) > 1e-12 * x:
            y = (y + x / y) / 2.0
        return (y,)

    @interp.impl(Report)                        # effect inside nested branches
    def report(self, _, frame, stmt):
        x, verbose = frame.get_values(stmt.args)
        if x > 0:
            if verbose:
                LOG.append(("pos", x))
            else:
                LOG.append("pos")
        return (x,)
