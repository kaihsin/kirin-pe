"""A statement whose impl has an `if` around a library call (not straight-line)."""
from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt
from testdialects.thirdparty import norm

d = ir.Dialect("branchy")

@statement(dialect=d)
class SafeNorm(ir.Statement):
    name = "safe_norm"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)

@lowering.wraps(SafeNorm)
def safe_norm(x: float) -> float: ...

@d.register
class Impl(interp.MethodTable):
    @interp.impl(SafeNorm)
    def safe_norm(self, _, frame, stmt):
        x = frame.get(stmt.x)
        if x > 100.0:
            return (0.0,)
        return (norm(x),)

@structural_no_opt.add(d)
def kern(x: float):
    return safe_norm(x) * 2.0
