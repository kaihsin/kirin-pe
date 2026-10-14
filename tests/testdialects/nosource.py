"""An impl whose source can't be read (generated with exec)."""
from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt

d = ir.Dialect("nosrc")

@statement(dialect=d)
class Twice(ir.Statement):
    name = "twice"
    traits = frozenset({ir.Pure(), lowering.FromPythonCall()})
    x: ir.SSAValue = info.argument(types.Float)
    result: ir.ResultValue = info.result(types.Float)

@lowering.wraps(Twice)
def twice(x: float) -> float: ...

ns = {}
exec("def twice(self, _, frame, stmt):\n"
     "    x = frame.get(stmt.x)\n"
     "    return (x * 2.0 if x > 0 else 0.0,)\n", ns)
Impl = type("Impl", (interp.MethodTable,), {"twice": interp.impl(Twice)(ns["twice"])})
d.register(Impl)

@structural_no_opt.add(d)
def kern(x: float):
    return twice(x)
