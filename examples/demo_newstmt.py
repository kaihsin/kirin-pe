from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt
import kirin_pe as pe

d = ir.Dialect("mine")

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

@d.register   # ONLY the normal "main" method table, no "specialize" table at all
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
def k(x: float, a: float, b: float):
    return smoothstep(x, a, b) * sign(x)

f = pe.specialize(k, a=1.0, b=3.0)
print(f.__source__)
for x in [-2.0, 0.5, 2.0]:
    assert f(x) == k(x, 1.0, 3.0)
print("ok")
