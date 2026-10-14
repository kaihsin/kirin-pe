from kirin import ir, types, interp, lowering
from kirin.decl import info, statement
from kirin.prelude import structural_no_opt
import kirin_pe as pe
import thirdparty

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
        return (thirdparty.norm(frame.get(stmt.x)),)

    @interp.impl(Phase)
    def phase(self, _, frame, stmt):
        return (thirdparty.phase(frame.get(stmt.x)),)

@structural_no_opt.add(d)
def k1(x: float, c: float):
    return norm(x) + norm(c)

@structural_no_opt.add(d)
def k2(x: float):
    return phase(x)

for kern, args, static in [(k1, (-3.0, -2.0), dict(c=-2.0)), (k2, (1.5,), {})]:
    try:
        f = pe.specialize(kern, **static)
        print(f.__source__)
        dyn_args = args[: len(args) - len(static)]
        print("residual:", f(*dyn_args), "| interpreter:", kern(*args))
    except Exception as e:
        print(f"{kern.sym_name}: specialization failed: {type(e).__name__}: {e}\n")
