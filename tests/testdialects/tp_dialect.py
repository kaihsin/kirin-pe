"""Dialect + statements, kept apart from the impls so names don't clash."""
from kirin import ir, types, lowering
from kirin.decl import info, statement

d = ir.Dialect("tp2")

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
def k_norm(x: float) -> float: ...
@lowering.wraps(Phase)
def k_phase(x: float) -> float: ...
