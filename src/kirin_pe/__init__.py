"""kirin_pe — first Futamura projection as a Kirin framework.

    fn = kirin_pe.specialize(kernel, n=3)   # -> plain Python function of the rest

Semantics live in your dialect's normal "main" method tables. Residualization
rules live on VALUES, not statements: the specializer runs each impl with
`Dyn` placeholders for unknown inputs, and every operation an impl performs on
a `Dyn` writes residual code. So you describe the value API once:

  * Python operators ............ built in (generated from `operator`)
  * opaque functions ............ fn = kirin_pe.staged(math.sin)
  * selects / min / max ......... kirin_pe.where, kirin_pe.min, kirin_pe.max
  * NumPy ufuncs ................ built in (Dyn implements __array_ufunc__)
  * effects ..................... kirin_pe.staged(fn, effect=True)
  * run-time objects ............ @kirin_pe.dynamic on the class: its methods
                                  residualize as method calls

and then write impls against it. A new statement needs no specialization code.

Escape hatches, registered with `@dialect.register(key="specialize")` on a
`kirin_pe.PrimitiveTable`:
  * kirin_pe.primitive(Stmt, ...) for impls you don't own (e.g. Kirin's math)
  * @kirin_pe.rule(Stmt) for control-flow statements (scf rules ship built in)
Anything else that can't see through a Dyn becomes a call to its own impl.
"""

from .emitter import Dyn, Emitter, NeedsResidual, is_dyn
from .values import dynamic, max, min, staged, where
from .tables import PrimitiveTable, primitive, rule
from .specializer import Specializer, specialize
from .exporter import ExportError, ExportState, export
from . import rules as _rules  # noqa: F401  registers the built-in scf rules

__all__ = ["specialize", "export", "ExportError", "ExportState", "staged", "dynamic", "where", "min", "max", "is_dyn",
           "PrimitiveTable", "primitive", "rule",
           "Dyn", "Emitter", "Specializer", "NeedsResidual"]
