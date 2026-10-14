"""Escape hatches: statement-level registration under key="specialize"."""
from __future__ import annotations

import types as pytypes
import typing

from kirin import ir, interp

from .emitter import is_dyn

if typing.TYPE_CHECKING:
    from .specializer import Specializer


class PrimitiveTable(interp.MethodTable):
    """Register with `@dialect.register(key="specialize")`."""


def primitive(stmt_type, fn=None, *, syntax: str | None = None, effect: bool = False):
    """Declare that `stmt_type` is a primitive whose run-time behavior is `fn`.

    `fn` receives the statement's argument values in order. Static inputs are
    folded at specialization time (unless `effect=True`); otherwise the residual
    calls `fn` directly, or prints `syntax` (a str.format template over the args).
    """

    def build(fn, bind_self: bool):
        def impl_fn(table, sp: Specializer, frame: interp.Frame, stmt: ir.Statement):
            f = pytypes.MethodType(fn, table) if bind_self else fn
            vals = frame.get_values(stmt.args)
            n = len(stmt.results)
            if not effect and not any(map(is_dyn, vals)):
                r = f(*vals)
                return r if n != 1 else (r,)
            return sp.em.call(f, vals, n, hint=fn.__name__, syntax=syntax)

        impl_fn.__name__ = fn.__name__
        return interp.impl(stmt_type)(impl_fn)

    if fn is not None:  # primitive(Stmt, existing_callable)
        return build(fn, bind_self=False)
    return lambda fn: build(fn, bind_self=True)  # @primitive(Stmt) on a method


def rule(stmt_type):
    """A structural specialization rule: `(self, sp, frame, stmt) -> results`.

    Use `sp.em` to emit code, `is_dyn` to test values, and
    `sp.run_concrete(frame, stmt)` to defer to the normal impl.
    """
    return interp.impl(stmt_type)
