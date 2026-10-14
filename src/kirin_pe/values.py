"""Value-level API: what impls are written against."""
from __future__ import annotations

import builtins
import functools
import inspect
import typing

from .emitter import ACTIVE, DYN_CLASSES, Dyn, is_dyn


def staged(fn=None, *, syntax: str | None = None, effect: bool = False, returns=None):
    """Make `fn` aware of Dyn: real arguments -> call it now; any Dyn -> emit a call.

    `effect=True` always emits the call (never runs at specialization time).
    `returns` names a @dynamic class for the result. Works as a decorator too.
    """
    if fn is None:
        return lambda f: staged(f, syntax=syntax, effect=effect, returns=returns)

    @functools.wraps(fn)
    def wrapper(*args):
        dyn = next((a for a in args if is_dyn(a)), None)
        em = dyn.em if dyn is not None else (ACTIVE[-1] if effect and ACTIVE else None)
        if em is None:  # plain run (interpreter or residual code): just call it
            return fn(*args)
        nres = 0 if typing.get_type_hints(fn).get("return", object) is type(None) else 1
        outs = em.call(fn, args, nres, hint=fn.__name__, syntax=syntax, returns=returns)
        return outs[0] if outs else None

    wrapper.__staged__ = fn
    return wrapper


where = staged(lambda c, a, b: a if c else b, syntax="({1} if {0} else {2})")
where.__name__ = "where"
min = staged(builtins.min, syntax="min({}, {})")
max = staged(builtins.max, syntax="max({}, {})")


def dynamic(cls):
    """Class decorator: values of `cls` are always run-time objects.

    Calling a public method on one during specialization emits `obj.method(...)`.
    A `-> None` annotation means no result; a @dynamic return annotation types it.
    Static instances passed to specialize() are lifted, never mutated early.
    """
    ns = {}
    for name, m in inspect.getmembers(cls, inspect.isfunction):
        if name.startswith("_"):
            continue
        ret = typing.get_type_hints(m).get("return", object)
        nres = 0 if ret is type(None) else 1

        def method(self, *args, _m=m, _n=nres, _ret=ret, _name=name):
            syntax = f"{{}}.{_name}(" + ", ".join(["{}"] * len(args)) + ")"
            outs = self.em.call(_m, (self, *args), _n, syntax=syntax, returns=_ret)
            return outs[0] if outs else None

        ns[name] = method
    DYN_CLASSES[cls] = type(f"Dyn{cls.__name__}", (Dyn,), ns)
    return cls
