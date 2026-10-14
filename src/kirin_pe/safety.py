"""Trace safety: a Dyn must never flow into code we know nothing about."""
from __future__ import annotations

import ast
import builtins
import sys

from .inliner import Unsupported, impl_ast


_SAFE_BUILTINS = {builtins.min, builtins.max, builtins.abs, builtins.pow}
_SAFE_CACHE: dict = {}


def _known_dyn_aware(obj) -> bool:
    """Callables that handle Dyn arguments correctly."""
    if getattr(obj, "__staged__", None) is not None or obj in _SAFE_BUILTINS:
        return True
    if getattr(obj, "__module__", None) in ("_operator", "operator"):
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(obj, np.ufunc)  # dispatches via __array_ufunc__


def trace_safe(fn) -> bool:
    """May this impl be run with Dyn inputs?

    Kirin's own impls are trusted. Otherwise every call in the body must be
    `frame.get*`, an operator, a staged function or a NumPy ufunc, and no
    attribute may be read off a run-time value. Anything else (an unknown
    library, isinstance, x.real, ...) could silently compute the wrong thing
    on a Dyn, so the statement is inlined from source instead of traced.
    """
    if fn in _SAFE_CACHE:
        return _SAFE_CACHE[fn]
    ok = (getattr(fn, "__module__", "") or "").startswith("kirin.")
    if not ok:
        try:
            fdef, (p_self, p_interp, p_frame, p_stmt) = impl_ast(fn)
        except Unsupported:
            fdef = None
        ok = fdef is not None
        glob = fn.__globals__ if ok else {}

        def resolve(e):
            names = {n.id for n in ast.walk(e) if isinstance(n, ast.Name)}
            if not names or names & {p_self, p_interp, p_frame, p_stmt}:
                raise LookupError
            code = compile(ast.Expression(ast.fix_missing_locations(e)), "<safe>", "eval")
            return eval(code, glob)

        body_nodes = [n for st in fdef.body for n in ast.walk(st)] if ok else []
        for n in body_nodes:  # the body only: not decorators or annotations
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                        and f.value.id == p_frame and f.attr in ("get", "get_values"):
                    continue
                try:
                    ok = _known_dyn_aware(resolve(f))
                except Exception:
                    ok = False
            elif isinstance(n, ast.Attribute):
                base = n.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                if not isinstance(base, ast.Name):
                    ok = False  # e.g. frame.get(stmt.x).real
                elif base.id not in (p_self, p_stmt, p_frame) and base.id not in glob \
                        and not hasattr(builtins, base.id):
                    ok = False  # attribute of a local value
            if not ok:
                break
    _SAFE_CACHE[fn] = ok
    return ok
