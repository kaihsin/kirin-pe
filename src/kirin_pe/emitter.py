"""Residual code buffer (`Emitter`) and run-time placeholder values (`Dyn`)."""
from __future__ import annotations

import operator
from contextlib import contextmanager


def is_lit(v):
    """Values that can be printed as Python literals (nan / inf cannot)."""
    if isinstance(v, float):
        return v == v and v not in (float("inf"), float("-inf"))
    return v is None or isinstance(v, (bool, int, str))


class NeedsResidual(Exception):
    """A concrete impl tried to inspect a value that is only known at run time."""


# ============================================================================
# Residual code buffer
# ============================================================================
class Emitter:
    def __init__(self):
        self.lines, self.depth, self.n, self.env = [], 1, 0, {}
        self.origins: dict[str, tuple[str, str]] = {}  # lifted name -> (module, attr)
        self.helpers: list[str] = []  # source of helper functions emitted for impls
        self.reserved: set[str] = set()

    def line(self, s: str):
        self.lines.append("    " * self.depth + s)

    @contextmanager
    def indent(self):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def fresh(self, cls: type | None = None) -> "Dyn":
        self.n += 1
        return (cls or Dyn)(self, f"v{self.n}")

    def lift(self, obj, hint: str, origin: tuple[str, str] | None = None) -> str:
        """Cross-stage persistence: make a specialize-time object reachable at run time.

        `origin` records where the object was found (module, global name) so that
        `export` can turn it back into an import.
        """
        for k, v in self.env.items():
            if v is obj:
                if origin and k not in self.origins:
                    self.origins[k] = origin
                return k
        name = self.unique(hint if hint.isidentifier() else "_k")
        self.env[name] = obj
        if origin:
            self.origins[name] = origin
        return name

    def unique(self, hint: str) -> str:
        name, i = hint, 0
        while name in self.env or name in self.reserved:
            i += 1
            name = f"{hint}_{i}"
        return name

    def lit(self, v) -> str:
        if isinstance(v, Dyn):
            return v.name
        if is_lit(v):
            r = repr(v)
            return f"({r})" if isinstance(v, (int, float)) and r.startswith("-") else r
        return self.lift(v, "_k")

    def call(self, f, args, nresults: int = 1, *, hint=None, syntax=None, returns=None):
        """The one emission rule: residualize `f(*args)`, optionally spelled as `syntax`."""
        syntax = syntax or (NATIVE.get(f) if nresults == 1 else None)
        if syntax is not None:
            rhs = syntax.format(*map(self.lit, args))
        else:
            fname = self.lift(f, hint or getattr(f, "__name__", "_f"))
            rhs = f"{fname}({', '.join(self.lit(a) for a in args)})"
        outs = tuple(self.fresh(dyn_class(returns)) for _ in range(nresults))
        lhs = ", ".join(o.name for o in outs)
        self.line(f"{lhs} = {rhs}" if outs else rhs)
        return outs


# Pure spelling, no semantics: operator.add(a, b) prints as `a + b`.
_bin = {"add": "+", "sub": "-", "mul": "*", "truediv": "/", "floordiv": "//",
        "mod": "%", "pow": "**", "matmul": "@", "lshift": "<<", "rshift": ">>",
        "and_": "&", "or_": "|", "xor": "^", "lt": "<", "le": "<=", "gt": ">",
        "ge": ">=", "eq": "==", "ne": "!="}
NATIVE = {getattr(operator, k): "{} " + op + " {}" for k, op in _bin.items()}
NATIVE.update({operator.neg: "-{}", operator.pos: "+{}", operator.invert: "~{}",
               operator.abs: "abs({})", operator.getitem: "{}[{}]"})


# ============================================================================
# Dyn: a value known only at run time. Operators generated from `operator`.
# ============================================================================
class Dyn:
    __hash__ = object.__hash__

    def __init__(self, em: Emitter, name: str):
        self.em, self.name = em, name

    def __repr__(self):
        return self.name

    def _refuse(self, *_):
        raise NeedsResidual(self.name)

    __bool__ = __float__ = __int__ = __index__ = __complex__ = _refuse
    __iter__ = __len__ = _refuse

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        """NumPy asks the value: np.sin(x), np.exp(x), ... all land here."""
        if method != "__call__" or kwargs:
            return NotImplemented
        return self.em.call(ufunc, args, hint=f"np_{ufunc.__name__}")[0]


_SKIP = {"__call__", "__contains__", "__setitem__", "__delitem__", "__index__",
         "__not__", "__inv__", "__concat__"}
_ops = [n for n in dir(operator) if n.startswith("__") and n.endswith("__")
        and callable(getattr(operator, n)) and not isinstance(getattr(operator, n), type)]
for _n in _ops:
    if _n in _SKIP or (_n.startswith("__i") and f"__{_n[3:]}" in _ops):
        continue
    _f = getattr(operator, _n)
    setattr(Dyn, _n, lambda s, *o, _f=_f: s.em.call(_f, (s, *o))[0])
    _r = "__r" + _n[2:]
    if hasattr(int, _r) or hasattr(float, _r):
        setattr(Dyn, _r, lambda s, o, _f=_f: s.em.call(_f, (o, s))[0])


def is_dyn(v) -> bool:
    return isinstance(v, Dyn)


DYN_CLASSES: dict[type, type] = {}  # @dynamic class -> its Dyn subclass
ACTIVE: list[Emitter] = []  # emitters of specializations currently running


def dyn_class(t):
    """The Dyn subclass for run-time class `t` (or plain Dyn)."""
    return DYN_CLASSES.get(t, Dyn) if t is not None else Dyn
