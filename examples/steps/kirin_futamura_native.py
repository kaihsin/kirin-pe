"""Generic first Futamura projection over Kirin's concrete interpreter.

There is exactly ONE emission rule:   out = f(args...)
 - Python operators reach it through Dyn dunders that are *generated* from the
   `operator` module, so `x + 1` residualizes as `add(x, 1)`.
 - Any statement whose concrete impl can't see through a Dyn (math.sin calling
   float(), a loop over a dynamic range, ...) is residualized as a call to that
   statement's own concrete impl, wrapped as a runtime thunk.

Nothing here knows about any dialect. Per-statement "specialize" impls are
optional optimizations; IfElse gets one so both branches are specialized
instead of interpreted at run time.
"""

import operator
from contextlib import contextmanager
from dataclasses import dataclass

from kirin import ir, interp
from kirin.dialects import scf
from kirin.dialects.scf.stmts import IfElse


class NeedsResidual(Exception):
    """A concrete impl tried to inspect a value that is only known at run time."""


# ---------- residual code buffer + the single emission rule -------------------
class Emitter:
    def __init__(self):
        self.lines, self.depth, self.n, self.env = [], 1, 0, {}

    def line(self, s):
        self.lines.append("    " * self.depth + s)

    @contextmanager
    def indent(self):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def fresh(self):
        self.n += 1
        return Dyn(self, f"v{self.n}")

    def lift(self, obj, hint):
        """Cross-stage persistence: make a specialize-time object reachable at run time."""
        for k, v in self.env.items():
            if v is obj:
                return k
        name = hint if hint not in self.env else f"{hint}_{len(self.env)}"
        self.env[name] = obj
        return name

    def lit(self, v):
        if isinstance(v, Dyn):
            return v.name
        if v is None or isinstance(v, (bool, int, float, str)):
            r = repr(v)
            # parenthesize negatives so `x ** -2` / `-2.0 ** x` keep their meaning
            return f"({r})" if isinstance(v, (int, float)) and r.startswith("-") else r
        return self.lift(v, "_k")

    def call(self, f, args, nresults=1, hint=None):
        """THE emission rule: residualize `f(*args)`."""
        if f in NATIVE and nresults == 1:  # print it as Python syntax instead of a call
            out = self.fresh()
            self.line(f"{out.name} = " + NATIVE[f].format(*map(self.lit, args)))
            return (out,)
        fname = self.lift(f, hint or getattr(f, "__name__", "_f"))
        outs = tuple(self.fresh() for _ in range(nresults))
        rhs = f"{fname}({', '.join(self.lit(a) for a in args)})"
        if nresults == 0:
            self.line(rhs)
        elif nresults == 1:
            self.line(f"{outs[0].name} = {rhs}")
        else:
            self.line(f"{', '.join(o.name for o in outs)} = {rhs}")
        return outs


# ---------- printing table: how to *spell* an operator call in Python --------
# Pure syntax, no semantics: `call(operator.add, (a, b))` prints as `a + b`
# instead of `add(a, b)`. Operands are always names or literals, so no
# precedence handling is needed beyond the negative-literal parens in `lit`.
_bin = {"add": "+", "sub": "-", "mul": "*", "truediv": "/", "floordiv": "//",
        "mod": "%", "pow": "**", "matmul": "@", "lshift": "<<", "rshift": ">>",
        "and_": "&", "or_": "|", "xor": "^", "lt": "<", "le": "<=", "gt": ">",
        "ge": ">=", "eq": "==", "ne": "!="}
NATIVE = {getattr(operator, k): "{} " + op + " {}" for k, op in _bin.items()}
NATIVE.update({operator.neg: "-{}", operator.pos: "+{}", operator.invert: "~{}",
               operator.abs: "abs({})", operator.getitem: "{}[{}]"})


# ---------- Dyn: dunders generated from Python's data model, not hand-written --
class Dyn:
    __hash__ = object.__hash__

    def __init__(self, em, name):
        self.em, self.name = em, name

    def __repr__(self):
        return self.name

    def _refuse(self, *_):
        raise NeedsResidual(self.name)

    # anything that would force a concrete answer out of a Dyn
    __bool__ = __float__ = __int__ = __index__ = __complex__ = _refuse
    __iter__ = __len__ = _refuse


_SKIP = {"__call__", "__contains__", "__setitem__", "__delitem__", "__index__",
         "__not__", "__inv__", "__concat__"}
_ops = [n for n in dir(operator) if n.startswith("__") and n.endswith("__")
        and callable(getattr(operator, n)) and not isinstance(getattr(operator, n), type)]
for _n in _ops:
    if _n in _SKIP or (_n.startswith("__i") and f"__{_n[3:]}" in _ops):
        continue  # not an expression, or an in-place variant
    _f = getattr(operator, _n)
    setattr(Dyn, _n, lambda s, *o, _f=_f: s.em.call(_f, (s, *o))[0])
    _r = "__r" + _n[2:]
    if hasattr(int, _r) or hasattr(float, _r):  # Python's reflected operand protocol
        setattr(Dyn, _r, lambda s, o, _f=_f: s.em.call(_f, (o, s))[0])


# ---------- generic fallback: residualize a statement as a call to its impl ---
def free_values(node: ir.Statement):
    """SSA values used inside `node` but defined outside it, in a stable order."""
    defined, used = set(), []
    for s in node.walk():
        defined.update(s.results)
        for r in s.regions:
            for b in r.blocks:
                defined.update(b.args)
    for s in node.walk():
        for a in s.args:
            if a not in defined and a not in used:
                used.append(a)
    return used


def make_thunk(dialects, node, captured):
    """A runtime function that runs `node`'s concrete impl on real values."""
    rt = interp.Interpreter(dialects).initialize()
    static = {k: v for k, v in captured.items() if not isinstance(v, Dyn)}
    dyn_keys = [k for k, v in captured.items() if isinstance(v, Dyn)]

    def thunk(*vals):
        frame = interp.Frame(node)
        frame.entries.update(static)
        frame.set_values(dyn_keys, vals)
        res = rt.frame_eval(frame, node)
        if not isinstance(res, tuple):
            raise RuntimeError(f"cannot residualize control transfer {node.name}")
        return res if len(node.results) != 1 else res[0]

    return thunk, [captured[k] for k in dyn_keys]


@dataclass
class Specializer(interp.Interpreter):
    keys = ("specialize", "main")
    em: Emitter = None

    def frame_eval(self, frame, node):
        mark = len(self.em.lines)
        try:
            return super().frame_eval(frame, node)  # concrete impl, unmodified
        except NeedsResidual:
            del self.em.lines[mark:]  # drop partial output from the failed attempt
            if node.has_trait(ir.IsTerminator):
                raise
            captured = {v: frame.get(v) for v in free_values(node)}
            thunk, dyn_args = make_thunk(self.dialects, node, captured)
            return self.em.call(thunk, dyn_args, len(node.results), hint=f"{node.name}_impl")


# ---------- optional optimization: specialize both branches of a dynamic if ---
@scf.dialect.register(key="specialize")
class SpecializeScf(interp.MethodTable):
    @interp.impl(IfElse)
    def if_else(self, sp: Specializer, frame: interp.Frame, stmt: IfElse):
        cond = frame.get(stmt.cond)
        if not isinstance(cond, Dyn):
            body = stmt.then_body if cond else stmt.else_body
            return sp.frame_call_region(frame, stmt, body, cond)
        em = sp.em
        outs = tuple(em.fresh() for _ in stmt.results)
        for header, body in (("if {}:", stmt.then_body), ("else:", stmt.else_body)):
            em.line(header.format(cond.name))
            with em.indent():
                ys = sp.frame_call_region(frame, stmt, body, cond)
                for o, y in zip(outs, ys):
                    em.line(f"{o.name} = {em.lit(y)}")
                if not outs:
                    em.line("pass")
        return outs


# ---------- the projection -----------------------------------------------------
def specialize(kernel: ir.Method, **static):
    em = Emitter()
    params = kernel.arg_names[1:]
    args = [static[p] if p in static else Dyn(em, p) for p in params]
    sp = Specializer(kernel.dialects)
    sp.em = em
    _, result = sp.run(kernel, *args)

    name = f"{kernel.sym_name}_spec"
    src = f"def {name}({', '.join(p for p in params if p not in static)}):\n"
    src += "".join(l + "\n" for l in em.lines)
    src += f"    return {em.lit(result)}\n"
    ns = dict(em.env)
    exec(compile(src, f"<{name}>", "exec"), ns)
    fn = ns[name]
    fn.__source__ = src
    return fn
