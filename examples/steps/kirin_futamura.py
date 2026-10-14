"""First Futamura projection on top of Kirin's own concrete interpreter.

specialize(kernel, n=3)  ->  a plain Python function of the remaining args.

The trick: the *unmodified* "main" method tables (the ones that run kernels)
do the specialization. Static values are real Python values, so those impls
just compute. Dynamic values are `Dyn` objects whose operators record Python
source instead of computing, so the same impls emit residual code.
Only control flow on a Dyn needs a dedicated "specialize" impl.
"""

from contextlib import contextmanager
from dataclasses import dataclass

from kirin import ir, interp
from kirin.dialects import scf
from kirin.dialects.scf.stmts import IfElse


# ---------- residual code buffer ----------------------------------------------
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

    def lit(self, v):
        """Turn a value into residual source: a name, a literal, or a lifted global."""
        if isinstance(v, Dyn):
            return v.name
        if v is None or isinstance(v, (bool, int, float, str)):
            return repr(v)
        name = f"_k{len(self.env)}"  # cross-stage persistence for non-literals
        self.env[name] = v
        return name


# ---------- a value only known at run time ------------------------------------
class Dyn:
    def __init__(self, em, name):
        self.em, self.name = em, name

    def __repr__(self):
        return self.name

    def _op(self, fmt, *xs):
        out = self.em.fresh()
        self.em.line(f"{out.name} = " + fmt.format(*map(self.em.lit, xs)))
        return out

    def __add__(s, o): return s._op("{} + {}", s, o)
    def __radd__(s, o): return s._op("{} + {}", o, s)
    def __sub__(s, o): return s._op("{} - {}", s, o)
    def __rsub__(s, o): return s._op("{} - {}", o, s)
    def __mul__(s, o): return s._op("{} * {}", s, o)
    def __rmul__(s, o): return s._op("{} * {}", o, s)
    def __truediv__(s, o): return s._op("{} / {}", s, o)
    def __rtruediv__(s, o): return s._op("{} / {}", o, s)
    def __neg__(s): return s._op("-{}", s)
    def __lt__(s, o): return s._op("{} < {}", s, o)
    def __le__(s, o): return s._op("{} <= {}", s, o)
    def __gt__(s, o): return s._op("{} > {}", s, o)
    def __ge__(s, o): return s._op("{} >= {}", s, o)

    def __bool__(self):
        raise TypeError(f"control flow on dynamic value {self.name} needs a 'specialize' impl")


# ---------- the specializer = Kirin's interpreter with one extra key ----------
@dataclass
class Specializer(interp.Interpreter):
    keys = ("specialize", "main")  # our impls first, otherwise the concrete ones
    em: Emitter = None


@scf.dialect.register(key="specialize")
class SpecializeScf(interp.MethodTable):
    @interp.impl(IfElse)
    def if_else(self, sp: Specializer, frame: interp.Frame, stmt: IfElse):
        cond = frame.get(stmt.cond)
        if not isinstance(cond, Dyn):  # static condition: only the taken branch survives
            body = stmt.then_body if cond else stmt.else_body
            return sp.frame_call_region(frame, stmt, body, cond)

        em = sp.em  # dynamic condition: specialize both branches, join with a residual `if`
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


# ---------- the projection: interpreter + program -> Python function ----------
def specialize(kernel: ir.Method, **static):
    em = Emitter()
    params = kernel.arg_names[1:]  # drop the self argument
    args = [static[p] if p in static else Dyn(em, p) for p in params]
    dyn_params = [p for p in params if p not in static]

    sp = Specializer(kernel.dialects)
    sp.em = em
    _, result = sp.run(kernel, *args)

    name = f"{kernel.sym_name}_spec"
    src = f"def {name}({', '.join(dyn_params)}):\n"
    src += "\n".join(em.lines) + "\n" if em.lines else ""
    src += f"    return {em.lit(result)}\n"

    ns = dict(em.env)
    exec(compile(src, f"<{name}>", "exec"), ns)
    fn = ns[name]
    fn.__source__ = src
    return fn
