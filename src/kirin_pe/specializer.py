"""The specializer (Kirin's interpreter, "specialize" impls first) and the projection."""
from __future__ import annotations

from dataclasses import dataclass, field

from kirin import ir, interp
from kirin.interp.table import Signature

from .emitter import ACTIVE, DYN_CLASSES, Emitter, NeedsResidual, dyn_class, is_dyn
from .inliner import Inliner, Unsupported
from .safety import trace_safe


def _free_values(node: ir.Statement):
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


@dataclass
class Specializer(interp.Interpreter):
    keys = ("specialize", "main")
    em: Emitter = field(default_factory=Emitter, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        self.main_registry = self.dialects.registry.interpreter(keys=("main",))
        self._rt = interp.Interpreter(self.dialects).initialize()

    def run_concrete(self, frame, stmt):
        """Run the statement's normal "main" impl (values may still contain Dyn)."""
        sig = self.build_signature(frame, stmt)
        how = self.main_registry.get(sig) or self.main_registry[Signature(type(stmt))]
        return how(self, frame, stmt)

    def frame_eval(self, frame, node):
        mark = len(self.em.lines)
        if not node.has_trait(ir.Pure) and not node.regions \
                and not node.has_trait(ir.IsTerminator) and self._source_first(node):
            # Impure leaf: never run it now. Paste its body so it runs at run time.
            try:
                return Inliner(self, frame, node, self._lookup_main(node)).run()
            except Unsupported:
                del self.em.lines[mark:]  # e.g. it calls into interp: trace it instead
        leaf = not node.regions and not node.has_trait(ir.IsTerminator)
        if leaf and self._source_first(node) and any(map(is_dyn, frame.get_values(node.args))) \
                and not trace_safe(self._lookup_main(node).method):
            return self._residualize_source(frame, node)  # don't feed Dyn to unknown code
        try:
            return super().frame_eval(frame, node)
        except NeedsResidual:
            del self.em.lines[mark:]
            if not leaf:
                raise
            return self._residualize_source(frame, node)
        except Exception:
            # an impl choked on a Dyn in some other way (TypeError, AttributeError, ...)
            del self.em.lines[mark:]
            if not leaf or not any(map(is_dyn, frame.get_values(node.args))):
                raise
            return self._residualize_source(frame, node)

    def _source_first(self, node):
        """Impure statements with a registered "specialize" impl are left to it."""
        mine = self.registry.get(Signature(type(node), tuple(a.type for a in node.args))) \
            or self.registry.get(Signature(type(node)))
        return mine is None or mine.method is self._lookup_main(node).method

    def _lookup_main(self, node):
        sig = Signature(type(node), tuple(a.type for a in node.args))
        return self._rt.registry.get(sig) or self._rt.registry[Signature(type(node))]

    def _residualize_source(self, frame, node):
        """Fallback 1: paste the impl's own body into the residual, as Python."""
        mark, how = len(self.em.lines), self._lookup_main(node)
        try:
            return Inliner(self, frame, node, how).run()
        except Unsupported:
            del self.em.lines[mark:]
            return self._residualize_opaque(frame, node)

    def _residualize_opaque(self, frame, node):
        """Fallback 2: residual call to the statement's own impl, via a Kirin frame."""
        captured = {v: frame.get(v) for v in _free_values(node)}
        static = {k: v for k, v in captured.items() if not is_dyn(v)}
        dyn_keys = [k for k, v in captured.items() if is_dyn(v)]
        rt, n = self._rt, len(node.results)
        how = self._lookup_main(node)

        def thunk(*vals):
            f = interp.Frame(node)
            f.entries.update(static)
            f.set_values(dyn_keys, vals)
            res = how(rt, f, node)
            if not isinstance(res, tuple):
                raise RuntimeError(f"cannot residualize control transfer {node.name}")
            return res if n != 1 else res[0]

        thunk.__kirin_pe_thunk__ = node.name  # export refuses these: they need Kirin + IR
        return self.em.call(thunk, [captured[k] for k in dyn_keys], n,
                            hint=f"{node.name}_impl")


def specialize(kernel: ir.Method, **static):
    """interpreter + kernel + static inputs  ->  a Python function of the rest."""
    sp = Specializer(kernel.dialects)
    em = sp.em
    params = kernel.arg_names[1:]
    args = []
    for p, t in zip(params, kernel.arg_types):
        if p in static and type(static[p]) in DYN_CLASSES:  # never mutate early
            obj = static[p]
            args.append(DYN_CLASSES[type(obj)](em, em.lift(obj, f"_{p}")))
        elif p in static:
            args.append(static[p])
        else:
            args.append(dyn_class(getattr(t, "typ", None))(em, p))
    ACTIVE.append(em)
    try:
        _, result = sp.run(kernel, *args)
    finally:
        ACTIVE.pop()

    name = em.unique(f"{kernel.sym_name}_spec")
    src = "".join(h + "\n\n\n" for h in em.helpers)
    src += f"def {name}({', '.join(p for p in params if p not in static)}):\n"
    src += "".join(l + "\n" for l in em.lines)
    src += f"    return {em.lit(result)}\n"
    ns = dict(em.env)
    exec(compile(src, f"<{name}>", "exec"), ns)
    fn = ns[name]
    fn.__source__ = src
    fn.__kirin_pe__ = dict(kernel=kernel.sym_name, static=dict(static),
                           env=dict(em.env), origins=dict(em.origins))
    return fn
