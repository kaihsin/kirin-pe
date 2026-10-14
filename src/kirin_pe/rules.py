"""Built-in specialization rules for Kirin's own dialects (registered on import)."""
from __future__ import annotations

from kirin import interp
from kirin.dialects import scf

from .emitter import is_dyn
from .specializer import Specializer
from .tables import PrimitiveTable, rule


@scf.dialect.register(key="specialize")
class ScfRules(PrimitiveTable):

    @rule(scf.stmts.IfElse)
    def if_else(self, sp: Specializer, frame, stmt):
        cond = frame.get(stmt.cond)
        if not is_dyn(cond):
            return sp.run_concrete(frame, stmt)  # only the taken branch survives
        em = sp.em
        outs = tuple(em.fresh() for _ in stmt.results)
        for header, body in (("if {}:", stmt.then_body), ("else:", stmt.else_body)):
            em.line(header.format(cond.name))
            with em.indent():
                ys = sp.frame_call_region(frame, stmt, body, cond)
                if outs:
                    em.line(f"{', '.join(o.name for o in outs)} = "
                            f"{', '.join(em.lit(y) for y in ys)}")
                else:
                    em.line("pass")
        return outs

    @rule(scf.stmts.For)
    def for_loop(self, sp: Specializer, frame, stmt):
        it = frame.get(stmt.iterable)
        if not is_dyn(it):
            return sp.run_concrete(frame, stmt)  # static iterable: unrolled
        em = sp.em
        init = frame.get_values(stmt.initializers)
        # Loop state the body passes through unchanged stays as-is (possibly static);
        # everything else is generalized to Dyn so one residual body fits every iteration.
        block = stmt.body.blocks[0]
        yielded = block.last_stmt.args
        inits, bargs = list(stmt.initializers), list(block.args[1:])
        invariant = [True] * len(inits)  # optimistic, then drop slots that change
        changed = True
        while changed:
            changed = False
            for i, y in enumerate(yielded):
                same = y is inits[i] or any(
                    y is bargs[j] and invariant[j] and inits[j] is inits[i]
                    for j in range(len(inits)))
                if invariant[i] and not same:
                    invariant[i], changed = False, True
        carried = tuple(v if inv else em.fresh() for v, inv in zip(init, invariant))
        moving = [i for i, inv in enumerate(invariant) if not inv]

        def assign(vals):
            if moving:
                em.line(f"{', '.join(carried[i].name for i in moving)} = "
                        f"{', '.join(em.lit(vals[i]) for i in moving)}")

        assign(init)
        iv = em.fresh()
        em.line(f"for {iv.name} in {it.name}:")
        with em.indent():
            mark = len(em.lines)
            ys = sp.frame_call_region(frame, stmt, stmt.body, iv, *carried)
            if isinstance(ys, interp.ReturnValue):
                raise NotImplementedError("return inside a dynamic loop")
            assign(ys)
            if len(em.lines) == mark:
                em.line("pass")
        return carried
