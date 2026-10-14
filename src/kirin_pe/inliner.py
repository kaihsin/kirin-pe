"""Source-level fallback: paste an impl's own Python body into the residual."""
from __future__ import annotations

import ast
import builtins
import copy
import inspect
import textwrap

from .emitter import is_lit, is_dyn


class Unsupported(Exception):
    """The impl uses something the inliner can't express (interp, regions, ...)."""


_AST_CACHE: dict = {}


def impl_ast(fn):
    """Parsed FunctionDef of an impl and its four parameter names."""
    if fn not in _AST_CACHE:
        try:
            src = textwrap.dedent(inspect.getsource(fn))
        except (OSError, TypeError) as e:
            raise Unsupported(f"no source for {fn}") from e
        fdef = ast.parse(src).body[0]
        if not isinstance(fdef, ast.FunctionDef) or len(fdef.args.args) != 4:
            raise Unsupported("unexpected impl signature")
        _AST_CACHE[fn] = (fdef, [a.arg for a in fdef.args.args])
    return _AST_CACHE[fn]


def _const(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
        return ast.UnaryOp(ast.USub(), ast.Constant(-v))  # keeps (-2.0) ** x right
    return ast.Constant(v)


def _const_value(n):
    """Python value of a literal node, or raise."""
    if isinstance(n, ast.Constant) and is_lit(n.value):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
        return -n.operand.value
    raise ValueError


class _Fold(ast.NodeTransformer):
    """Tidy after substitution: (a, b)[0] -> a, f(*(a, b)) -> f(a, b), 1.0 + 2.0 -> 3.0."""

    def visit_Subscript(self, n):
        self.generic_visit(n)
        if isinstance(n.value, ast.Tuple) and isinstance(n.slice, ast.Constant) \
                and isinstance(n.slice.value, int) and -len(n.value.elts) <= n.slice.value < len(n.value.elts):
            return n.value.elts[n.slice.value]
        return n

    def visit_Call(self, n):
        self.generic_visit(n)
        args = []
        for a in n.args:
            if isinstance(a, ast.Starred) and isinstance(a.value, ast.Tuple):
                args.extend(a.value.elts)
            else:
                args.append(a)
        n.args = args
        return n

    def _fold(self, n):
        self.generic_visit(n)
        try:
            for child in ast.iter_child_nodes(n):
                if isinstance(child, ast.expr):
                    _const_value(child)
            v = eval(compile(ast.Expression(ast.fix_missing_locations(n)), "<fold>", "eval"), {})
        except Exception:
            return n
        return _const(v) if is_lit(v) else n

    visit_BinOp = visit_UnaryOp = visit_Compare = visit_BoolOp = _fold

    def visit_IfExp(self, n):
        self.generic_visit(n)
        try:
            return n.body if _const_value(n.test) else n.orelse
        except ValueError:
            return n


class Inliner:
    """Turn one impl call into residual Python lines.

    `frame.get(stmt.x)` becomes the residual value of that SSA argument,
    expressions over `stmt` / `self` are evaluated now and lifted, module
    globals the impl uses are lifted, and `return (...)` becomes the results.
    Any other use of `frame` or `interp` raises Unsupported.
    """

    def __init__(self, sp, frame, node, how):
        self.sp, self.em, self.frame, self.node = sp, sp.em, frame, node
        self.fdef, (p_self, p_interp, p_frame, p_stmt) = impl_ast(how.method)
        self.p_frame, self.p_interp = p_frame, p_interp
        self.static_env = {p_self: how.parent, p_stmt: node}
        self.glob = how.method.__globals__
        self.subst: dict[str, ast.expr] = {}  # impl local -> residual expression
        self.values: dict[str, object] = {}   # residual name -> the value it denotes
        self.helper_locals: set[str] | None = None  # set only in helper-function mode
        self.params: dict[str, str] = {}             # helper mode: Dyn name -> parameter

    # ---- values <-> AST atoms
    def atom(self, v):
        if is_dyn(v):
            self.values[v.name] = v
            if self.helper_locals is not None:  # inside a helper, Dyns arrive as parameters
                return ast.Name(self.params.setdefault(v.name, f"_p{len(self.params)}"))
            return ast.Name(v.name)
        if is_lit(v):
            return _const(v)
        name = self.em.lift(v, "_k")
        self.values[name] = v
        return ast.Name(name)

    def value_of(self, e):
        """Python-side value for a residual expression (emitting it if needed)."""
        try:
            return _const_value(e)
        except ValueError:
            pass
        if isinstance(e, ast.Name) and e.id in self.values:
            return self.values[e.id]
        out = self.em.fresh()
        self.em.line(f"{out.name} = {ast.unparse(e)}")
        return out

    # ---- expressions
    def _names(self, e):
        return {n.id for n in ast.walk(e) if isinstance(n, ast.Name)}

    def _static_eval(self, e):
        code = compile(ast.Expression(ast.fix_missing_locations(e)), "<impl>", "eval")
        return eval(code, self.glob, dict(self.static_env))

    def expr(self, e):
        e = self._expr(e)
        return _Fold().visit(ast.fix_missing_locations(e))

    def _expr(self, e):
        # frame.get(<static>) / frame.get_values(<static>)
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) \
                and isinstance(e.func.value, ast.Name) and e.func.value.id == self.p_frame \
                and e.func.attr in ("get", "get_values") and len(e.args) == 1 and not e.keywords:
            key = self._static_eval(e.args[0])
            if e.func.attr == "get":
                return self.atom(self.frame.get(key))
            return ast.Tuple([self.atom(v) for v in self.frame.get_values(key)], ast.Load())
        names = self._names(e)
        if {self.p_frame, self.p_interp} & names:
            if isinstance(e, ast.Name):
                raise Unsupported(f"impl uses `{e.id}` directly")
        elif names & set(self.static_env) and not names & set(self.subst) \
                and not names & (self.helper_locals or set()):
            return self.atom(self._static_eval(e))  # e.g. stmt.elem_type
        if isinstance(e, ast.Name):
            if self.helper_locals is not None and e.id in self.helper_locals:
                return copy.copy(e)
            if e.id in self.subst:
                return copy.deepcopy(self.subst[e.id])
            if e.id in self.glob:
                origin = (self.glob.get("__name__"), e.id)
                return ast.Name(self.em.lift(self.glob[e.id], e.id, origin))
            if hasattr(builtins, e.id):
                return e
            raise Unsupported(f"unknown name {e.id}")
        if isinstance(e, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                          ast.GeneratorExp, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            raise Unsupported(type(e).__name__)
        e = copy.copy(e)
        for field_, old in ast.iter_fields(e):
            if isinstance(old, ast.expr):
                setattr(e, field_, self._expr(old))
            elif isinstance(old, list):
                setattr(e, field_, [self._expr(x) if isinstance(x, ast.expr) else
                                    self._keyword(x) if isinstance(x, ast.keyword) else x
                                    for x in old])
        return e

    def _keyword(self, k):
        k = copy.copy(k)
        k.value = self._expr(k.value)
        return k

    # ---- statements (straight-line bodies ending in one `return`)
    @staticmethod
    def _copyable(e):
        if isinstance(e, ast.Tuple):
            return all(map(Inliner._copyable, e.elts))
        return isinstance(e, (ast.Name, ast.Constant)) or (
            isinstance(e, ast.UnaryOp) and isinstance(e.operand, ast.Constant))

    def bind(self, name, e):
        if self._copyable(e):  # atoms and tuples of atoms are substituted, not emitted
            self.subst[name] = e
        else:
            out = self.em.fresh()
            self.em.line(f"{out.name} = {ast.unparse(e)}")
            self.values[out.name] = out
            self.subst[name] = ast.Name(out.name)

    def body(self):
        body = self.fdef.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]  # docstring
        return list(body)

    def run(self):
        mark = len(self.em.lines)
        try:
            return self._block(self.body(), None)  # inline, pruning static branches
        except _NeedHelper:
            del self.em.lines[mark:]
            self.subst, self.values = {}, {}
            return self._helper()                  # compile the impl into a helper

    # ---- structured inlining: straight-line code, if/else, static for-loops
    def _block(self, stmts, target):
        """Inline `stmts`; `target` is None until a dynamic branch splits the paths."""
        for i, s in enumerate(stmts):
            rest = stmts[i + 1:]
            if isinstance(s, ast.Return):
                return self._ret(s, target)
            if isinstance(s, ast.If):
                test = self.expr(s.test)
                truth = self._static_truth(test)
                if truth is not None:  # known now: only the taken branch survives
                    return self._block((s.body if truth else s.orelse) + rest, target)
                if target is None:     # both paths assign the same result variables
                    target = tuple(self.em.fresh() for _ in self.node.results)
                saved = dict(self.subst)
                self.em.line(f"if {ast.unparse(test)}:")
                with self.em.indent():
                    self._block(s.body + rest, target)
                self.subst = dict(saved)
                self.em.line("else:")
                with self.em.indent():
                    self._block(s.orelse + rest, target)
                return target
            if isinstance(s, ast.For):
                items = self._static_iter(s.iter)
                if items is None or s.orelse or self._has_jump(s.body):
                    raise _NeedHelper  # dynamic loop, break/continue/return inside
                unrolled = []
                for item in items:
                    unrolled.append(ast.Assign(targets=[s.target], value=self._quote(item)))
                    unrolled.extend(s.body)
                return self._block(unrolled + rest, target)
            self._simple(s)
        raise Unsupported("impl falls off the end without returning")

    def _simple(self, s):
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            t, v = s.targets[0], self.expr(s.value)
            if isinstance(t, ast.Name):
                self.bind(t.id, v)
            elif isinstance(t, ast.Tuple) and all(isinstance(x, ast.Name) for x in t.elts):
                if isinstance(v, ast.Tuple) and len(v.elts) == len(t.elts):
                    for x, ve in zip(t.elts, v.elts):
                        self.bind(x.id, ve)
                else:
                    outs = [self.em.fresh() for _ in t.elts]
                    self.em.line(f"{', '.join(o.name for o in outs)}, = {ast.unparse(v)}")
                    for x, o in zip(t.elts, outs):
                        self.values[o.name] = o
                        self.subst[x.id] = ast.Name(o.name)
            else:
                raise _NeedHelper  # obj.attr = ..., x[i] = ...
        elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
            self.bind(s.target.id, self.expr(ast.BinOp(ast.Name(s.target.id), s.op, s.value)))
        elif isinstance(s, ast.Expr):
            self.em.line(ast.unparse(self.expr(s.value)))
        elif isinstance(s, ast.Pass):
            pass
        else:
            raise _NeedHelper  # while, try, with, nested def, ...

    def _ret(self, s, target):
        n = len(self.node.results)
        if s.value is None:
            raise Unsupported("bare return")
        r = self.expr(s.value)
        elts = r.elts if isinstance(r, ast.Tuple) and len(r.elts) == n else None
        if target is None:
            if elts is not None:
                return tuple(self.value_of(x) for x in elts)
            target = tuple(self.em.fresh() for _ in range(n))
        if not target:
            self.em.line(ast.unparse(r))
        elif elts is not None:
            self.em.line(f"{', '.join(o.name for o in target)} = "
                         f"{', '.join(ast.unparse(x) for x in elts)}")
        else:
            self.em.line(f"{', '.join(o.name for o in target)}, = {ast.unparse(r)}")
        return target

    def _static_truth(self, test):
        try:
            return bool(_const_value(test))
        except ValueError:
            pass
        if isinstance(test, ast.Name) and test.id in self.values and not is_dyn(self.values[test.id]):
            return bool(self.values[test.id])
        return None

    _ITER_BUILTINS = {"range", "enumerate", "zip", "reversed", "tuple", "list"}

    def _static_iter(self, e):
        """The items of a loop's iterable if they are known now, else None."""
        e = self.expr(e)
        def val(x):
            try:
                return _const_value(x)
            except ValueError:
                if isinstance(x, ast.Name) and x.id in self.values and not is_dyn(self.values[x.id]):
                    return self.values[x.id]
                if isinstance(x, ast.Tuple):
                    return tuple(val(y) for y in x.elts)
                if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) \
                        and x.func.id in self._ITER_BUILTINS and not x.keywords:
                    return getattr(builtins, x.func.id)(*[val(a) for a in x.args])
                raise
        try:
            items = list(val(e))
        except Exception:
            return None
        return None if any(map(is_dyn, _flatten(items))) else items

    def _quote(self, v):
        if isinstance(v, tuple):
            return ast.Tuple([self._quote(x) for x in v], ast.Load())
        return self.atom(v)

    @staticmethod
    def _has_jump(stmts):
        return any(isinstance(n, (ast.Break, ast.Continue, ast.Return))
                   for st in stmts for n in ast.walk(st))

    # ---- helper-function mode: any Python control flow, compiled once
    def _helper(self):
        body = self.body()
        self.helper_locals = {n.id for st in body for n in ast.walk(st)
                              if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        self.helper_locals |= {h.name for st in body for h in ast.walk(st)
                               if isinstance(h, ast.ExceptHandler) and h.name}
        new_body = [_HelperXform(self).visit(copy.deepcopy(st)) for st in body]
        fname = self.em.unique(f"{self.node.name}_inl")
        self.em.reserved.add(fname)
        params = list(self.params.items())  # [(dyn name, param name)]
        func = ast.FunctionDef(
            name=fname, decorator_list=[], returns=None, type_params=[],
            args=ast.arguments(posonlyargs=[], args=[ast.arg(p) for _, p in params],
                               kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=new_body)
        self.em.helpers.append(ast.unparse(ast.fix_missing_locations(func)))
        call = f"{fname}({', '.join(d for d, _ in params)})"
        outs = tuple(self.em.fresh() for _ in self.node.results)
        self.em.line(f"{', '.join(o.name for o in outs)}, = {call}" if outs else call)
        return outs


def _flatten(xs):
    for x in xs:
        if isinstance(x, (tuple, list)):
            yield from _flatten(x)
        else:
            yield x


class _NeedHelper(Exception):
    """Structured inlining can't express this impl; compile it as a helper instead."""


class _HelperXform(ast.NodeTransformer):
    """Rewrite every expression of an impl body for use inside a helper function."""

    def __init__(self, inl):
        self.inl = inl

    def visit(self, node):
        if not isinstance(node, ast.expr):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                 ast.Global, ast.Nonlocal)):
                raise Unsupported(type(node).__name__)
            return self.generic_visit(node)
        ctx = getattr(node, "ctx", None)
        if isinstance(ctx, (ast.Store, ast.Del)):
            if isinstance(node, ast.Name):
                return node
            if isinstance(node, (ast.Tuple, ast.List)):
                node.elts = [self.visit(e) for e in node.elts]
                return node
            if isinstance(node, ast.Starred):
                node.value = self.visit(node.value)
                return node
            if isinstance(node, ast.Attribute):
                node.value = self.inl.expr(node.value)
                return node
            if isinstance(node, ast.Subscript):
                node.value, node.slice = self.inl.expr(node.value), self.inl.expr(node.slice)
                return node
        return self.inl.expr(node)
