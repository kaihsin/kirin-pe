# First Futamura projection on Kirin

Code from a walkthrough of building a partial evaluator on top of
[Kirin](https://github.com/QuEraComputing/kirin)'s interpreter: Kirin's own
method tables + a kernel + its static inputs produce a plain Python function of
the remaining inputs, with no interpreter left at run time.

Tested with `kirin-toolchain==0.22.20` on Python 3.10, 3.12 and 3.13. `kirin_pe`
uses a few Kirin internals (`Signature`, `registry.interpreter`), so the Kirin
version is pinned to `~=0.22.20`.

## Layout

```
src/kirin_pe/      the framework (installable package)
examples/          walkthrough examples and their helper modules
examples/steps/    the step-by-step drafts from the discussion
tests/             pytest suite; tests/testdialects/ holds the dialects it uses
benchmarks/        interpreter vs residual timings, see benchmarks/README.md
```

## Setup

```bash
uv sync                 # installs kirin_pe (editable) + dev deps (pytest, numpy)
uv run pytest           # unit tests + a smoke run of every example
```

Or with pip: `pip install -e . pytest numpy`.

Run an example from its own folder, since examples import their helper modules
by name: `cd examples && uv run python demo_pe.py`. `demo_export.py` writes
`out_*.py` files into the current directory.

## The framework: `kirin_pe`

```python
import kirin_pe as pe
f = pe.specialize(kernel, n=3, lo=-1.0)   # Python function of the other args
print(f.__source__)
pe.export(f, "out.py", state="import")    # standalone module, checked in a fresh process
```

How a statement is turned into residual code, in order:

1. **Tracing.** The specializer *is* Kirin's interpreter (`keys=("specialize", "main")`).
   Pure statements run their normal impl with `Dyn` placeholders for unknown
   inputs; operations on a `Dyn` write residual code, everything else is computed
   now. Only impls that are known to be `Dyn`-safe are traced (`safety.trace_safe`).
2. **Source inlining.** Otherwise the impl's own Python source is rewritten into the
   residual (`inliner.Inliner`): `frame.get(stmt.x)` becomes the residual value, static
   `if` branches are pruned, dynamic ones become residual `if`/`else`, static `for`
   loops are unrolled, and anything else (`while`, `try`, dynamic loops) becomes a
   helper function. Impure statements always take this path, so effects run only
   at run time.
3. **Thunk.** Impls without readable source fall back to a call into Kirin's
   interpreter (and `export` refuses them).

Control-flow statements in the IR (`scf.IfElse`, `scf.For`) use built-in rules.
Optional registrations, all under `@dialect.register(key="specialize")` or on values:
`pe.staged`, `pe.where`, `pe.min`, `pe.max`, `pe.dynamic`, `pe.primitive`, `pe.rule`.

Import everything from `kirin_pe` itself. The submodules are:

| Module | Contents |
|---|---|
| `emitter.py` | `Emitter` (residual code buffer), `Dyn` (run-time value placeholder) |
| `values.py` | Value-level API: `staged`, `where`, `min`, `max`, `dynamic` |
| `tables.py` | Statement-level registration: `PrimitiveTable`, `primitive`, `rule` |
| `inliner.py` | Source inlining of impl bodies (step 2) |
| `safety.py` | Which impls may be traced with `Dyn` inputs (step 1) |
| `specializer.py` | `Specializer` (the interpreter) and `specialize` |
| `rules.py` | Built-in rules for `scf.IfElse` / `scf.For` |
| `exporter.py` | `export`, `ExportError` |

## Examples

Paths are relative to `examples/`.

| File | Shows |
|---|---|
| `steps/kirin_futamura.py`, `steps/demo.py` | First version: hand-written `Dyn` dunders, `scf.IfElse` rule |
| `steps/kirin_futamura_generic.py`, `steps/demo_generic.py` | One emission rule; dunders generated from `operator`; generic thunk fallback |
| `steps/kirin_futamura_native.py`, `steps/demo_native.py` | Operators printed as native Python syntax |
| `demo_regress.py` | The original kernel on the final framework |
| `demo_pe.py` | Statement-level `PrimitiveTable` registration, effects |
| `demo_values.py` | Value-level API: `staged`, `where`, NumPy ufuncs, `@dynamic` objects |
| `demo_plain.py` | Plain impls, no `kirin_pe` API in the dialect |
| `check_no_interp.py` | Counts Kirin evaluations while the residual runs (zero) |
| `demo_newstmt.py` | New statements with no specialization code at all |
| `demo_thirdparty.py` + `thirdparty.py` | Unknown library code is never fed a `Dyn` |
| `demo_starimport.py` + `tp_dialect.py`, `tp_impls.py` | `from thirdparty import *` in impls |
| `demo_impl_control.py` + `ctl.py` | `if`/`elif`/`else`, `for`, `while`, effects in branches inside impls |
| `demo_export.py` + `branchy.py`, `nosource.py` | `export`: imports, pickled statics, mutable state, refusals |
