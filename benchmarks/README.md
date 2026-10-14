# Benchmarks

How much faster is the residual from `kirin_pe.specialize` than running the
same kernel in Kirin's interpreter, and what does specializing cost?

```bash
uv sync
uv run python benchmarks/bench.py                 # all cases, ~1 min
uv run python benchmarks/bench.py --case plain    # one case, JSON on stdout
```

Results are written to [`results/latest.md`](results/latest.md) and
[`results/latest.json`](results/latest.json), which also record the date, Python and
Kirin versions, CPU and OS. The numbers in this folder come from one run on the
machine named there. Re-run the script to get numbers for your own machine.

## Cases

| Case | Kernel | Dynamic inputs |
|---|---|---|
| `builtin` | Kirin's own dialects only (`structural_no_opt`), plus a hand-written Python version | `x`, loop count `k` |
| `plain` | [examples/demo_plain.py](../examples/demo_plain.py): plain impls, effects, a run-time `Tape` | `tape`, `x`, `k` |
| `values` | [examples/demo_values.py](../examples/demo_values.py): impls against the value API (NumPy ufuncs, `@dynamic`) | `tape`, `x`, `k` |
| `primitives` | [examples/demo_pe.py](../examples/demo_pe.py): `pe.primitive` registrations | `x`, `k` |
| `impl_control` | [examples/ctl.py](../examples/ctl.py): impls with `if`/`elif`/`else`, `for`, `while` | `x` only, then everything |

`k` is swept over 0, 10 and 100 to show how per-call overhead and per-iteration cost
separate.

## Method

- Each case runs in its own process. `demo_pe` and `demo_values` each register a
  `"specialize"` table on Kirin's global `math` dialect, and Kirin allows only one.
- Before timing, each config checks that the residual returns the same result as
  the interpreter, including effect logs and tape contents where the kernel has them.
- Per-call times are the best of 5 repeats of a `timeit` loop sized to about 0.2 s.
  Specialization time is the best of 5 calls to `kirin_pe.specialize`.

## Observations (from `results/latest.md`)

- The residual is **26–43× faster** than the interpreter with no loop iterations and
  **150–310× faster** at `k=100`. The gap grows with `k` because the interpreter pays
  per statement on every iteration.
- `specialize` takes **0.5–2 ms**, which is paid back after 7–63 calls
  (specialization time divided by the time saved per call, at `k=0`).
- On `builtin`, the residual is still about 2 µs slower than the hand-written
  version, whatever `k` is. Almost all of that is one line: Kirin lowers
  `range(k)` to `IList(range(0, k, 1), elem=types.Int)`, which costs about 1.8 µs to
  build, and the residual keeps it. Residualizing a dynamic `IList` of a range
  as a plain `range` would close most of the gap.
