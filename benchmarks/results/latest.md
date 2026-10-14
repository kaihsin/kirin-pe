# Benchmark results

2026-10-14 · Python 3.13.0 · kirin-toolchain 0.22.20 · Intel(R) Core(TM) i7-14700KF · Linux-6.8.0-138-generic-x86_64-with-glibc2.35

Times are best-of-5 per call. *specialize* is the one-off cost of `kirin_pe.specialize`. *speedup* is interpreter / residual. *hand-written* is the same computation written directly in Python.

## builtin

Kirin's own dialects only (structural_no_opt): unrolled loop, residual loop and if.

| config | specialize (ms) | interpreter (µs) | residual (µs) | speedup | hand-written (µs) |
|---|---|---|---|---|---|
| n=2, k=0 | 0.7 | 91 | 2.20 | 41× | 0.11 |
| n=2, k=10 | 0.7 | 185 | 2.32 | 80× | 0.19 |
| n=2, k=100 | 0.7 | 1,013 | 3.27 | 310× | 0.86 |

## plain

Plain impls, no kirin_pe API (examples/demo_plain.py).

| config | specialize (ms) | interpreter (µs) | residual (µs) | speedup |
|---|---|---|---|---|
| n=2, k=0 | 1.3 | 89 | 2.68 | 33× |
| n=2, k=10 | 1.3 | 335 | 4.10 | 82× |
| n=2, k=100 | 1.3 | 2,563 | 13.62 | 188× |

## values

Impls written against the value API (examples/demo_values.py).

| config | specialize (ms) | interpreter (µs) | residual (µs) | speedup |
|---|---|---|---|---|
| n=2, k=0 | 1.0 | 100 | 3.89 | 26× |
| n=2, k=10 | 1.0 | 394 | 5.88 | 67× |
| n=2, k=100 | 1.0 | 2,975 | 19.87 | 150× |

## primitives

Statement-level pe.primitive registrations (examples/demo_pe.py).

| config | specialize (ms) | interpreter (µs) | residual (µs) | speedup |
|---|---|---|---|---|
| n=2, k=0 | 0.5 | 74 | 2.28 | 32× |
| n=2, k=10 | 0.5 | 246 | 2.92 | 84× |
| n=2, k=100 | 0.5 | 1,691 | 7.24 | 234× |

## impl_control

Impls with if/elif/else, for, while and effects (examples/ctl.py).

| config | specialize (ms) | interpreter (µs) | residual (µs) | speedup |
|---|---|---|---|---|
| mode, n, verbose static | 1.4 | 30 | 0.70 | 43× |
| all dynamic | 1.9 | 30 | 0.81 | 37× |
