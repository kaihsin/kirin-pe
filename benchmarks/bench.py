"""Benchmark: Kirin's interpreter vs the residual from kirin_pe.specialize.

    uv run python benchmarks/bench.py            # all cases -> benchmarks/results/
    uv run python benchmarks/bench.py --case plain   # one case, JSON on stdout

Each case runs in its own process: some example dialects register a "specialize"
table on Kirin's global math dialect, which can only happen once per process.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import math
import pathlib
import platform
import subprocess
import sys
import time
import timeit

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "examples"))

KS = (0, 10, 100)  # trip counts of each kernel's dynamic loop


def per_call(fn, budget=0.2, repeat=5):
    """Best-of-`repeat` seconds per call, each repeat running for about `budget` seconds."""
    t = timeit.Timer(fn)
    n, _ = t.autorange()
    n = max(1, int(n * budget / 0.2))
    return min(t.repeat(repeat=repeat, number=n)) / n


def specialize_time(kernel, **static):
    import kirin_pe as pe

    best = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        f = pe.specialize(kernel, **static)
        best = min(best, time.perf_counter() - t0)
    return f, best


def measure(config, f, spec_s, interp, residual, hand=None):
    assert residual() == interp(), f"{config}: residual disagrees with the interpreter"
    row = dict(config=config, specialize_ms=spec_s * 1e3,
               interp_us=per_call(interp) * 1e6, residual_us=per_call(residual) * 1e6)
    if hand is not None:
        assert hand() == residual()
        row["hand_us"] = per_call(hand) * 1e6
    return row


# ---------------------------------------------------------------- the cases
def case_builtin():
    """Kirin's own dialects only (structural_no_opt): unrolled loop, residual loop and if."""
    from kirin.dialects import math as kmath
    from kirin.prelude import structural_no_opt

    @structural_no_opt
    def kernel(x: float, n: int, k: int):
        acc = x
        for i in range(n):
            acc = acc * 2.0 + kmath.sin(acc)
        total = 0.0
        for j in range(k):
            total = total + acc
        if acc > 10.0:
            acc = acc - 10.0
        return acc + total

    def hand(x, k):  # what you would write by hand for n=2
        acc = x * 2.0 + math.sin(x)
        acc = acc * 2.0 + math.sin(acc)
        total = 0.0
        for _ in range(k):
            total = total + acc
        if acc > 10.0:
            acc = acc - 10.0
        return acc + total

    f, s = specialize_time(kernel, n=2)
    return [measure(f"n=2, k={k}", f, s, lambda: kernel(0.3, 2, k), lambda: f(0.3, k),
                    lambda: hand(0.3, k)) for k in KS]


def _tape_case(mod):
    f, s = specialize_time(mod.kernel, n=2, lo=-1.0, hi=2.0)
    return [measure(f"n=2, k={k}", f, s, lambda: mod.run_interp(0.4, k),
                    lambda: mod.run_residual(f, 0.4, k)) for k in KS]


def case_plain():
    """Plain impls, no kirin_pe API (examples/demo_plain.py)."""
    import demo_plain
    return _tape_case(demo_plain)


def case_values():
    """Impls written against the value API (examples/demo_values.py)."""
    import demo_values
    return _tape_case(demo_values)


def case_primitives():
    """Statement-level pe.primitive registrations (examples/demo_pe.py)."""
    import demo_pe

    f, s = specialize_time(demo_pe.kernel, n=2, lo=-1.0, hi=2.0)
    return [measure(f"n=2, k={k}", f, s, lambda: demo_pe.kernel(0.4, 2, k, -1.0, 2.0),
                    lambda: f(0.4, k)) for k in KS]


def case_impl_control():
    """Impls with if/elif/else, for, while and effects (examples/ctl.py)."""
    from kirin.prelude import structural_no_opt

    import ctl
    from ctl import horner, newton_sqrt, piece, report, safe_norm

    @structural_no_opt.add(ctl.d)
    def kern(x: float, mode: int, n: int, verbose: int):
        a = safe_norm(x)
        b = piece(a, mode)
        c = horner(b, n)
        d = newton_sqrt(c)
        return report(d - 2.0, verbose)

    def run(fn, *args):
        ctl.LOG.clear()
        return fn(*args), list(ctl.LOG)

    rows = []
    full = dict(x=0.3, mode=1, n=3, verbose=1)
    for label, static in [("mode, n, verbose static", dict(mode=1, n=3, verbose=1)),
                          ("all dynamic", {})]:
        f, s = specialize_time(kern, **static)
        dyn = [v for p, v in full.items() if p not in static]
        rows.append(measure(label, f, s, lambda: run(kern, *full.values()),
                            lambda f=f, dyn=dyn: run(f, *dyn)))
    return rows


CASES = {name[5:]: fn for name, fn in globals().items() if name.startswith("case_")}


# ---------------------------------------------------------------- reporting
def environment():
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return dict(date=datetime.date.today().isoformat(), python=platform.python_version(),
                kirin=importlib.metadata.version("kirin-toolchain"),
                platform=platform.platform(), cpu=cpu)


def markdown(env, results):
    out = ["# Benchmark results", "",
           f"{env['date']} · Python {env['python']} · kirin-toolchain {env['kirin']} · "
           f"{env['cpu']} · {env['platform']}", "",
           "Times are best-of-5 per call. *specialize* is the one-off cost of "
           "`kirin_pe.specialize`. *speedup* is interpreter / residual. *hand-written* is "
           "the same computation written directly in Python.", ""]
    for name, rows in results.items():
        has_hand = any("hand_us" in r for r in rows)
        out += [f"## {name}", "", CASES[name].__doc__.strip(), ""]
        head = ["config", "specialize (ms)", "interpreter (µs)", "residual (µs)", "speedup"]
        out += ["| " + " | ".join(head + (["hand-written (µs)"] if has_hand else [])) + " |",
                "|" + "---|" * (len(head) + has_hand)]
        for r in rows:
            cells = [r["config"], f"{r['specialize_ms']:.1f}", f"{r['interp_us']:,.0f}",
                     f"{r['residual_us']:.2f}", f"{r['interp_us'] / r['residual_us']:,.0f}×"]
            if has_hand:
                cells.append(f"{r['hand_us']:.2f}")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "results")
    args = ap.parse_args()
    if args.case:
        print(json.dumps(CASES[args.case]()))
        return

    results = {}
    for name in CASES:
        print(f"running {name} ...", file=sys.stderr)
        r = subprocess.run([sys.executable, __file__, "--case", name],
                           capture_output=True, text=True, check=True)
        results[name] = json.loads(r.stdout)
    env = environment()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latest.json").write_text(json.dumps(dict(env=env, results=results), indent=2) + "\n")
    (args.out / "latest.md").write_text(markdown(env, results))
    print(markdown(env, results))


if __name__ == "__main__":
    main()
