import json, subprocess, sys
import kirin_pe as pe


def fresh(code):
    """Run `code` in a brand-new Python process and return its JSON output."""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout)


# 1. star-imported third-party functions -----------------------------------
import demo_starimport as ds
f = pe.specialize(ds.kern, c=-2.0)
print(pe.export(f, "out_starimport.py"))
got = fresh("import runpy, json; m = runpy.run_path('out_starimport.py');"
            "print(json.dumps([m['kern_spec'](x) for x in (-3.0, 0.5, 2.0)]))")
assert got == [ds.kern(x, -2.0) for x in (-3.0, 0.5, 2.0)]
print("1. star-import residual: same results in a fresh process\n")

# 2. mutable module state (LOG) and a static run-time object (Tape) --------
import demo_plain as dp
g = pe.specialize(dp.kernel, n=2, lo=-1.0, hi=2.0)
try:
    pe.export(g, "out_plain.py")
except pe.ExportError as e:
    print(f"2a. default refuses:\n{e}\n")

pe.export(g, "out_plain.py", state=pe.ExportState.IMPORT)
got = fresh("import runpy, json, demo_plain as dp;"
            "m = runpy.run_path('out_plain.py'); t = dp.Tape();"
            "r = m['kernel_spec'](t, 0.4, 5); print(json.dumps([r, t.ops, dp.LOG]))")
r, ops, log = dp.run_interp(0.4, 5)
assert got == [r, [list(o) for o in ops], log]
print("2b. ExportState.IMPORT: results, tape ops and LOG match (LOG is the new process's own)\n")

shared = dp.Tape(); shared.rx(0.125)
h = pe.specialize(dp.kernel, tape=shared, n=2, lo=-1.0, hi=2.0)
src = pe.export(h, "out_static_tape.py", state=pe.ExportState.IMPORT)
print("\n".join(l for l in src.splitlines() if "_DATA" in l and "loads" not in l))
got = fresh("import runpy, json; m = runpy.run_path('out_static_tape.py');"
            "r = m['kernel_spec'](0.4, 3); print(json.dumps([r, next(iter(m['_DATA'].values())).ops]))")
print(f"2c. static Tape pickled: the fresh process starts from its snapshot "
      f"({len(shared.ops)} op) and adds 3 -> {len(got[1])} ops\n")

# 3. an impl with if/else around a library call: compiled, exportable -------
import branchy
k = pe.specialize(branchy.kern)
print(pe.export(k, "out_branchy.py"))
got = fresh("import runpy, json; m = runpy.run_path('out_branchy.py');"
            "print(json.dumps([m['kern_spec'](x) for x in (-3.0, 50.0, 500.0)]))")
assert got == [branchy.kern(x) for x in (-3.0, 50.0, 500.0)]
print("3. branchy residual: same results in a fresh process\n")

# 4. an impl without readable source still falls back to Kirin -> refused ---
import nosource
k = pe.specialize(nosource.kern)
print("residual uses:", [n for n in k.__globals__ if n.endswith("_impl")])
try:
    pe.export(k, "out_nosource.py")
except pe.ExportError as e:
    print(f"4. refused:\n{e}")
