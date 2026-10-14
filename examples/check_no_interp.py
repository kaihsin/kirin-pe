import demo_plain as d
import kirin_pe as pe
from kirin import interp

f = pe.specialize(d.kernel, n=2, lo=-1.0, hi=2.0)
print("residual globals:", sorted(k for k in f.__globals__ if not k.startswith("__")))

expected = d.run_interp(0.4, 5)          # Kirin interpreter, for reference

calls = []
orig = interp.InterpreterABC.frame_eval
def spy(self, frame, node):
    calls.append(node.name)
    return orig(self, frame, node)
interp.InterpreterABC.frame_eval = spy   # count every Kirin statement evaluation

got = d.run_residual(f, 0.4, 5)
print("Kirin statement evaluations while running the residual:", len(calls))
assert got == expected
