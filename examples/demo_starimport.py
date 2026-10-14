from kirin.prelude import structural_no_opt
import kirin_pe as pe
import tp_impls  # registers the impls
from tp_dialect import d, k_norm, k_phase

@structural_no_opt.add(d)
def kern(x: float, c: float):
    return k_norm(x) + k_phase(x) + k_norm(c)

f = pe.specialize(kern, c=-2.0)
print(f.__source__)
print("residual globals:", sorted(k for k in f.__globals__ if not k.startswith("__")))
for x in [-3.0, 0.5, 2.0]:
    assert f(x) == kern(x, -2.0)
print("matches the interpreter")
