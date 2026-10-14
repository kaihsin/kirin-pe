from kirin.prelude import structural_no_opt
from kirin_futamura import specialize

@structural_no_opt
def kernel(x: float, n: int, flip: bool):
    acc = x
    for i in range(n):
        acc = acc * 2.0 + i
    if flip:
        acc = -acc
    if acc > 10.0:
        acc = acc - 10.0
    return acc

for static in [dict(n=3, flip=True), dict(n=2), dict(x=1.5, n=3, flip=True)]:
    f = specialize(kernel, **static)
    print(f"--- static = {static}\n{f.__source__}")

f = specialize(kernel, n=3, flip=True)
g = specialize(kernel, n=2)
for x in [-5.0, 0.0, 1.5, 3.0]:
    assert f(x) == kernel(x, 3, True)
    for fl in (True, False):
        assert g(x, fl) == kernel(x, 2, fl)
print("all residual functions match the interpreter")
