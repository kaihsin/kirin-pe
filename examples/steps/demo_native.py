from kirin.prelude import structural_no_opt
from kirin.dialects import math
from kirin_futamura_native import specialize

@structural_no_opt
def kernel(x: float, n: int, k: int):
    acc = x
    for i in range(n):              # static n  -> unrolled
        acc = acc * 2.0 + math.sin(acc)   # math.sin -> opaque call to its own impl
    total = 0.0
    for j in range(k):              # dynamic k -> whole loop becomes a thunk
        total = total + acc
    if acc > 10.0:                  # dynamic cond -> residual if
        acc = acc - 10.0
    return acc + total

for static in [dict(n=2, k=3), dict(n=2), dict(x=0.3, n=2, k=3)]:
    f = specialize(kernel, **static)
    print(f"--- static = {static}\n{f.__source__}")

f, g = specialize(kernel, n=2, k=3), specialize(kernel, n=2)
for x in [-5.0, 0.0, 0.3, 4.0]:
    assert abs(f(x) - kernel(x, 2, 3)) < 1e-12
    for k in (0, 1, 4):
        assert abs(g(x, k) - kernel(x, 2, k)) < 1e-12
print("all residual functions match the interpreter")

# negative-literal precedence check: 2.0 ** -x must not print as `-2.0 ** ...`
@structural_no_opt
def neg(x: float):
    return (-2.0) ** x + x ** -2.0
h = specialize(neg)
print(h.__source__)
for x in [1.0, 2.0, 3.0]:
    assert h(x) == neg(x)

# speed: native residual vs the Kirin interpreter
import timeit
f = specialize(kernel, n=2, k=3)
t_kirin = timeit.timeit(lambda: kernel(0.3, 2, 3), number=2000) / 2000
t_nat = timeit.timeit(lambda: f(0.3), number=2000) / 2000
print(f"kirin interpreter {t_kirin*1e6:.1f} us/call | residual {t_nat*1e6:.1f} us/call")
