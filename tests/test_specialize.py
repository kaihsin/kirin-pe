"""The projection on Kirin's own dialects: kernel + static inputs -> plain Python."""
import inspect

import pytest
from kirin.dialects import math
from kirin.prelude import structural_no_opt

import kirin_pe as pe


@structural_no_opt
def kernel(x: float, n: int, k: int):
    acc = x
    for i in range(n):
        acc = acc * 2.0 + math.sin(acc)
    total = 0.0
    for j in range(k):
        total = total + acc
    if acc > 10.0:
        acc = acc - 10.0
    return acc + total


@structural_no_opt
def neg(x: float):
    return (-2.0) ** x + x ** -2.0


def call(f, static, **full):
    return f(*[v for p, v in full.items() if p not in static])


@pytest.mark.parametrize("static", [dict(n=2, k=3), dict(n=2), dict(x=0.3, n=2, k=3), {}],
                         ids=str)
def test_matches_interpreter(static):
    f = pe.specialize(kernel, **static)
    for x in (-5.0, 0.0, 0.3, 4.0):
        for k in (0, 1, 4):
            full = dict(x=x, n=2, k=k) | static
            assert call(f, static, **full) == pytest.approx(kernel(*full.values()), abs=1e-12)


def test_residual_takes_only_dynamic_inputs():
    f = pe.specialize(kernel, n=2)
    assert list(inspect.signature(f).parameters) == ["x", "k"]


def test_static_loops_unroll_and_dynamic_branch_stays():
    src = pe.specialize(kernel, n=2, k=3).__source__
    assert "for " not in src
    assert "if " in src


def test_dynamic_loop_stays_a_loop():
    assert "for " in pe.specialize(kernel, n=2).__source__


def test_all_static_folds_to_a_constant():
    f = pe.specialize(kernel, x=0.3, n=2, k=3)
    assert "if " not in f.__source__ and "for " not in f.__source__
    assert f() == pytest.approx(kernel(0.3, 2, 3), abs=1e-12)


def test_negative_literal_precedence():
    # (-2.0) ** x must not print as -2.0 ** x
    f = pe.specialize(neg)
    for x in (1.0, 2.0, 3.0):
        assert f(x) == neg(x)
