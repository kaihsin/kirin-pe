"""Kirin's math impls call math.* directly, which a Dyn can't intercept.

A dialect accepts one "specialize" table, so every test dialect shares this one.
"""
import math as pymath

from kirin.dialects import math

import kirin_pe as pe


@math.dialect.register(key="specialize")
class MathPrims(pe.PrimitiveTable):
    sin = pe.primitive(math.stmts.sin, pymath.sin)  # residual calls math.sin directly
