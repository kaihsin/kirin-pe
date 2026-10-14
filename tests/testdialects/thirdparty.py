"""Stand-in for a library we know nothing about."""
import numbers

def norm(x):
    # type-dispatching code, common in real libraries
    if isinstance(x, numbers.Number):
        return abs(x)
    return float("nan")

def phase(x):
    return x.real * 2.0  # attribute access on the argument
