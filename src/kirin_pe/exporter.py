"""Export: turn a residual into a standalone module."""
from __future__ import annotations

import base64
import importlib
import pickle
import subprocess
import sys
import types as pytypes
from enum import Enum


class ExportState(str, Enum):
    """What `export` does with mutable module-level state the residual touches."""

    ERROR = "error"    # refuse to export
    IMPORT = "import"  # import the global: binds to the target process's own copy
    PICKLE = "pickle"  # embed a snapshot of its current value


class ExportError(Exception):
    """Some lifted object can't be rebuilt in a fresh process."""


_IMMUTABLE = (tuple, frozenset, bytes, complex, range, type(None))


def _qualname_import(obj):
    """(module, qualname) if `obj` can be re-imported by name, else None."""
    if isinstance(obj, pytypes.ModuleType):
        n = obj.__name__
        return (n, None) if sys.modules.get(n) is obj and n != "__main__" else None
    mod = getattr(obj, "__module__", None)
    qn = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if not isinstance(mod, str) or not isinstance(qn, str) or mod == "__main__" or "<" in qn:
        return None
    try:
        o = importlib.import_module(mod)
        for part in qn.split("."):
            o = getattr(o, part)
    except Exception:
        return None
    return (mod, qn) if o is obj else None


def _origin_import(obj, origin):
    """(module, attr) if `obj` is still bound to that module global, else None."""
    if not origin or origin[0] in (None, "__main__"):
        return None
    try:
        return origin if getattr(importlib.import_module(origin[0]), origin[1]) is obj else None
    except Exception:
        return None


def _is_code(obj):
    return isinstance(obj, (pytypes.ModuleType, type)) or callable(obj)


def export(fn, path, *, state: ExportState | str = ExportState.ERROR, check: bool = True) -> str:
    """Write the residual `fn` as a standalone Python module at `path`.

    Each lifted object becomes:
      * an import, if it's a module, function or class reachable by name;
      * embedded pickled data, if it's a static value (e.g. a Tape passed as static);
      * an error, if it's a Kirin fallback thunk (needs Kirin + the IR to run).

    `state` decides what happens to *mutable module-level state* the residual
    touches (e.g. a LOG list): `ExportState.ERROR` (default) refuses,
    `ExportState.IMPORT` binds to the target process's own copy of that global,
    `ExportState.PICKLE` embeds a snapshot. The plain strings "error", "import"
    and "pickle" are accepted too.

    With `check=True` the module is loaded in a fresh interpreter to make sure
    every import resolves. Returns the generated source.
    """
    state = ExportState(state)  # ValueError for anything else
    meta = getattr(fn, "__kirin_pe__", None)
    if meta is None:
        raise TypeError("not a residual produced by kirin_pe.specialize")

    imports, data, problems = [], {}, []
    for name, obj in sorted(meta["env"].items()):
        if getattr(obj, "__kirin_pe_thunk__", None):
            problems.append(f"{name}: statement `{obj.__kirin_pe_thunk__}` fell back to "
                            "Kirin's interpreter (no readable source, or it uses frame/interp "
                            "beyond frame.get); give it a rule or a source-readable impl")
            continue
        origin = meta["origins"].get(name)
        q = _qualname_import(obj) if _is_code(obj) else None
        o = None if q else _origin_import(obj, origin)
        if q and q[1] is None:
            imports.append(f"import {q[0]} as {name}" if q[0] != name else f"import {name}")
        elif q:
            top, *rest = q[1].split(".")
            alias = name if not rest else f"_{name}_owner"
            imports.append(f"from {q[0]} import {top}" + (f" as {alias}" if alias != top else ""))
            if rest:
                imports.append(f"{name} = {alias}." + ".".join(rest))
        elif o and (_is_code(obj) or isinstance(obj, _IMMUTABLE)):
            imports.append(f"from {o[0]} import {o[1]}" + (f" as {name}" if name != o[1] else ""))
        elif o:  # mutable module-level state
            if state is ExportState.IMPORT:
                imports.append(f"from {o[0]} import {o[1]}" + (f" as {name}" if name != o[1] else "")
                               + "  # NOTE: the target process's own copy")
            elif state is ExportState.PICKLE:
                data[name] = obj
            else:
                problems.append(f"{name}: mutable global {o[0]}.{o[1]} ({type(obj).__name__}); "
                                "pass state=ExportState.IMPORT or ExportState.PICKLE")
        else:
            data[name] = obj  # a static value lifted during specialization

    blob = None
    if data:
        try:
            blob = base64.b64encode(pickle.dumps(data)).decode()
        except Exception as e:
            problems.append(f"static values {sorted(data)} can't be pickled: {e}")
    if problems:
        raise ExportError("cannot export:\n  " + "\n  ".join(problems))

    static = ", ".join(f"{k}={v!r}" for k, v in meta["static"].items()) or "none"
    out = [f'"""Generated by kirin_pe.export from kernel `{meta["kernel"]}`.',
           "", f"Static inputs: {static}", '"""', ""]
    out += sorted(set(imports), key=imports.index)
    if blob:
        out += ["", "import base64 as _b64, pickle as _pickle",
                "# static values captured at specialization time (trusted data: unpickled on import)",
                f'_DATA = _pickle.loads(_b64.b64decode("{blob}"))']
        out += [f'{k} = _DATA["{k}"]' for k in sorted(data)]
    out += ["", "", fn.__source__.rstrip(), ""]
    src = "\n".join(out)

    with open(path, "w") as fh:
        fh.write(src)
    if check:
        r = subprocess.run([sys.executable, "-c",
                            f"import runpy; runpy.run_path({str(path)!r})"],
                           capture_output=True, text=True)
        if r.returncode:
            raise ExportError(f"exported module failed to load in a fresh process:\n{r.stderr}")
    return src
