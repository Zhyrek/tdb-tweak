"""JSON round-trip for the optimizer's target entries (plain dicts holding tuples, arrays and a MapRequest).

Tuples, sets, numpy arrays and MapRequests are tagged so they come back as the same types; numpy scalars become
plain numbers.  Anything else that JSON cannot hold raises TypeError (the caller skips that entry)."""
from __future__ import annotations

from dataclasses import asdict, fields

import numpy as np


def encode(obj):
    from .engine import MapRequest
    if isinstance(obj, MapRequest):
        return {"__req__": encode(asdict(obj))}
    if isinstance(obj, dict):
        return {str(k): encode(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode(v) for v in obj]}
    if isinstance(obj, (set, frozenset)):
        return {"__set__": [encode(v) for v in sorted(obj, key=str)]}
    if isinstance(obj, list):
        return [encode(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__array__": encode(obj.tolist())}
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"cannot store {type(obj).__name__}")


def decode(obj):
    from .engine import MapRequest
    if isinstance(obj, list):
        return [decode(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if len(obj) == 1:
        (k, v), = obj.items()
        if k == "__tuple__":
            return tuple(decode(x) for x in v)
        if k == "__set__":
            return set(decode(x) for x in v)
        if k == "__array__":
            return np.asarray(decode(v))
        if k == "__req__":
            d = decode(v)
            known = {f.name for f in fields(MapRequest)}
            d = {a: b for a, b in d.items() if a in known}
            for a in ("elements", "phases"):
                if isinstance(d.get(a), list):
                    d[a] = tuple(d[a])
            return MapRequest(**d)
    return {k: decode(v) for k, v in obj.items()}
