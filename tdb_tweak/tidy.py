"""Tidy edited values before saving: round them to a few significant figures, without changing the fit.

Hand edits and optimiser steps leave numbers such as -34466.77210349, which make a TDB harder to read and to diff.
Only values changed since the file was opened (or last saved) are touched.  Each is rounded to ``sig``
significant figures, keeping more digits where the rounding would move its term by more than ``max_energy`` J/mol
at 1000 K (e.g. a T·ln T coefficient).  When ZPF or thermochemical data are loaded, the rounded set is checked
against their scores and any rounding that changes them noticeably is left out (found by bisection).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# size of one unit of each coefficient type at 1000 K (J/mol)
SCALE_1000 = {"const": 1.0, "T": 1000.0, "TLNT": 1000.0 * math.log(1000.0), "T2": 1e6, "T3": 1e9, "TINV": 1e-3}


def round_sig(x: float, sig: int) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{sig}g}")


def candidates(doc, sig: int = 5, max_energy: float = 0.5, rows=None) -> List[Tuple[object, float]]:
    """[(row, rounded value)] for the edited values (one row per VV symbol / coefficient)."""
    rows = doc.rows if rows is None else rows
    scale: Dict[object, float] = {}
    first: Dict[object, object] = {}
    for r in doc.rows:
        key = r.symbol if r.kind == "VV" else ("c", r.rid)
        mult = abs(r.multiplier) if r.kind == "VV" else 1.0
        scale[key] = max(scale.get(key, 0.0), mult * SCALE_1000.get(r.basis, 1.0))
    out = []
    for r in rows:
        key = r.symbol if r.kind == "VV" else ("c", r.rid)
        if key in first or not doc.is_modified(r) or doc.is_locked(r):
            continue
        first[key] = r
        v = doc.value(r)
        for s in range(sig, 11):
            new = round_sig(v, s)
            if abs(new - v) * scale[key] <= max_energy:
                break
        else:
            continue
        if new != v:
            out.append((r, new))
    return out


def _scores(engine, requests, values, zpf, thermo) -> List[float]:
    from .thermo import thermo_score
    from .zpfscore import zpf_score
    out = []
    for rq in requests:
        if zpf:
            s = zpf_score(engine, rq, values, zpf)
            out.append(s.rms if (s is not None and s.n) else 0.0)
        if thermo:
            s = thermo_score(engine, rq, values, thermo)
            out.append(s.rms if (s is not None and s.n) else 0.0)
    return out


def check(engine, requests: Sequence, values: Dict[str, float], changes: Dict[str, float], zpf=None, thermo=None,
          rel: float = 2e-3, abs_zpf: float = 1.0, abs_thermo: float = 5e-3,
          cancel: Optional[Callable[[], bool]] = None) -> Tuple[Dict[str, float], int]:
    """The subset of ``changes`` (symbol -> rounded value) that leaves every score within tolerance of its value
    at ``values``; and the number of score evaluations used."""
    zpf = [d for d in (zpf or []) if d.enabled]
    thermo = [d for d in (thermo or []) if d.enabled]
    if not changes or not (zpf or thermo) or not requests:
        return dict(changes), 0
    kinds = [k for rq in requests for k in (["z"] if zpf else []) + (["t"] if thermo else [])]
    base = _scores(engine, requests, values, zpf, thermo)
    n_eval = [1]

    def ok(subset: Dict[str, float]) -> bool:
        trial = dict(values)
        trial.update(subset)
        n_eval[0] += 1
        for k, b, s in zip(kinds, base, _scores(engine, requests, trial, zpf, thermo)):
            tol = max(rel * abs(b), abs_zpf if k == "z" else abs_thermo)
            if abs(s - b) > tol:
                return False
        return True

    accepted: Dict[str, float] = {}

    def take(items: List[Tuple[str, float]]):
        if not items or (cancel is not None and cancel()):
            return
        trial = dict(accepted)
        trial.update(items)
        if ok(trial):
            accepted.update(items)
            return
        if len(items) == 1:
            return
        h = len(items) // 2
        take(items[:h])
        take(items[h:])

    take(sorted(changes.items()))
    return accepted, n_eval[0]
