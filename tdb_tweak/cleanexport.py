"""File ▸ Export Clean TDB: VV symbols written into the expressions (TDBDocument.render_inlined), checked by
comparing every phase's Gibbs energy with the database as it is now."""
from __future__ import annotations

import itertools
import warnings
from typing import Optional, Sequence, Tuple

import numpy as np

TEMPERATURES = (300.0, 800.0, 1500.0, 2500.0)


def _points(model) -> np.ndarray:
    subl = [sorted(model.constituents[i], key=str) for i in range(len(model.constituents))]
    ys = []
    for combo in itertools.product(*[range(len(c)) for c in subl]):
        ys.append([1.0 if j == k else 0.0 for k, c in zip(combo, subl) for j in range(len(c))])
    ys.append([1.0 / len(c) for c in subl for _ in c])
    rng = np.random.default_rng(0)
    for _ in range(3):
        ys.append([w for c in subl for w in rng.dirichlet(np.ones(len(c)))])
    return np.array(ys)


def compare(text_a: str, text_b: str, elements: Sequence[str]) -> Tuple[float, Optional[str]]:
    """Largest |GM difference| (J/mol) between two databases over the phases of the elements, at endmembers, the
    equal mixture and a few random constitutions, at TEMPERATURES.  Returns (difference, phase where it is)."""
    from pycalphad import Database, Model, calculate
    from pycalphad.core.utils import filter_phases, unpack_species
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from .tdbmodel import pycalphad_text
        a, b = Database(pycalphad_text(text_a)), Database(pycalphad_text(text_b))
        comps = sorted({e.upper() for e in elements} | {"VA"})
        species = unpack_species(a, comps)
        phases = filter_phases(a, species)
        worst, where = 0.0, None
        for ph in phases:
            pts = _points(Model(a, comps, ph))
            ga = calculate(a, comps, ph, T=list(TEMPERATURES), P=101325, N=1, points=pts, output="GM").GM.values
            gb = calculate(b, comps, ph, T=list(TEMPERATURES), P=101325, N=1, points=pts, output="GM").GM.values
            d = float(np.nanmax(np.abs(ga - gb))) if np.isfinite(ga).any() else 0.0
            if not np.isfinite(d) or np.isnan(ga).sum() != np.isnan(gb).sum():
                d = float("inf")
            if d > worst:
                worst, where = d, ph
    return worst, where
