"""Scan for common CALPHAD artifacts of a parameter set (things a fit can break far from where you look).

* a solid phase stable at very high temperature (above every melting point);
* the liquid splitting into two liquids at very high temperature;
* a solution phase that, on its own, has a miscibility gap at very high temperature ("inverted" gap, typically from
  large T-dependent interaction terms);
* the liquid stable at room temperature (a note: it can be real, e.g. Ga or Hg systems);
* a negative heat capacity of a phase at fixed constitution (from T·ln T, T², T³, 1/T terms);
* a jump in G or dG/dT where an edited parameter's temperature ranges meet (``continuity_findings``).

The "very high" temperatures are 4000/6000 K (gaps: 3000/5000 K): 6000 K is the usual upper limit of SGTE-style
data, beyond which pycalphad only extrapolates the last range, so the checks do not go higher.  An element still
solid on its own there (graphite melts near 4800 K) is expected: its own solid near its corner is not counted (a
note says so); any other solid still is.  A gas phase is fluid, not a solid."""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from pycalphad import Workspace, variables as v

from .points import is_line_compound

HIGH_T = (4000.0, 6000.0)
GAP_T = (3000.0, 5000.0)
LOW_T = 300.0


@dataclass
class Finding:
    severity: str          # "warning" or "note"
    text: str


EDGE = 1e-6           # "zero" amount of the third element on a ternary's binary edge


def _grid(els: Sequence[str], step: float):
    """Composition conditions over the whole system: {X(B): [...], X(C): [...]} as point lists (a ternary: the
    inside and its three binary edges)."""
    if len(els) == 2:
        xs = np.round(np.arange(step / 2, 1.0, step), 6)
        return [{els[1]: float(x)} for x in xs]
    pts = []
    for b in np.arange(step / 2, 1.0, step):
        for c in np.arange(step / 2, 1.0 - b, step):
            pts.append({els[1]: float(round(b, 6)), els[2]: float(round(c, 6))})
    for t in np.round(np.arange(step / 2, 1.0, step), 6):
        t = float(t)
        pts += [{els[1]: t, els[2]: EDGE}, {els[1]: EDGE, els[2]: t}, {els[1]: t, els[2]: 1.0 - t - EDGE}]
    return pts


def _fluid(phase: str) -> bool:
    p = phase.split("#")[0].upper()
    return p.startswith("LIQ") or p == "IONIC_LIQ" or p.startswith("GAS")


def _corner(els: Sequence[str], el: str) -> Dict[str, float]:
    n = len(els) - 1
    return {o: (1.0 - n * EDGE if o == el else EDGE) for o in els[1:]}


def _solid_corners(engine, comps, els, phases, models, prf, params, T: float) -> Dict[str, str]:
    """{solid phase: element} for the elements still solid on their own at T (graphite, tungsten, ...): those
    solids near that corner are expected there, not artifacts."""
    out = {}
    for el in els:
        try:
            res = _eq(engine, comps, phases, models, prf, params, T, _corner(els, el))
        except Exception:
            continue
        for p, n, _ in res:
            if not _fluid(p) and n > 0.5:
                out[p.split("#")[0]] = el
    return out


def heat_capacity_findings(models, prf, phases, params=None, t_max: float = 6000.0) -> List[Finding]:
    """A negative heat capacity of a phase at fixed constitution (its endmembers and the equal mixture of every
    sublattice), from 300 K to t_max: Cp = -T d²G/dT² by central differences of the compiled Gibbs energy."""
    out = []
    Ts = np.arange(300.0, t_max + 1.0, 25.0)
    h = 0.5
    for p in phases:
        m = models[p]
        subl = [sorted(m.constituents[i], key=str) for i in range(len(m.constituents))]
        ys = []
        for combo in itertools.product(*[range(len(c)) for c in subl]):
            ys.append([1.0 if j == k else 0.0 for k, c in zip(combo, subl) for j in range(len(c))])
        if any(len(c) > 1 for c in subl):
            ys.append([1.0 / len(c) for c in subl for _ in c])
        ys = np.array(ys)
        rec = prf[p]
        nsv = len(rec.state_variables)
        if ys.shape[1] != rec.phase_dof:
            continue
        TT = (Ts[:, None] + np.array([-h, 0.0, h])[None, :]).reshape(-1)          # T-h, T, T+h for each T
        sv = {"N": 1.0, "P": 101325.0}
        state = np.array([[sv.get(str(v_), 0.0) for v_ in rec.state_variables]] * len(TT))
        it = [i for i, v_ in enumerate(rec.state_variables) if str(v_) == "T"]
        if len(it) != 1 or nsv != 3:
            continue
        state[:, it[0]] = TT
        worst = None
        for y in ys:
            dof = np.ascontiguousarray(np.hstack([state, np.tile(y, (len(TT), 1))]))
            G = np.zeros(len(TT))
            rec.obj_2d(G, dof)
            G = G.reshape(-1, 3)
            with np.errstate(invalid="ignore", over="ignore"):
                cp = -Ts * (G[:, 0] - 2 * G[:, 1] + G[:, 2]) / h ** 2
            bad = np.isfinite(cp) & (cp < -0.5)
            if bad.any() and (worst is None or cp[bad].min() < worst[0]):
                worst = (float(cp[bad].min()), float(Ts[bad].min()), float(Ts[bad].max()), y)
        if worst is not None:
            cp, lo, hi, y = worst
            if np.all((y == 0) | (y == 1)):
                k = 0
                parts = []
                for c in subl:
                    parts.append(str(getattr(c[int(np.argmax(y[k:k + len(c)]))], "name", "")))
                    k += len(c)
                con = "endmember " + ":".join(parts)
            else:
                con = "all constituents mixed equally"
            out.append(Finding("warning", f"{p} has a negative heat capacity (down to {cp:.3g} J/mol/K) between "
                                          f"{lo:.0f} and {hi:.0f} K ({con}): check its "
                                          f"T·ln T, T², T³ and 1/T terms"))
    return out


def _eq(engine, comps, phases, models, prf, params, T, comp):
    conds = {v.T: float(T), v.P: 101325.0, v.N: 1.0}
    for e, x in comp.items():
        conds[v.X(e)] = x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wks = Workspace(engine.dbf, list(comps), list(phases), conds, models=models, phase_record_factory=prf,
                        parameters=params)
        eq = wks.eq
    ph = np.asarray(eq.Phase).reshape(-1)
    NP = np.asarray(eq.NP).reshape(-1)
    X = np.asarray(eq.X).reshape(len(ph), -1)
    return [(str(p), float(n), x) for p, n, x in zip(ph, NP, X) if str(p) and np.isfinite(n) and n > 1e-6]


def scan(engine, elements: Sequence[str], values: Dict[str, float], phases=None, step: float = None) -> List[Finding]:
    els = [e.upper() for e in elements]
    comps = tuple(sorted(set(els) | {"VA"}))
    phases = tuple(sorted(phases)) if phases else tuple(engine.phases_for(els))
    models, prf = engine._models(comps, phases, values)
    params = {k: float(values[k]) for k in engine.param_names}
    prf.update_parameters(params)
    step = step or (0.04 if len(els) == 2 else 0.1)
    grid = _grid(els, step)
    liquid = [p for p in phases if p.upper().startswith("LIQ") or p.upper() == "IONIC_LIQ"]
    out: List[Finding] = []
    high_t, gap_t = HIGH_T, GAP_T

    def where(comp):
        return ", ".join(f"x({e.capitalize()})={x:.2f}" for e, x in comp.items())

    # 1, 2: what is stable at very high temperature
    for T in high_t:
        solids, gaps = {}, []
        corner = _solid_corners(engine, comps, els, phases, models, prf, params, T)
        for base, el in sorted(corner.items()):
            out.append(Finding("note", f"{el.capitalize()} is still solid on its own at {T:.0f} K in this database "
                                       f"({base}): {base} next to the liquid there is not counted as an artifact"))
        for comp in grid:
            try:
                res = _eq(engine, comps, phases, models, prf, params, T, comp)
            except Exception:
                continue
            for p, n, x in res:
                base = p.split("#")[0]
                if _fluid(base):
                    continue
                el = corner.get(base)
                if el is not None and x[sorted(els).index(el)] > 0.9:
                    continue                          # the high-melting element's own solid, near its corner
                solids.setdefault(base, comp)
            if sum(1 for p, n, _ in res if p.split("#")[0] in liquid) >= 2:
                gaps.append(comp)
        for p, comp in solids.items():
            out.append(Finding("warning", f"{p} is stable at {T:.0f} K ({where(comp)}): a solid above every "
                                          f"melting point"))
        if gaps:
            out.append(Finding("warning", f"the liquid splits into two liquids at {T:.0f} K ({where(gaps[0])}): "
                                          f"a high-temperature liquid miscibility gap"))
    # 3: each solution phase alone: inverted miscibility gaps
    for p in phases:
        if is_line_compound(models[p]):
            continue
        for T in gap_t:
            hit = None
            for comp in grid:
                try:
                    res = _eq(engine, comps, [p], models, prf, params, T, comp)
                except Exception:
                    continue
                if len(res) >= 2:
                    Xs = np.array([x for _, _, x in res])
                    if np.max(np.ptp(Xs, axis=0)) > 0.05:
                        hit = comp
                        break
            if hit is not None:
                out.append(Finding("warning", f"{p} on its own has a miscibility gap at {T:.0f} K ({where(hit)}): "
                                              f"check its T-dependent interaction terms"))
                break
    # 4: liquid at room temperature
    for comp in grid:
        try:
            res = _eq(engine, comps, phases, models, prf, params, LOW_T, comp)
        except Exception:
            continue
        if any(p.split("#")[0] in liquid and n > 0.01 for p, n, _ in res):
            out.append(Finding("note", f"the liquid is stable at {LOW_T:.0f} K ({where(comp)})"))
            break
    # 5: negative heat capacities
    out += heat_capacity_findings(models, prf, phases, t_max=high_t[1])
    return out


# ---------------------------------------------------------------------------------------------------------
# temperature ranges of edited parameters
# ---------------------------------------------------------------------------------------------------------
def _basis(basis: str, T: float):
    """(f(T), f'(T)) of a coefficient's basis function."""
    lnT = np.log(T)
    return {"const": (1.0, 0.0), "T": (T, 1.0), "TLNT": (T * lnT, lnT + 1.0), "T2": (T * T, 2 * T),
            "T3": (T ** 3, 3 * T * T), "TINV": (1.0 / T, -1.0 / (T * T))}.get(basis, (0.0, 0.0))


def continuity_findings(doc, elements, g_tol: float = 1.0, s_tol: float = 0.01) -> List[Finding]:
    """Jumps in G or dG/dT where two temperature ranges of a PARAMETER meet, created by the edits (the change of the
    jump against the TDB file as written: published functions may have tiny jumps of their own)."""
    rows = [r for r in doc.rows_in(elements) if r.pname is not None and r.n_ranges > 1]
    by_cmd: Dict[int, list] = {}
    for r in rows:
        by_cmd.setdefault(r.command_index, []).append(r)
    out = []
    for ci, rs in by_cmd.items():
        if all(doc.value(r) == doc.original_value(r) for r in rs):
            continue
        bounds = sorted({r.trange[1] for r in rs if r.trange[1] is not None and r.range_index < r.n_ranges - 1})
        for Tb in bounds:
            dg = ds = 0.0
            for r in rs:
                side = 1.0 if r.trange[1] == Tb else (-1.0 if r.trange[0] == Tb else 0.0)
                if not side:
                    continue
                delta = (doc.value(r) - doc.original_value(r)) * (r.multiplier if r.kind == "VV" else 1.0)
                f, df = _basis(r.basis, Tb)
                dg += side * delta * f
                ds += side * delta * df
            if abs(dg) > g_tol or abs(ds) > s_tol:
                r0 = rs[0]
                out.append(Finding("warning", f"{r0.pname.phase}, {r0.pname.term_label()}"
                                              f"({r0.pname.constituent_text}): the edits make G jump by {dg:.4g} "
                                              f"J/mol and dG/dT by {ds:.3g} J/mol/K at {Tb:g} K, where two of its "
                                              f"temperature ranges meet"))
    return out


# ---------------------------------------------------------------------------------------------------------
# parameter magnitudes, per atom of the formula unit
# ---------------------------------------------------------------------------------------------------------
PER_ATOM_LIMIT = {"const": 400e3, "T": 100.0, "TLNT": 20.0, "T2": 0.05, "T3": 1e-5, "TINV": 1e7}
UNITS = {"const": "J/mol", "T": "J/mol/K", "TLNT": "J/mol/K", "T2": "J/mol/K²", "T3": "J/mol/K³", "TINV": "J·K/mol"}


def too_large(value: float, basis: str, atoms: float) -> bool:
    lim = PER_ATOM_LIMIT.get(basis)
    return lim is not None and abs(value) / max(atoms, 1e-9) > lim


def parameter_findings(doc, elements) -> List[Finding]:
    """Coefficients unusually large for the size of their phase's formula unit."""
    out, seen = [], set()
    for r in doc.rows_in(elements):
        if r.pname is None:
            continue
        val = doc.value(r) * (r.multiplier if r.kind == "VV" else 1.0)
        atoms = doc.phase_atoms(r.phase)
        if too_large(val, r.basis, atoms) and (r.symbol, r.basis) not in seen:
            seen.add((r.symbol, r.basis))
            lim = PER_ATOM_LIMIT[r.basis]
            out.append(Finding("warning", f"{(r.symbol + ' ') if r.kind == 'VV' else ''}{r.meaning()} = "
                                          f"{val:.4g} {UNITS[r.basis]}: {abs(val) / atoms:.3g} per atom "
                                          f"({atoms:g} atoms per formula unit) is beyond the usual "
                                          f"{lim:g} {UNITS[r.basis]}"))
    return out
