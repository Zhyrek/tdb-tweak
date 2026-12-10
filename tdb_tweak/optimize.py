"""Move a binary invariant reaction (T and the three phase compositions) or a congruent point (T and the
common composition) to target values.

The invariant is solved directly (about 0.3 ms): its three composition sets come from a map, the phase with the
middle composition is fixed at zero amount, the overall composition is set between the other two, and T is
free.  pycalphad's solver then returns T and the three compositions for any parameter values (the composition
sets read the values through the shared PhaseRecordFactory, so nothing is recompiled).

Each iteration
--------------
1. residuals ``r`` = (T - T*)/tol_T and (x_i - x_i*)/tol_x for the targets in use (converged: all |r| <= 1);
2. forward-difference Jacobian ``J`` of the residuals with respect to the chosen parameters;
3. damped least squares in *limit-scaled* variables ``u_j = dp_j / limit_j`` (the most downhill change for the
   linearised problem, and the smallest one when there are more parameters than targets):
   ``u = -(Jsᵀ Js + λ I)⁻¹ Jsᵀ r``;
4. the step is shrunk so no parameter changes by more than its limit; if the invariant cannot be solved or the
   residual does not decrease, the step is halved and λ raised (Levenberg-Marquardt).

Per-iteration limit of a parameter: max(fraction x |value|, floor of its coefficient type), or a per-parameter
override.  The default floors correspond to about 50 kJ/mol at 1000 K.
"""
from __future__ import annotations

import copy
import itertools
import math
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pycalphad import variables as v
from pycalphad.core.solver import Solver
from pycalphad.mapping import utils as map_utils
from pycalphad.mapping.primitives import Point
from pycalphad.mapping import zpf_equilibrium as zeq

from .engine import Cancelled, Engine, MapRequest
from .points import find_congruent_candidates, is_line_compound, solve_congruent_from_line

DEFAULT_FLOORS = {"const": 50000.0, "T": 50.0, "TLNT": 7.0, "T2": 0.05, "T3": 5e-5, "TINV": 5e7}
OTHER_FLOOR = 1.0


@dataclass
class Variable:
    name: str                       # pycalphad parameter symbol (VV0003 or a live coefficient symbol)
    basis: str                      # const / T / TLNT / ...
    label: str = ""
    limit_override: Optional[float] = None   # absolute max change per iteration
    atoms: float = 1.0                       # atoms per formula unit of its phase (sanity range per atom)


@dataclass
class InvariantTarget:
    phases: Tuple[str, ...]                  # phase names as the map reports them (with #n multiplicity)
    T_guess: float
    T_target: Optional[float] = None
    x_target: Dict[str, Optional[float]] = field(default_factory=dict)   # phase -> x(B) target (mole fraction)
    T_tol: float = 1.0                       # K
    x_tol: float = 0.001                     # mole fraction
    kind: str = "invariant"                  # "invariant", "congruent", "boundary" (binary), "tietriangle",
    #                                          "invariant4" (ternary four-phase reaction, T free)
    x_guess: float = 0.5                     # congruent: composition of the point to optimise
    corners_guess: Dict[str, Tuple[float, ...]] = field(default_factory=dict)   # phase -> current composition
    req: Optional[MapRequest] = None         # the diagram this target belongs to (None: the run's request)
    hold: bool = False                       # added automatically to hold a feature in place
    point: Optional[Tuple[float, float]] = None       # ternary boundary node: (xB, xC) the boundary should pass
    direction: Optional[Tuple[float, float]] = None   # ... and the tie-line direction there (boundary → partner)
    force: bool = False                      # forced feature: also make it the stable state (see _Forced)
    high: Tuple[str, ...] = ()               # forced reaction: the phases stable above T (the rest form on cooling)


@dataclass
class OptSettings:
    max_iter: int = 10
    rel_limit: float = 1.0                   # fraction of |value|
    floors: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FLOORS))
    fd_fraction: float = 1e-4                # finite-difference step as a fraction of the limit
    check_metastable: bool = True            # flag iterations where a target became metastable
    reject_metastable: bool = True           # ... and do not accept such steps (they are shortened instead)
    global_min_pdens: int = 500
    norm_weight: float = 0.0                 # optional penalty weight * sum((p - centre) / floor)^2; 0 = off
    norm_center: str = "zero"                # "zero" (small parameters) or "start" (stay near the start values)
    max_total: float = 5.0                   # a parameter moves at most this many per-iteration limits per run
    hold_others: bool = False                # hold every other feature of the targets' diagrams in place
    reject_artifacts: bool = True            # reject steps that create new artifacts (artifacts.scan)
    jacobian_only: bool = False              # only linearise at the current values (live drag); no iterations
    profile: Optional[str] = None            # error vs value: sweep this variable alone (see error_profile)
    profile_span: float = 1.0                # ... over ± this many of its per-iteration limits
    profile_steps: int = 31                  # ... in this many values
    fit_zpf: bool = False                    # also minimise the driving forces of ZPF data
    zpf_sigma: float = 1000.0                # J/mol per data point (ESPEI's default ZPF uncertainty)
    zpf_data: list = field(default_factory=list)
    fit_thermo: bool = False                 # also fit the thermochemical data (residuals in σ, thermo.residuals)
    thermo_data: list = field(default_factory=list)
    hold_T_tol: float = 5.0                  # K
    hold_x_tol: float = 0.01                 # mole fraction


@dataclass
class OptIteration:
    index: int
    values: Dict[str, float]
    points: List[Tuple[float, Dict[str, float]]]   # (T, x per phase) of every target
    residual: float                          # max |r| over all targets (<= 1: within tolerance)
    cost: float                              # sum r^2 of the targets
    clipped: bool = False                    # the step hit a parameter limit
    note: str = ""
    norm: float = 0.0                        # sum((p - centre) / floor)^2 of the varied parameters
    zpf_rms: Optional[float] = None          # ZPF score (J/mol) when the data are fitted too
    thermo_rms: Optional[float] = None       # thermochemical score (σ) when those data are fitted too

    @property
    def T(self) -> float:                    # first target (single-target use)
        return self.points[0][0]

    @property
    def x(self) -> Dict[str, float]:
        return self.points[0][1]


@dataclass
class OptResult:
    iterations: List[OptIteration]
    converged: bool
    message: str
    seconds: float
    targets: List[InvariantTarget]
    variables: List[Variable]
    holds: List[InvariantTarget] = field(default_factory=list)
    artifacts: List = field(default_factory=list)          # artifacts.Finding after the run
    linear: Optional[Dict] = None                          # jacobian_only: the linear model (see linear_step)
    leverage: Dict[str, float] = field(default_factory=dict)   # see sensitivity()
    collinear: List[Tuple[str, str, float]] = field(default_factory=list)
    profile: Optional[Dict] = None                         # settings.profile: the error-vs-value sweep


DEAD_LEVERAGE = 0.02      # below this share of the largest leverage a parameter barely acts on the fitted quantities
COLLINEAR_COS = 0.98      # two parameters whose effects are this parallel cannot be told apart by the targets


def sensitivity(J: np.ndarray, names: Sequence[str]):
    """From the scaled Jacobian at the start (residuals in tolerances per one per-iteration limit of change):
    each parameter's leverage, the norm of its column (how many tolerances the fitted quantities move when it moves
    by its limit), and the pairs whose columns are nearly parallel, |cos| > COLLINEAR_COS (they act the same way,
    so fitting both lets them drift to large opposite values, e.g. a and b of one term against one isotherm)."""
    J = np.nan_to_num(np.asarray(J, dtype=float))
    lev = np.linalg.norm(J, axis=0)
    leverage = {n: float(x) for n, x in zip(names, lev)}
    pairs = []
    top = float(lev.max()) if len(lev) else 0.0
    live = [j for j in range(len(names)) if top > 0 and lev[j] > DEAD_LEVERAGE * top]
    for a_, b_ in itertools.combinations(live, 2):
        c = abs(float(J[:, a_] @ J[:, b_])) / (lev[a_] * lev[b_])
        if c > COLLINEAR_COS:
            pairs.append((names[a_], names[b_], c))
    return leverage, pairs

    @property
    def target(self) -> InvariantTarget:
        return self.targets[0]


def target_label(t: InvariantTarget) -> str:
    if t.high:
        return reaction_text(t.phases, t.high)
    return (" = " if t.kind == "congruent" else " + ").join(t.phases)


def reaction_text(phases: Sequence[str], high: Sequence[str]) -> str:
    """'LIQUID → FCC_A1 + HCP_A3': the phases stable above the reaction → those formed on cooling."""
    low = [p for p in phases if p not in high]
    return " + ".join(high) + " → " + " + ".join(low)


def limit_for(var: Variable, value: float, s: OptSettings) -> float:
    if var.limit_override is not None and var.limit_override > 0:
        return float(var.limit_override)
    floor = s.floors.get(var.basis, OTHER_FLOOR)
    return max(s.rel_limit * abs(value), floor)


class _Invariant:
    """Direct solver for one binary three-phase invariant."""

    def __init__(self, node, B_index: int, B: str):
        self.names = list(node.stable_phases_with_multiplicity)
        self.css0 = copy.deepcopy(node.stable_composition_sets)
        self.css = copy.deepcopy(self.css0)
        self.B_index = B_index
        self.B = B
        self.last_conditions = None
        self.last_mu = None

    def solve(self, start=None):
        css = copy.deepcopy(start if start is not None else self.css)
        xb = np.array([float(c.X[self.B_index]) for c in css])
        order = np.argsort(xb)
        for i, c in enumerate(css):
            c.fixed = bool(i == order[1])
            map_utils.update_cs_phase_frac(c, 0.0 if c.fixed else 0.5)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0),
                 v.X(self.B): np.array([0.5 * (xb[order[0]] + xb[order[2]])])}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = Solver(remove_metastable=False).solve(css, conds)
        except Exception:
            return None
        if not res.converged:
            return None
        sv = [str(s) for s in css[0].phase_record.state_variables]
        T = float(css[0].dof[sv.index("T")])
        x = {n: float(c.X[self.B_index]) for n, c in zip(self.names, css)}
        if not np.isfinite(T) or T <= 0 or not all(np.isfinite(list(x.values()))):
            return None
        if any(float(c.NP) < -1e-6 for c in css):
            return None
        conds[v.T] = np.array(T)
        return T, x, css, conds, np.array(res.chemical_potentials)

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self.solve(self.css0)
        return out

    def accept(self, out):
        self.css = out[2]


class _CongruentPoint:
    """Adapter giving a congruent-point solver the interface of :class:`_Invariant`."""

    def __init__(self, solver, x0: float, T0: float, B: str):
        self.c = solver
        self.names = solver.names
        self.B = B
        self.guess = (x0, T0)
        self.guess0 = (x0, T0)
        self.css = None

    def _wrap(self, out):
        if out is None:
            return None
        T, x, css, mu = out
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(T), v.X(self.B): np.array([x])}
        return T, {n: x for n in self.names}, css, conds, mu

    def solve(self, start=None):
        return self._wrap(self.c.solve(self.guess[0], self.guess[1]))

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self._wrap(self.c.solve(*self.guess0))
        return out

    def accept(self, out):
        self.guess = (out[1][self.names[0]], out[0])


FORCE_KEY = "stability"     # a forced feature's largest driving force of another phase (J/mol), in its x dict
FORCE_MARGIN = 50.0         # J/mol: residual max(0, DF + 2·margin) / margin, ≤ 1 once every other phase is at least
#                             the margin above the tie plane (a feature only just stable is taken over a few K away)
DIR_KEY = "direction"       # a forced reaction's entropy change high side − low side (J/mol/K per mole reacting)
DIR_MARGIN = 0.5            # J/mol/K: residual max(0, margin − ΔS) / margin, ≤ 1 once the high side is stable above
GEOM_KEY = "geometry"       # how far the phases are from the reaction's sides (mass balance, see _reaction)
GEOM_TOL = 0.01


def _residuals(T, x, tgt: InvariantTarget) -> np.ndarray:
    """x and tgt.x_target share keys: a phase name (binary) or "PHASE|EL" (a ternary corner's x(EL)).

    A boundary node's T is where its composition is evaluated, not a residual.  A forced tie triangle adds one
    residual last: how much more stable the most stable other phase is than its tie plane."""
    r = []
    if point_mode(tgt):                          # each phase's distance from the common plane at the wanted point
        r += [x[f"df|{n}"] / DF_TOL for n in tgt.phases]
    else:
        if tgt.T_target is not None and tgt.kind != "boundary":
            r.append((T - tgt.T_target) / tgt.T_tol)
        for k, xt in tgt.x_target.items():
            if xt is not None:
                r.append((x[k] - xt) / tgt.x_tol)
    if tgt.force:
        r.append(max(0.0, x[FORCE_KEY] + 2 * FORCE_MARGIN) / FORCE_MARGIN)
    if tgt.force and tgt.high:
        r.append(max(0.0, DIR_MARGIN - x[DIR_KEY]) / DIR_MARGIN)
        r.append(x[GEOM_KEY] / GEOM_TOL)
    return np.array(r, dtype=float)


def _entropy(cs, h: float = 0.5) -> float:
    """Molar entropy (J/mol of atoms/K) of a composition set: −dG/dT at its state."""
    pr = cs.phase_record
    iT = [str(s_) for s_ in pr.state_variables].index("T")
    dof = np.array(cs.dof, dtype=float)
    out = np.zeros(2)
    pts = np.array([dof, dof])
    pts[0, iT] += h
    pts[1, iT] -= h
    pr.obj_2d(out, np.ascontiguousarray(pts))
    return float(-(out[0] - out[1]) / (2 * h))


def _reaction(names: Sequence[str], css, high: Sequence[str]) -> Tuple[float, float]:
    """(ΔS, side mismatch) of the reaction among the phases at their compositions.

    The amounts ν that balance the compositions (Σ ν_i X_i = 0) give the reaction; ν is scaled so the high side
    (the phases meant to be stable above T) sums to one mole.  ΔS = Σ ν_i S_i > 0 makes the high side the stable one
    above T (dΔG/dT = −ΔS).  The mismatch is the amount on the wrong side, e.g. a eutectic's liquid that is not
    between the two solids."""
    X = np.array([np.asarray(c.X, dtype=float) for c in css])            # phases × elements
    _, sv, vt = np.linalg.svd(X.T)
    nu = vt[-1]
    s = np.array([1.0 if n in high else -1.0 for n in names])
    if float(s @ nu) < 0:
        nu = -nu
    pos = float(np.sum(np.clip(nu, 0, None)))
    if pos <= 1e-12:
        return -1.0, 1.0
    nu = nu / pos
    S = np.array([_entropy(c) for c in css])
    mismatch = float(np.sum(np.abs(nu[np.sign(nu) != s])))
    return float(nu @ S), mismatch


class _Stability:
    """The largest driving force of the other phases against a tie plane (chemical potentials μ) at fixed T.

    Each phase is sampled once (pdens points of its constitution).  For an evaluation the samples' energies are
    recomputed for the current parameters; the few with the largest μ·x − G of each phase are then relaxed at those
    chemical potentials (pycalphad's DormantPhase: the internal state and composition that maximise the driving
    force), which also finds ordered / disordered states the samples only come close to.  > 0: that phase is more
    stable than the triangle.  The triangle's own phases count too, away from their own corners (a second
    composition set, e.g. across a miscibility gap or another ordering, can be the more stable one)."""

    NEAR = 0.05                              # states of an own phase this close to its corner are that corner
    TOP = 3                                  # samples per phase refined

    def __init__(self, engine: Engine, comps, models, prf, T: float, pdens: int = 300):
        from pycalphad import calculate
        self.engine, self.comps, self.models, self.prf, self.T = engine, list(comps), models, prf, float(T)
        self._calc = calculate
        n_el = len([c for c in comps if c != "VA"])
        self.sets = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ph in models:
                r = calculate(engine.dbf, self.comps, [ph], T=self.T, P=101325.0, N=1, pdens=pdens, model=models,
                              phase_records=prf, output="GM", to_xarray=False)
                X = np.asarray(r.X).reshape(-1, n_el)
                Y = np.asarray(r.Y).reshape(X.shape[0], -1)
                ok = np.all(np.isfinite(Y), axis=1)
                self.sets.append((ph, X[ok], np.ascontiguousarray(Y[ok])))

    def driving_force(self, mu, corners: Optional[Dict[str, List[np.ndarray]]] = None, css=None,
                      conds=None, T: Optional[float] = None, own_allowance: float = 0.0) -> Tuple[float, str]:
        """(largest driving force in J/mol, its phase); ``corners``: base phase -> the triangle's corner X of it;
        ``css``/``conds``: the triangle's equilibrium (for the relaxation; without them: samples only).
        ``own_allowance`` is taken off the triangle's own phases (away from its corner a phase's own curve is
        naturally close to the plane: it only must not go below it)."""
        from pycalphad.core.composition_set import CompositionSet
        mu = np.asarray(mu, dtype=float).ravel()
        corners = corners or {}
        best, which = -np.inf, ""
        T = self.T if T is None else float(T)
        pt = None
        if css is not None and conds is not None:
            conds = dict(conds)
            conds[v.T] = np.array(T)
            pt = Point(conds, mu, [], list(css))

        def far(ph, X):
            return all(np.linalg.norm(np.asarray(X, dtype=float) - X0) > self.NEAR for X0 in corners.get(ph, ()))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ph, X, Y in self.sets:
                r = self._calc(self.engine.dbf, self.comps, [ph], T=T, P=101325.0, N=1, points=Y,
                               model=self.models, phase_records=self.prf, output="GM", to_xarray=False)
                G = np.asarray(r.GM).ravel()
                df = X @ mu - G
                for X0 in corners.get(ph, ()):
                    df = np.where(np.linalg.norm(X - X0, axis=1) <= self.NEAR, -np.inf, df)
                df = np.where(np.isfinite(df), df, -np.inf)
                if not np.any(np.isfinite(df)):
                    continue
                off = own_allowance if ph in corners else 0.0
                top = np.argsort(df)[::-1][:self.TOP]
                if pt is None:
                    if df[top[0]] - off > best:
                        best, which = float(df[top[0]]) - off, ph
                    continue
                pr = self.prf[ph]
                for k in top:
                    if not np.isfinite(df[k]):
                        continue
                    got = float(df[k])
                    try:
                        from pycalphad.property_framework.metaproperties import DormantPhase
                        cs = CompositionSet(pr)
                        cs.update(np.array(Y[k, :pr.phase_dof], dtype=float), 1.0,
                                  map_utils.get_statevars_array(conds, pr.state_variables))
                        dp = DormantPhase(cs, None)
                        rel = float(pt.get_property(dp.driving_force))
                        if np.isfinite(rel) and far(ph, dp._compset.X):
                            got = max(got, rel)
                    except Exception:
                        pass
                    if got - off > best:
                        best, which = got - off, ph
        return best, which

    def phase_max(self, phase: str, mu, T: float, pt=None, conds=None) -> Tuple[float, Optional[np.ndarray]]:
        """(largest μ·x − G of one phase, the composition X there): a phase whose composition is not given."""
        from pycalphad.core.composition_set import CompositionSet
        mu = np.asarray(mu, dtype=float).ravel()
        for ph, X, Y in self.sets:
            if ph != phase:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = self._calc(self.engine.dbf, self.comps, [ph], T=float(T), P=101325.0, N=1, points=Y,
                               model=self.models, phase_records=self.prf, output="GM", to_xarray=False)
                df = X @ mu - np.asarray(r.GM).ravel()
                df = np.where(np.isfinite(df), df, -np.inf)
                k = int(np.argmax(df))
                best, bx = float(df[k]), X[k]
                if pt is not None:
                    try:
                        from pycalphad.property_framework.metaproperties import DormantPhase
                        pr = self.prf[ph]
                        cs = CompositionSet(pr)
                        cs.update(np.array(Y[k, :pr.phase_dof], dtype=float), 1.0,
                                  map_utils.get_statevars_array(conds, pr.state_variables))
                        dp = DormantPhase(cs, None)
                        rel = float(pt.get_property(dp.driving_force))
                        if np.isfinite(rel) and rel > best:
                            best, bx = rel, np.asarray(dp._compset.X, dtype=float)
                    except Exception:
                        pass
            return best, bx
        return float("nan"), None


DF_TOL = 20.0               # J/mol: a forced reaction at a given point, each phase's distance from the common plane


def point_mode(t: "InvariantTarget") -> bool:
    """A forced reaction with its temperature given is evaluated at that point (_ReactionAtPoint) instead of being
    solved for (which needs a start close enough to an existing three- or four-phase equilibrium).  It needs at
    least one composition too (the common plane comes from the phases at their compositions)."""
    return (t.force and t.kind in ("invariant", "invariant4", "congruent") and t.T_target is not None
            and (t.kind == "congruent" or any(val is not None for val in t.x_target.values())))


class _ReactionAtPoint:
    """A forced reaction at its wanted T and compositions, evaluated as ESPEI evaluates ZPF data: each phase alone
    at its wanted composition (its own global minimum there, so the ordering is right) gives G and μ; the common
    plane is the mean of the μ (a least-squares plane through the (X, G) when only line compounds are given); each
    phase's distance from it, μ·X − G, should be 0, and is 0 exactly when the reaction is there.  A phase whose
    composition is not ticked counts at its best point (largest μ·X − G, relaxed).  Single-phase solves always
    work, so this is defined for any parameters, also far from the reaction.  The stability, side and direction
    checks are those of _Forced, on that plane."""

    def __init__(self, engine, comps, models, prf, t: "InvariantTarget", stability: _Stability):
        rq = t.req
        self.engine, self.comps, self.models, self.prf = engine, comps, models, prf
        self.els = sorted(c for c in comps if c != "VA")
        self.indep = list(rq.elements[1:])
        self.idx = [self.els.index(e) for e in self.indep]
        self.names = list(t.phases)
        self.kind, self.high, self.stab = t.kind, tuple(t.high), stability
        self.T = float(t.T_target)
        self.line = {n: is_line_compound(models[n.split("#")[0]]) for n in self.names}
        self.want: Dict[str, Optional[np.ndarray]] = {}
        for n in self.names:
            if t.kind == "invariant4":
                kb, kc = f"{n}|{self.indep[0]}", f"{n}|{self.indep[1]}"
                xb, xc = t.x_target.get(kb), t.x_target.get(kc)
                w = None if xb is None or xc is None else np.array([xb, xc])
            elif t.kind == "congruent":
                xv = next((val for val in t.x_target.values() if val is not None), None)
                w = np.array([xv if xv is not None else t.x_guess])
            else:
                xv = t.x_target.get(n)
                w = None if xv is None else np.array([xv])
            if w is None and self.line[n] and n in t.corners_guess:
                w = np.asarray(t.corners_guess[n], dtype=float)          # a line compound: its own composition
            self.want[n] = w
        self.prev: Dict[str, object] = {}
        self.last_phase = ""
        self.css = None

    def _single(self, n: str, x: np.ndarray):
        """(G, μ or None, composition set) of phase n alone at composition x and T (warm-started)."""
        base = n.split("#")[0]
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(self.T)}
        cs = self.prev.get(n)
        out = None
        if cs is not None and not self.line[n]:
            cs = copy.deepcopy(cs)
            c2 = dict(conds)
            for el, val in zip(self.indep, x):
                c2[v.X(el)] = np.array([float(val)])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = Solver(remove_metastable=False).solve([cs], c2)
                if res.converged:
                    out = (cs, np.asarray(res.chemical_potentials, dtype=float))
            except Exception:
                out = None
        if out is None:
            if self.line[n]:                     # its one composition: a sample is exact
                cs = states_from_compositions(self.engine, self.comps, self.models, self.prf, [n], {n: x},
                                              self.indep, self.T).stable_composition_sets[0]
            else:
                cs = _phase_minimum(self.engine, self.comps, self.models, self.prf, base, self.indep, x, self.T)
                if cs is None:
                    # the phase alone splits there (x inside its own miscibility gap): its state held at x,
                    # from the nearest sample (metastable, but defined)
                    cs = states_from_compositions(self.engine, self.comps, self.models, self.prf, [n], {n: x},
                                                  self.indep, self.T).stable_composition_sets[0]
            map_utils.update_cs_phase_frac(cs, 1.0)
            cs.fixed = False
            mu = None
            if not self.line[n]:
                c2 = dict(conds)
                for el, val in zip(self.indep, x):
                    c2[v.X(el)] = np.array([float(val)])
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = Solver(remove_metastable=False).solve([cs], c2)
                    mu = np.asarray(res.chemical_potentials, dtype=float) if res.converged else None
                except Exception:
                    mu = None
            out = (cs, mu)
        cs, mu = out
        g = np.zeros(1)
        cs.phase_record.obj_2d(g, np.ascontiguousarray(np.asarray(cs.dof, dtype=float)[None, :]))
        return float(g[0]), (None if self.line[n] else mu), cs

    def _key_x(self, n: str, X: np.ndarray) -> Dict[str, float]:
        if self.kind == "invariant4":
            return {f"{n}|{self.indep[0]}": float(X[self.idx[0]]), f"{n}|{self.indep[1]}": float(X[self.idx[1]])}
        return {n: float(X[self.idx[0]])}

    def solve(self, start=None):
        known = {n: self._single(n, w) for n, w in self.want.items() if w is not None}
        if any(o is None for o in known.values()):
            return None
        mus = [o[1] for o in known.values() if o[1] is not None]
        if mus:
            mu = np.mean(mus, axis=0)
        else:
            if len(known) < len(self.els):
                return None
            A = np.array([np.asarray(o[2].X, dtype=float) for o in known.values()])
            mu = np.linalg.lstsq(A, np.array([o[0] for o in known.values()]), rcond=None)[0]
        css = {n: o[2] for n, o in known.items()}
        mean_x = np.mean([np.asarray(c.X, dtype=float) for c in css.values()], axis=0)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(self.T)}
        for el, i in zip(self.indep, self.idx):
            conds[v.X(el)] = np.array([float(mean_x[i])])
        pt = Point(conds, mu, [], list(css.values()))
        x, dfs = {}, {}
        for n in self.names:
            if n in known:
                G, _, cs = known[n]
                X = np.asarray(cs.X, dtype=float)
                dfs[n] = float(mu @ X - G)
            else:
                dfs[n], X = self.stab.phase_max(n.split("#")[0], mu, self.T, pt, conds)
                if X is None:
                    return None
            x.update(self._key_x(n, X))
            x[f"df|{n}"] = dfs[n]
        corners: Dict[str, List[np.ndarray]] = {}
        for n, c in css.items():
            corners.setdefault(n.split("#")[0], []).append(np.asarray(c.X, dtype=float))
        df, self.last_phase = self.stab.driving_force(mu, corners, list(css.values()), conds, self.T,
                                                      own_allowance=FORCE_MARGIN)
        x[FORCE_KEY] = df
        if self.high and len(css) == len(self.names):
            x[DIR_KEY], x[GEOM_KEY] = _reaction(self.names, [css[n] for n in self.names], self.high)
        elif self.high:
            x[DIR_KEY], x[GEOM_KEY] = DIR_MARGIN, 0.0          # (a phase without a composition: not checked)
        ordered = [css[n] for n in self.names if n in css]
        return self.T, x, ordered, conds, mu

    def solve_robust(self):
        self.prev = {}
        return self.solve()

    def accept(self, out):
        self.css = out[2]
        for n, cs in zip([n for n in self.names if self.want[n] is not None], out[2]):
            self.prev[n] = copy.deepcopy(cs)


class _Forced:
    """A feature that must also exist: its equilibrium (metastable or not) plus the driving forces of the other
    phases against its tie plane (_Stability), in x[FORCE_KEY]; for a reaction (``high`` given) also its entropy
    change and side mismatch (_reaction), in x[DIR_KEY] and x[GEOM_KEY]."""

    def __init__(self, inner, stability: _Stability, high: Sequence[str] = ()):
        self.inner, self.stab, self.high = inner, stability, tuple(high)
        self.names = inner.names
        self.last_phase = ""

    def _wrap(self, out):
        if out is None:
            return None
        T, x, css, conds, mu = out
        if mu is None:
            return None
        corners: Dict[str, List[np.ndarray]] = {}
        for n, c in zip(self.names, css):
            corners.setdefault(n.split("#")[0], []).append(np.asarray(c.X, dtype=float))
        df, self.last_phase = self.stab.driving_force(mu, corners, css, conds, T, own_allowance=FORCE_MARGIN)
        x = dict(x)
        x[FORCE_KEY] = df
        if self.high:
            x[DIR_KEY], x[GEOM_KEY] = _reaction(self.names, css, self.high)
        return T, x, css, conds, mu

    def solve(self, start=None):
        return self._wrap(self.inner.solve(start))

    def solve_robust(self):
        if isinstance(self.inner, _Invariant4) and self.inner.k is None:
            return self._best_start()
        return self._wrap(self._settled(self.inner.solve_robust()))

    def _best_start(self):
        """A four-phase reaction can have several solutions (stable and metastable): solve with each phase held
        at zero amount in turn and keep the best: the phases on their sides of the reaction, then the most stable
        (smallest driving force of the other phases)."""
        best = None
        for k in range(4):
            self.inner.k = k
            out = self._settled(self.inner.solve(self.inner.css0))
            if out is None:
                continue
            w = self._wrap(out)
            if w is None:
                continue
            # the reaction's sides right first, then the most stable
            rank = (w[1].get(GEOM_KEY, 0.0) > GEOM_TOL, max(w[1][FORCE_KEY], 0.0), w[1].get(GEOM_KEY, 0.0))
            if best is None or rank < best[3]:
                best = (w, k, out[2], rank)
        if best is None:
            self.inner.k = None
            return None
        self.inner.k = best[1]
        return best[0]

    def _settled(self, out):
        # a metastable state solved from guessed corners can move again when solved from its own result:
        # re-solve until the corners stay put, so the start and the steps see the same state
        for _ in range(8):
            if out is None:
                break
            nxt = self.inner.solve(out[2])
            if nxt is None:
                break
            moved = max([abs(nxt[1][k] - out[1][k]) for k in out[1]] + [abs(nxt[0] - out[0]) / 100.0])
            out = nxt
            if moved < 1e-5:
                break
        return out

    def accept(self, out):
        self.inner.accept(out)


class _TieTriangle:
    """Three-phase equilibrium of an isothermal section: at fixed T and P, with the overall composition inside the
    triangle, the three corners have no degree of freedom left."""

    def __init__(self, node, elements: Sequence[str], T: float):
        self.names = list(node.stable_phases_with_multiplicity)
        self.css0 = copy.deepcopy(node.stable_composition_sets)
        self.css = copy.deepcopy(self.css0)
        self.els = sorted(elements)
        self.B, self.C = elements[1], elements[2]
        self.iB, self.iC = self.els.index(self.B), self.els.index(self.C)
        self.T = float(T)

    def solve(self, start=None):
        css = copy.deepcopy(start if start is not None else self.css)
        cen = np.mean([[float(np.asarray(c.X)[self.iB]), float(np.asarray(c.X)[self.iC])] for c in css], axis=0)
        for c in css:
            c.fixed = False
            map_utils.update_cs_phase_frac(c, 1.0 / 3.0)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(self.T),
                 v.X(self.B): np.array([cen[0]]), v.X(self.C): np.array([cen[1]])}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = Solver(remove_metastable=False).solve(css, conds)
        except Exception:
            return None
        if not res.converged or any(float(c.NP) < -1e-6 for c in css):
            return None
        x = {}
        for n, c in zip(self.names, css):
            X = np.asarray(c.X)
            x[f"{n}|{self.B}"] = float(X[self.iB])
            x[f"{n}|{self.C}"] = float(X[self.iC])
        if not all(np.isfinite(list(x.values()))):
            return None
        return self.T, x, css, conds, np.array(res.chemical_potentials)

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self.solve(self.css0)
        return out

    def accept(self, out):
        self.css = out[2]


class _Invariant4:
    """A ternary four-phase invariant reaction (E, U or P type) at fixed P: no degree of freedom left, so its T and
    four compositions follow from the energies.  Solved like a binary invariant: one phase fixed at zero amount and
    the overall composition inside the triangle of the other three, with T free."""

    def __init__(self, node, elements: Sequence[str]):
        self.names = list(node.stable_phases_with_multiplicity)
        self.css0 = copy.deepcopy(node.stable_composition_sets)
        self.css = copy.deepcopy(self.css0)
        self.els = sorted(elements)
        self.B, self.C = elements[1], elements[2]
        self.iB, self.iC = self.els.index(self.B), self.els.index(self.C)
        self.k = None

    def _xy(self, css):
        return np.array([[float(np.asarray(c.X)[self.iB]), float(np.asarray(c.X)[self.iC])] for c in css])

    @staticmethod
    def _area(P):
        (a, b, c) = P
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2

    def _setup(self, P):
        """(fixed phase, overall composition).  The overall composition is put at the reaction point (where the
        mass balance holds: Σ ν_i X_i over one side), a little toward the other three: not at their centroid, which
        between two composition sets of one phase invites them to merge into one state."""
        A = np.vstack([np.ones(4), P.T])
        nu = np.linalg.svd(A)[2][-1]
        pos, neg = nu > 1e-9, nu < -1e-9
        if pos.sum() == 1 or neg.sum() == 1:                 # E / P type: the odd one out lies inside the others
            k = int(np.flatnonzero(pos if pos.sum() == 1 else neg)[0])
        else:                                                  # U type (or degenerate): any; the largest triangle
            k = int(np.argmax([self._area(np.delete(P, j, axis=0)) for j in range(4)]))
        side = pos if pos.any() else np.ones(4, bool)
        w = np.abs(nu[side])
        point = (w @ P[side]) / max(w.sum(), 1e-12)
        cen = np.mean(np.delete(P, k, axis=0), axis=0)
        return k, 0.8 * point + 0.2 * cen

    def solve(self, start=None):
        css = copy.deepcopy(start if start is not None else self.css)
        P = self._xy(css)
        k, cen = self._setup(P)
        if self.k is None:
            self.k = k
        k = self.k                                             # (one choice for the whole run)
        for i, c in enumerate(css):
            c.fixed = i == k
            map_utils.update_cs_phase_frac(c, 0.0 if c.fixed else 1.0 / 3.0)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0),
                 v.X(self.B): np.array([float(cen[0])]), v.X(self.C): np.array([float(cen[1])])}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = Solver(remove_metastable=False).solve(css, conds)
        except Exception:
            return None
        if not res.converged or any(float(c.NP) < -1e-6 for c in css):
            return None
        sv = [str(s_) for s_ in css[0].phase_record.state_variables]
        T = float(css[0].dof[sv.index("T")])
        x = {}
        for n, c in zip(self.names, css):
            X = np.asarray(c.X)
            x[f"{n}|{self.B}"] = float(X[self.iB])
            x[f"{n}|{self.C}"] = float(X[self.iC])
        if not np.isfinite(T) or T <= 0 or not all(np.isfinite(list(x.values()))):
            return None
        P = self._xy(css)
        for i in range(4):                       # two composition sets of one phase merged into one state
            for j in range(i + 1, 4):
                if self.names[i].split("#")[0] == self.names[j].split("#")[0] and np.hypot(*(P[i] - P[j])) < 0.01:
                    return None
        conds[v.T] = np.array(T)
        return T, x, css, conds, np.array(res.chemical_potentials)

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self.solve(self.css0)
        return out

    def accept(self, out):
        self.css = out[2]


def _phase_minimum(engine: Engine, comps, models, prf, phase: str, indep: Sequence[str], x: Sequence[float],
                   T: float):
    """The equilibrium state of one phase alone at composition x and T (pycalphad's global minimisation, so the
    ordering is right); the composition set nearest x if it splits.  None if that fails."""
    from pycalphad import Workspace
    conds = {v.T: float(T), v.P: 101325.0, v.N: 1.0}
    for el, val in zip(indep, x):
        conds[v.X(el)] = float(val)
    params = {str(s_): float(val) for s_, val in zip(prf.param_symbols, prf.param_values)}
    els = sorted(c for c in comps if c != "VA")
    idx = [els.index(e) for e in indep]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wks = Workspace(engine.dbf, list(comps), [phase], conds, models=models, phase_record_factory=prf,
                            parameters=params)
            css = list(wks.get_composition_sets())
    except Exception:
        return None
    if not css:
        return None
    best = min(css, key=lambda c: float(np.linalg.norm(np.asarray(c.X)[idx] - np.asarray(x, dtype=float))))
    if float(np.linalg.norm(np.asarray(best.X)[idx] - np.asarray(x, dtype=float))) > 0.05:
        return None
    return copy.deepcopy(best)


def states_from_compositions(engine: Engine, comps, models, prf, names: Sequence[str], guess: Dict[str, Sequence[float]],
                             indep: Sequence[str], T: float, global_min: bool = False):
    """Starting composition sets for phases at given compositions (when the map does not have the feature).

    Each phase is sampled at T; the lowest-energy sample near the wanted composition is the start (this keeps
    e.g. an ordered and a disordered state of one phase apart).  ``global_min``: first try the phase's own
    equilibrium at that composition (_phase_minimum), which gets ordered phases right where the samples are coarse
    (a four-phase reaction solved from sampled states tends to drift or merge two composition sets)."""
    from types import SimpleNamespace
    from pycalphad import calculate
    from pycalphad.core.composition_set import CompositionSet
    els = sorted(c for c in comps if c != "VA")
    idx = [els.index(e) for e in indep]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in names:
            base = n.split("#")[0]
            pr = prf.get(base)
            if global_min:
                cs = _phase_minimum(engine, comps, models, prf, base, indep, guess[n], T)
                if cs is not None:
                    map_utils.update_cs_phase_frac(cs, 1.0)
                    cs.fixed = False
                    out.append(cs)
                    continue
            r = calculate(engine.dbf, list(comps), [base], T=T, P=101325.0, N=1, pdens=2000, model=models,
                          phase_records=prf, output="GM", to_xarray=False)
            X = np.asarray(r.X).reshape(-1, len(els))[:, idx]
            Y = np.asarray(r.Y).reshape(X.shape[0], -1)
            G = np.asarray(r.GM).ravel()
            d = np.linalg.norm(X - np.asarray(guess[n], dtype=float), axis=1)
            near = d <= d.min() + 0.02
            k = int(np.argmin(np.where(near, G, np.inf)))
            cs = CompositionSet(pr)
            conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(float(T))}
            cs.update(np.array(Y[k, :pr.phase_dof], dtype=float, copy=True), 1.0,
                      map_utils.get_statevars_array(conds, pr.state_variables))
            out.append(cs)
    return SimpleNamespace(stable_phases_with_multiplicity=list(names), stable_composition_sets=out)


def find_triangle_node(strategy, phases: Sequence[str], elements: Sequence[str], guess: Dict[str, Tuple[float, float]]):
    want = sorted(phases)
    els = sorted(elements)
    iB, iC = els.index(elements[1]), els.index(elements[2])
    best, best_d = None, math.inf
    for node in strategy.node_queue.nodes:
        if len(node.stable_composition_sets) != 3 or sorted(node.stable_phases_with_multiplicity) != want:
            continue
        d = 0.0
        for n, c in zip(node.stable_phases_with_multiplicity, node.stable_composition_sets):
            if n in guess:
                X = np.asarray(c.X)
                d += abs(X[iB] - guess[n][0]) + abs(X[iC] - guess[n][1])
        if d < best_d:
            best, best_d = node, d
    if best is not None and guess and best_d > 0.05:
        return None              # a triangle of the same phases elsewhere: build from the wanted corners instead
    return best


def find_invariant_node(strategy, phases: Sequence[str], T_guess: float):
    want = sorted(phases)
    best, best_d = None, math.inf
    for node in strategy.node_queue.nodes:
        if len(node.stable_composition_sets) != 3:
            continue
        if sorted(node.stable_phases_with_multiplicity) != want:
            continue
        d = abs(float(np.squeeze(node.global_conditions[v.T])) - T_guess)
        if d < best_d:
            best, best_d = node, d
    return best


class _Boundary:
    """A binary two-phase equilibrium at fixed T: the boundary composition of each phase there."""

    def __init__(self, node, B_index: int, B: str, T: float):
        self.names = list(node.stable_phases_with_multiplicity)
        self.css0 = copy.deepcopy(node.stable_composition_sets)
        self.css = copy.deepcopy(self.css0)
        self.iB, self.B, self.T = B_index, B, float(T)

    def solve(self, start=None):
        css = copy.deepcopy(start if start is not None else self.css)
        xb = [float(np.asarray(c.X)[self.iB]) for c in css]
        for c in css:
            c.fixed = False
            map_utils.update_cs_phase_frac(c, 0.5)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(self.T),
                 v.X(self.B): np.array([0.5 * (xb[0] + xb[1])])}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = Solver(remove_metastable=False).solve(css, conds)
        except Exception:
            return None
        if not res.converged or any(float(c.NP) < -1e-6 for c in css):
            return None
        x = {n: float(np.asarray(c.X)[self.iB]) for n, c in zip(self.names, css)}
        if abs(x[self.names[0]] - x[self.names[1]]) < 1e-6:
            return None                          # collapsed to one phase: no boundary at this T
        return self.T, x, css, conds, np.array(res.chemical_potentials)

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self.solve(self.css0)
        return out

    def accept(self, out):
        self.css = out[2]


class _TernaryBoundary:
    """A ternary two-phase boundary point at fixed T.

    The node is a point p on the boundary of phase α (partner β); d is the unit tie-line direction from α to β.
    The two-phase equilibrium at the overall composition p + f·L·d (a short way into the two-phase region) gives the
    tie line through it; its α end is where the boundary is near p.  The residual is how far that end lies from p
    along d (zero when the boundary passes through p).  Only ordinary overall conditions are used, so this also
    works across one phase's miscibility gap."""

    def __init__(self, node, elements: Sequence[str], T: float, point, direction, length: float):
        self.names = list(node.stable_phases_with_multiplicity)
        self.css0 = copy.deepcopy(node.stable_composition_sets)
        self.css = copy.deepcopy(self.css0)
        self.els = sorted(elements)
        self.B, self.C = elements[1], elements[2]
        self.T = float(T)
        self.p = np.asarray(point, dtype=float)
        d = np.asarray(direction, dtype=float)
        self.d = d / max(np.linalg.norm(d), 1e-12)
        self.step = max(0.2 * float(length), 0.002)

    def solve(self, start=None):
        css = copy.deepcopy(start if start is not None else self.css)
        x0 = self.p + self.step * self.d
        for c in css:
            c.fixed = False
            map_utils.update_cs_phase_frac(c, 0.5)
        conds = {v.P: np.array(101325.0), v.N: np.array(1.0), v.T: np.array(self.T),
                 v.X(self.B): np.array([float(x0[0])]), v.X(self.C): np.array([float(x0[1])])}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = Solver(remove_metastable=False).solve(css, conds)
        except Exception:
            return None
        if not res.converged or any(float(c.NP) < -1e-6 for c in css):
            return None
        x, pts = {}, []
        for n, c in zip(self.names, css):
            X = np.asarray(c.X)
            b, cc = float(X[self.els.index(self.B)]), float(X[self.els.index(self.C)])
            x[f"{n}|{self.B}"], x[f"{n}|{self.C}"] = b, cc
            pts.append(np.array([b, cc]))
        if np.linalg.norm(pts[0] - pts[1]) < 1e-6:
            return None
        x[f"{self.names[0]}|across"] = float(pts[0] @ self.d)
        return self.T, x, css, conds, np.array(res.chemical_potentials)

    def solve_robust(self):
        out = self.solve()
        if out is None:
            out = self.solve(self.css0)
        return out

    def accept(self, out):
        self.css = out[2]


def _features(strategy, rq: MapRequest, models) -> List[InvariantTarget]:
    """Every invariant / congruent point (binary) or tie triangle (ternary) of a map, at its current values."""
    from .points import composition_space, detect_congruent
    els = list(rq.elements)
    rank = {}

    def free(name):
        b = name.split("#")[0]
        if b not in rank:
            try:
                rank[b] = composition_space(models[b], els[1:])["rank"]
            except Exception:
                rank[b] = 2
        return rank[b] > 0

    out = []
    srt = sorted(els)
    for node in strategy.node_queue.nodes:
        if len(node.stable_composition_sets) != 3:
            continue
        names = list(node.stable_phases_with_multiplicity)
        Xs = [np.asarray(c.X) for c in node.stable_composition_sets]
        if rq.kind == "binary":
            iB = srt.index(els[1])
            x = {n: float(X[iB]) for n, X in zip(names, Xs)}
            T = float(np.squeeze(node.global_conditions[v.T]))
            out.append(InvariantTarget(tuple(names), T, T_target=T, x_target={n: x[n] for n in names if free(n)},
                                       corners_guess={n: (x[n],) for n in names}, req=rq))
        elif rq.kind == "ternary":
            iB, iC = srt.index(els[1]), srt.index(els[2])
            xt, cg = {}, {}
            for n, X in zip(names, Xs):
                cg[n] = (float(X[iB]), float(X[iC]))
                if free(n):
                    xt[f"{n}|{els[1]}"], xt[f"{n}|{els[2]}"] = cg[n]
            out.append(InvariantTarget(tuple(names), rq.temperature, x_target=xt, kind="tietriangle",
                                       corners_guess=cg, req=rq))
    if rq.kind == "binary":
        for c in detect_congruent(strategy, els[0], els[1], models):
            out.append(InvariantTarget(tuple(c.phases), c.T, T_target=c.T,
                                       x_target={} if c.fixed_x else {c.phases[0]: c.x}, kind="congruent",
                                       x_guess=c.x, req=rq))
    return out


def _same_feature(a: InvariantTarget, b: InvariantTarget) -> bool:
    if a.kind != b.kind or sorted(a.phases) != sorted(b.phases):
        return False
    if a.kind == "tietriangle":
        return sum(abs(a.corners_guess[n][k] - b.corners_guess.get(n, (9, 9))[k])
                   for n in a.corners_guess for k in range(2)) < 0.05
    return abs(a.T_guess - b.T_guess) < 5.0


def optimize_invariant(engine: Engine, req: MapRequest, values: Dict[str, float], variables: Sequence[Variable],
                       targets, settings: OptSettings, cancel: Optional[threading.Event] = None,
                       progress: Optional[Callable[[OptIteration], None]] = None) -> OptResult:
    """Move binary invariants, congruent points and boundary nodes, and ternary tie triangles to their targets.

    ``targets`` is an InvariantTarget or a list of them; each may belong to its own diagram (``target.req``, e.g.
    from a saved view), else to ``req``.  A target whose wanted values equal its current ones holds that feature in
    place; with ``settings.hold_others`` every other feature of the targets' diagrams is held too (looser
    tolerances)."""
    t0 = time.perf_counter()
    targets = [targets] if isinstance(targets, InvariantTarget) else list(targets)
    fit_z = bool(settings.fit_zpf and settings.zpf_data)
    fit_t = bool(settings.fit_thermo and settings.thermo_data)
    fit = fit_z or fit_t                          # data residuals follow the target residuals
    if not variables:
        raise ValueError("choose at least one parameter to vary")
    if not targets and not fit:
        raise ValueError("add at least one target (or fit the loaded data)")
    for t in targets:
        if t.req is None:
            t.req = req
        if t.T_target is None and not t.force and not any(xv is not None for xv in t.x_target.values()):
            raise ValueError(f"{target_label(t)}: tick at least one target value (temperature or a composition)")
        ok = {"tietriangle": ("ternary",), "invariant4": ("ternary",),
              "boundary": ("binary", "ternary")}.get(t.kind, ("binary",))
        if t.req.kind not in ok:
            raise ValueError(f"{target_label(t)}: this kind of target belongs to a {' or '.join(ok)} diagram")
    values = dict(values)
    names = [var.name for var in variables]
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError(f"not parameters of the compute database: {missing}")

    # one map per diagram to locate the features
    from .views import request_key
    contexts = {}
    for t in targets:  # (no map is needed for a data-only fit)
        k = request_key(t.req)
        if k not in contexts:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            rq = t.req
            engine.run(rq, values, cancel=cancel)
            comps = tuple(sorted(set(rq.elements) | {"VA"}))
            phases = tuple(sorted(rq.phases)) if rq.phases else tuple(engine.phases_for(list(rq.elements)))
            models, prf = engine._models(comps, phases, values)
            contexts[k] = dict(req=rq, strategy=engine.last_strategy, comps=comps, models=models, prf=prf)
    prfs = list({id(c["prf"]): c["prf"] for c in contexts.values()}.values())

    def set_values(vals):
        upd = {k: float(vals[k]) for k in engine.param_names}
        for f in prfs:
            f.update_parameters(upd)

    def make_solver(t: InvariantTarget):
        if point_mode(t):
            ctx = contexts[request_key(t.req)]
            stab = _Stability(engine, ctx["comps"], ctx["models"], ctx["prf"], t.T_target)
            return _ReactionAtPoint(engine, ctx["comps"], ctx["models"], ctx["prf"], t, stab)
        s_ = _make_solver(t)
        if s_ is None or not t.force or t.kind == "tietriangle":
            return s_
        ctx = contexts[request_key(t.req)]
        T0 = t.T_target if t.T_target is not None else t.T_guess
        stab = _Stability(engine, ctx["comps"], ctx["models"], ctx["prf"], T0)
        return _Forced(s_, stab, t.high)

    def _make_solver(t: InvariantTarget):
        ctx = contexts[request_key(t.req)]
        rq, strategy, comps, models, prf = ctx["req"], ctx["strategy"], ctx["comps"], ctx["models"], ctx["prf"]
        A, B = rq.elements[0], rq.elements[1]
        if t.kind == "tietriangle":
            node = find_triangle_node(strategy, t.phases, rq.elements, t.corners_guess)
            if node is None and t.corners_guess:
                node = states_from_compositions(engine, comps, models, prf, t.phases, t.corners_guess,
                                                rq.elements[1:], rq.temperature)
            if node is None:
                return None
            tri = _TieTriangle(node, rq.elements, rq.temperature)
            if not t.force:
                return tri
            return _Forced(tri, _Stability(engine, comps, models, prf, rq.temperature))
        if t.kind == "invariant4":
            node = states_from_compositions(engine, comps, models, prf, t.phases, t.corners_guess,
                                            rq.elements[1:], t.T_guess, global_min=True)
            return _Invariant4(node, rq.elements)
        if t.kind == "congruent":
            cands = [c for c in find_congruent_candidates(strategy, B) if sorted(c[0]) == sorted(t.phases)]
            if not cands and t.force:
                # not on the map: two states of the phases at the wanted composition, solved from there
                from .points import Congruent
                node = states_from_compositions(engine, comps, models, prf, t.phases,
                                                {n: (t.x_guess,) for n in t.phases}, [B], t.T_guess, global_min=True)
                cs_a, cs_b = node.stable_composition_sets
                line = [is_line_compound(models[n.split("#")[0]]) for n in t.phases]
                if all(line):
                    return None
                c = Congruent(cs_a, cs_b, t.phases, A, B, line)
                got = c.solve(t.x_guess, t.T_guess)
                return None if got is None else _CongruentPoint(c, got[1], got[0], B)
            if not cands:
                return None
            cand = min(cands, key=lambda c: abs(c[3] - t.T_guess) / 100 + abs(c[2] - t.x_guess))
            got = solve_congruent_from_line(*cand, A, B, models)
            return None if got is None else _CongruentPoint(got[0], got[1][1], got[1][0], B)
        if t.kind == "boundary" and rq.kind == "ternary":
            node = states_from_compositions(engine, comps, models, prf, t.phases, t.corners_guess,
                                            rq.elements[1:], rq.temperature)
            a, b = t.corners_guess[t.phases[0]], t.corners_guess[t.phases[1]]
            return _TernaryBoundary(node, rq.elements, rq.temperature, t.point, t.direction,
                                    float(np.hypot(b[0] - a[0], b[1] - a[1])))
        if t.kind == "boundary":
            node = states_from_compositions(engine, comps, models, prf, t.phases, t.corners_guess, [B], t.T_target)
            return _Boundary(node, sorted([A, B]).index(B), B, t.T_target)
        node = find_invariant_node(strategy, t.phases, t.T_guess)
        if node is not None and abs(float(np.squeeze(node.global_conditions[v.T])) - t.T_guess) > 20:
            node = None
        if node is not None and t.force and t.corners_guess and max(
                abs(float(np.asarray(c.X)[sorted([A, B]).index(B)]) - t.corners_guess[n][0])
                for n, c in zip(node.stable_phases_with_multiplicity, node.stable_composition_sets)
                if n in t.corners_guess) > 0.05:
            node = None                          # the map's invariant of these phases is elsewhere: use the corners
        if node is None and t.corners_guess:
            node = states_from_compositions(engine, comps, models, prf, t.phases, t.corners_guess, [B], t.T_guess,
                                            global_min=t.force)
        return None if node is None else _Invariant(node, sorted([A, B]).index(B), B)

    solvers = []
    for t in targets:
        s_ = make_solver(t)
        if s_ is None:
            raise ValueError(f"{target_label(t)} is not on its diagram at the current values")
        solvers.append(s_)

    # every other feature, held in place (looser tolerances)
    holds = []
    if settings.hold_others:
        for ctx in contexts.values():
            for f in _features(ctx["strategy"], ctx["req"], ctx["models"]):
                if any(_same_feature(f, t) for t in targets if request_key(t.req) == request_key(ctx["req"])):
                    continue
                if f.T_target is None and not f.x_target:
                    continue
                f.hold = True
                f.T_tol, f.x_tol = settings.hold_T_tol, settings.hold_x_tol
                s_ = make_solver(f)
                if s_ is not None:
                    set_values(values)
                    if s_.solve_robust() is not None:
                        holds.append(f)
                        solvers.append(s_)
    all_targets = targets + holds

    # ZPF and thermochemical data of the systems involved (the targets' diagrams, else the run's)
    data_reqs = {}
    for rq in ([t.req for t in targets] or [req]):
        data_reqs.setdefault(tuple(rq.elements), rq)
    from .zpfscore import driving_forces
    from .thermo import residuals as thermo_residuals
    zweight = {d.path: max(float(getattr(d, "weight", 1.0)), 0.0) for d in settings.zpf_data}
    thermo_ids = None                             # fixed order of the thermochemical points (from the start)

    def data_dfs(vals):
        """(normalised data residuals, raw ZPF driving forces in J/mol, thermochemical residuals in σ); a point
        that cannot be evaluated is nan."""
        nonlocal thermo_ids
        zraw, zs, th = [], [], []
        if fit_z:
            for rq in data_reqs.values():
                for p_, _, d, _ in driving_forces(engine, rq, vals, settings.zpf_data):
                    if zweight.get(p_, 1.0) > 0:
                        zraw.append(d)
                    zs.append(d * zweight.get(p_, 1.0) / settings.zpf_sigma)
        if fit_t:
            got = {}
            for rq in data_reqs.values():
                for _, _, r_, pid in thermo_residuals(engine, rq, vals, settings.thermo_data)[0]:
                    got[pid] = r_
            if thermo_ids is None:
                thermo_ids = list(got)
            th = [got.get(pid, float("nan")) for pid in thermo_ids]
        set_values(vals)
        return np.array(zs + th, dtype=float), np.array(zraw, dtype=float), np.array(th, dtype=float)

    ref_df = None                                # driving forces at the accepted point (fills unsolvable slots)

    def evaluate(vals, robust=False):
        set_values(vals)
        outs = []
        for s_ in solvers:
            o = s_.solve_robust() if robust else s_.solve()
            if o is None and not robust:
                o = s_.solve_robust()
            if o is None:
                return None
            outs.append(o)
        return outs, (data_dfs(vals) if fit else None)

    def residuals(ev):
        outs, dfs = ev
        parts = [_residuals(o[0], o[1], t) for o, t in zip(outs, all_targets)]
        if fit:
            d = dfs[0].copy()
            bad = ~np.isfinite(d)
            d[bad] = ref_df[bad] if ref_df is not None else 0.0
            parts.append(d)
        return np.concatenate(parts) if parts else np.zeros(0)

    def accept(ev):
        nonlocal ref_df
        outs, dfs = ev
        for s_, o in zip(solvers, outs):
            s_.accept(o)
        if fit:
            ref_df = dfs[0].copy() if ref_df is None else np.where(np.isfinite(dfs[0]), dfs[0], ref_df)
            ref_df[~np.isfinite(ref_df)] = 0.0

    def _rms(a):
        a = a[np.isfinite(a)]
        return float(np.sqrt(np.mean(a ** 2))) if len(a) else None

    def zrms(ev):
        return _rms(ev[1][1]) if fit_z else None

    def trms(ev):
        return _rms(ev[1][2]) if fit_t else None

    def pts(ev):
        extra = (FORCE_KEY, DIR_KEY, GEOM_KEY)
        return [(float(o[0]), {k: v for k, v in o[1].items() if k not in extra and not k.startswith("df|")})
                for o in ev[0][:len(targets)]]

    def forced_note(ev):
        out = []
        for t, o, s_ in zip(targets, ev[0], solvers):
            if t.force:
                df = o[1][FORCE_KEY]
                bits = []
                if point_mode(t):
                    worst = max(abs(o[1][f"df|{n}"]) for n in t.phases)
                    bits.append(f"phases {worst:.0f} J/mol from a common tangent" if worst > DF_TOL else
                                "on a common tangent")
                bits += ["stable" if df <= -FORCE_MARGIN else
                        f"{s_.last_phase} only {-df:.0f} J/mol less stable" if df <= 0 else
                        f"{s_.last_phase} {df:.0f} J/mol more stable"]
                if t.high:
                    if o[1][GEOM_KEY] > GEOM_TOL:
                        bits.append("phases not on their sides of the reaction yet")
                    elif o[1][DIR_KEY] < 0:
                        bits.append(f"runs the other way (ΔS {o[1][DIR_KEY]:.2f} J/mol/K)")
                out.append(f"{target_label(t)}: " + ", ".join(bits))
        return "; ".join(out)

    n_t = None                                    # number of target residuals (the rest are data)

    def target_max(rv):
        rt = rv[:n_t]
        return float(np.max(np.abs(rt))) if len(rt) else 0.0

    def metastable(ev):
        """[(target label, more stable phase)] for targets that are no longer the stable state."""
        found_all = []
        for t, o in zip(all_targets, ev[0]):
            T, x, css, conds, mu = o
            if mu is None or t.force:                # a forced triangle's stability is one of its residuals
                continue
            try:
                info = contexts[request_key(t.req)]["strategy"].system_info
                pt = Point(conds, mu, [c for c in css if c.fixed], [c for c in css if not c.fixed])
                found = zeq._find_global_min_cs(pt, info, pdens=settings.global_min_pdens, tol=1e-4,
                                                num_candidates=200)
            except Exception:
                found = None
            if found is not None:
                found_all.append((target_label(t), found[0].phase_record.phase_name))
        return found_all

    floors = np.array([settings.floors.get(var.basis, OTHER_FLOOR) for var in variables])
    wn = math.sqrt(max(settings.norm_weight, 0.0))
    p0 = np.array([values[n] for n in names], dtype=float)
    p = p0.copy()
    centre = p0.copy() if settings.norm_center == "start" else np.zeros_like(p)
    lim0 = np.array([limit_for(var, pv, settings) for var, pv in zip(variables, p0)])
    box_lo, box_hi = p0 - settings.max_total * lim0, p0 + settings.max_total * lim0

    def norm_rows(pv):
        if wn == 0.0:
            return np.zeros(0)
        return wn * (pv - centre) / floors

    cur = evaluate(values, robust=True)
    if cur is None:
        set_values(values)
        bad = []
        for t, s_ in zip(all_targets, solvers):
            try:
                if s_.solve_robust() is None:
                    bad.append(t)
            except Exception:
                bad.append(t)
        set_values(values)
        what = "; ".join(f"{target_label(t)} ({t.req.kind}{f' {t.req.temperature:.6g} K' if t.req.kind == 'ternary' else ''})"
                         for t in bad) or "one of the targets"
        raise ValueError(f"could not solve {what} at the current values. Move its handles closer to where the "
                         "phases are on the map, or give a forced reaction its temperature (then it is evaluated "
                         "at that point and needs no solving)")
    for t, o in zip(targets, cur[0]):
        if point_mode(t) and t.high and GEOM_KEY in o[1] and o[1][GEOM_KEY] > GEOM_TOL and \
                all(f"df|{n}" in o[1] for n in t.phases) and len(o[2]) == len(t.phases):
            set_values(values)
            raise ValueError(f"the handles of {target_label(t)} are not placed as that reaction: the phases "
                             "consumed on cooling and those formed must be on opposite sides of the mass balance "
                             "(a eutectic's liquid between the solids; class I/III: the single phase inside the "
                             "triangle of the others; class II: W–X and Y–Z the quadrilateral's diagonals)")
    accept(cur)
    r = residuals(cur)
    n_t = len(r) - (len(cur[1][0]) if fit else 0)
    if settings.profile is not None:
        prof = _sweep(settings, variables, names, values, np.array([values[n] for n in names], dtype=float),
                      cur, all_targets, fit, evaluate, residuals, accept, set_values, cancel)
        return OptResult([], True, f"error profile of {settings.profile}", time.perf_counter() - t0, targets,
                         list(variables), holds, profile=prof)
    cont = bool(wn) or fit                        # keep going after the targets are met while the total improves
    start_meta = {lab for lab, _ in metastable(cur)} if settings.check_metastable else set()

    from .artifacts import scan as _scan

    from .artifacts import too_large

    def artifacts(vals):
        found = {f"{var.name} beyond its per-atom range" for var in variables
                 if too_large(vals[var.name], var.basis, var.atoms)}
        for rq in data_reqs.values():
            found |= {f.text.split(" (")[0] for f in _scan(engine, rq.elements, vals, phases=rq.phases)
                      if f.severity == "warning"}
        set_values(vals)
        return found

    start_art = artifacts(values) if settings.reject_artifacts else set()
    start_note = "start" + ("; already metastable: " + ", ".join(sorted(start_meta)) if start_meta else "") + \
        (f"; holding {len(holds)} other features" if holds else "") + \
        (f"; {forced_note(cur)}" if any(t.force for t in targets) else "")
    hist = [OptIteration(0, dict(zip(names, p)), pts(cur), target_max(r), float(r[:n_t] @ r[:n_t]), note=start_note,
                         norm=float(np.sum(((p - centre) / floors) ** 2)), zpf_rms=zrms(cur), thermo_rms=trms(cur))]
    if progress:
        progress(hist[-1])
    if settings.jacobian_only:
        lim = np.array([limit_for(var, pv, settings) for var, pv in zip(variables, p)])
        J = np.zeros((len(r), len(p)))
        for j in range(len(p)):
            h = settings.fd_fraction * lim[j]
            trial = dict(values)
            trial[names[j]] = p[j] + h
            out = evaluate(trial)
            if out is None:
                trial[names[j]] = p[j] - h
                out = evaluate(trial)
                h = -h
            if out is not None:
                J[:, j] = (residuals(out) - r) / (h / lim[j])
        set_values(values)
        rows = []                                     # (target index, "T" or x key, tolerance, target value)
        for ti, t in enumerate(all_targets):
            if point_mode(t):
                rows += [(ti, f"df|{n}", DF_TOL, 0.0) for n in t.phases]
            else:
                if t.T_target is not None and t.kind != "boundary":
                    rows.append((ti, "T", t.T_tol, float(t.T_target)))
                for k, xt in t.x_target.items():
                    if xt is not None:
                        rows.append((ti, k, t.x_tol, float(xt)))
            if t.force:
                rows.append((ti, FORCE_KEY, FORCE_MARGIN, -2 * FORCE_MARGIN))
            if t.force and t.high:
                rows.append((ti, DIR_KEY, DIR_MARGIN, DIR_MARGIN))
                rows.append((ti, GEOM_KEY, GEOM_TOL, 0.0))
        linear = dict(names=names, p0=p.copy(), lim=lim, J=J, r0=r.copy(), rows=rows, n_user=len(targets),
                      floors=floors, centre=centre, wn=wn, max_total=settings.max_total)
        lev, col = sensitivity(J, names)
        return OptResult(hist, True, "linearised", time.perf_counter() - t0, targets, list(variables), holds,
                         linear=linear, leverage=lev, collinear=col)
    lam = 1e-3
    lev, col = {}, []
    converged = target_max(r) <= 1.0
    message = "already within tolerance" if converged else ""
    try:
        for it in range(1, settings.max_iter + 1):
            if converged and not cont:
                break
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            lim = np.array([limit_for(var, pv, settings) for var, pv in zip(variables, p)])
            base = dict(values)
            base.update(zip(names, p))
            J = np.zeros((len(r), len(p)))
            for j in range(len(p)):
                h = settings.fd_fraction * lim[j]
                trial = dict(base)
                trial[names[j]] = p[j] + h
                out = evaluate(trial)
                if out is None:
                    trial[names[j]] = p[j] - h
                    out = evaluate(trial)
                    h = -h
                if out is None:
                    continue
                J[:, j] = (residuals(out) - r) / (h / lim[j])
            if it == 1:
                lev, col = sensitivity(J, names)
            if not np.any(J):
                message = "the targets do not respond to the chosen parameters"
                break
            Rn = norm_rows(p)
            R = np.concatenate([r, Rn])
            JR = np.vstack([J, np.diag(wn * lim / floors)]) if wn else J
            accepted = False
            rejected_meta = []
            rejected_art = set()
            for attempt in range(10):
                JtJ = JR.T @ JR
                u = -np.linalg.solve(JtJ + lam * max(np.trace(JtJ) / len(p), 1e-12) * np.eye(len(p)), JR.T @ R)
                clipped = False
                m = float(np.max(np.abs(u)))
                if m > 1.0:
                    u = u / m
                    clipped = True
                p_new = p + u * lim
                capped = np.clip(p_new, box_lo, box_hi)
                if np.any(capped != p_new):
                    clipped = True
                    p_new = capped
                    u = (p_new - p) / lim
                trial = dict(values)
                trial.update(zip(names, p_new))
                out = evaluate(trial)
                if out is not None:
                    r_new = residuals(out)
                    Rn_new = norm_rows(p_new)
                    if r_new @ r_new + Rn_new @ Rn_new < R @ R:
                        meta = [m_ for m_ in metastable(out) if m_[0] not in start_meta] \
                            if settings.reject_metastable else []
                        new_art = (artifacts(trial) - start_art) if (settings.reject_artifacts and not meta) else set()
                        if not meta and not new_art:
                            accepted = True
                            lam = max(lam / 3.0, 1e-9)
                            break
                        rejected_meta = meta
                        rejected_art = new_art
                lam *= 4.0
            if not accepted:
                if start_meta:
                    message = ("stopped: " + ", ".join(sorted(start_meta)) + " is already metastable at the current "
                               "values (another phase is more stable there), so it cannot be optimised as it is. "
                               "Map again, or pick the feature from a map made after choosing the parameters.")
                elif rejected_art:
                    message = ("stopped: every further step creates artifacts — " + "; ".join(sorted(rejected_art)) +
                               ". Lock or freeze the terms involved, or use a stronger norm.")
                elif rejected_meta:
                    message = ("stopped: every step toward the targets makes "
                               + ", ".join(f"{lab} metastable ({ph} more stable)" for lab, ph in rejected_meta)
                               + " — add that feature as a target or vary other parameters")
                elif np.all((np.abs(p - box_lo) < 1e-12 * np.abs(box_lo) + 1e-12) |
                            (np.abs(p - box_hi) < 1e-12 * np.abs(box_hi) + 1e-12) | (np.abs(u) < 1e-9)):
                    message = "stopped at the total-change cap (raise it to allow larger changes)"
                else:
                    message = "no further improvement (the targets cannot get closer with these parameters and limits)"
                break
            total_old = float(R @ R)
            p = p_new
            accept(out)
            r = r_new
            total_new = float(r @ r) + float(Rn_new @ Rn_new)
            notes = []
            if clipped:
                notes.append("step limited")
            share = (u ** 2) / max(float(u @ u), 1e-300)
            k_dom = int(np.argmax(share))
            if len(p) > 1 and share[k_dom] > 0.8:
                notes.append(f"step dominated by {variables[k_dom].name} ({share[k_dom] * 100:.0f}%): "
                             f"the other parameters barely move these targets")
            if settings.check_metastable and not settings.reject_metastable:
                for lab, ph in metastable(out):
                    notes.append(f"{lab} metastable: {ph} is more stable")
            if any(t.force for t in targets):
                notes.append(forced_note(out))
            hist.append(OptIteration(it, dict(zip(names, p)), pts(out), target_max(r), float(r[:n_t] @ r[:n_t]),
                                     clipped, "; ".join(notes), norm=float(np.sum(((p - centre) / floors) ** 2)),
                                     zpf_rms=zrms(out), thermo_rms=trms(out)))
            if progress:
                progress(hist[-1])
            what = " and ".join(x for x, on in (("ZPF data", fit_z), ("thermochemical data", fit_t),
                                                ("norm", bool(wn))) if on)
            if target_max(r) <= 1.0:
                converged = True
                message = (f"targets within tolerance after {it} iteration{'s' if it > 1 else ''}" if n_t else
                           f"{it} iteration{'s' if it > 1 else ''}")
                if cont:
                    message += f" (continuing while the {what} improve{'s' if ' and ' not in what else ''})"
                    if total_old - total_new <= 1e-3 * total_old:
                        message = (f"targets within tolerance; {what} minimised after {it} iterations" if n_t else
                                   f"{what} minimised after {it} iterations")
                        break
            elif cont:
                converged = False
        else:
            if not converged:
                message = f"stopped after {settings.max_iter} iterations (max |residual| {np.max(np.abs(r)):.3g} tolerances)"
            elif cont:
                message = (f"targets within tolerance; still improving after {settings.max_iter} iterations" if n_t
                           else f"stopped after {settings.max_iter} iterations (still improving)")
    finally:
        set_values({**values, **dict(zip(names, p))})
    if holds:
        message += f" — {len(holds)} other features held"
    return OptResult(hist, converged, message, time.perf_counter() - t0, targets, list(variables), holds,
                     leverage=lev, collinear=col)


HELD_LABEL = "other features (held)"


def _sweep(settings: OptSettings, variables, names, values, p0, cur, all_targets, fit, evaluate, residuals, accept,
           set_values, cancel) -> Dict:
    """Error vs value of one variable (settings.profile), every other parameter as it is: the cost the optimizer
    minimises (Σ r², residuals in tolerances, plus the norm) at evenly spaced values over ± profile_span
    per-iteration limits, then finer between the neighbours of the lowest one; split by target / held features /
    data.  Each value is solved from its neighbour's solution, outward from the current value; a value where a
    target cannot be solved is nan."""
    j = names.index(settings.profile)
    var = variables[j]
    lim = limit_for(var, p0[j], settings)
    n = max(int(settings.profile_steps), 3) | 1                     # odd: the current value is one of them
    grid = p0[j] + np.linspace(-1.0, 1.0, n) * settings.profile_span * lim
    grid[n // 2] = p0[j]
    groups = []                                                     # (label, residual slice)
    pos = 0
    for o, t in zip(cur[0], all_targets):
        k = len(_residuals(o[0], o[1], t))
        groups.append((HELD_LABEL if t.hold else target_label(t), slice(pos, pos + k)))
        pos += k
    if fit:
        n_th = len(cur[1][2])
        n_z = len(cur[1][0]) - n_th
        if n_z:
            groups.append(("ZPF data", slice(pos, pos + n_z)))
        if n_th:
            groups.append(("thermochemical data", slice(pos + n_z, pos + n_z + n_th)))
    labels = list(dict.fromkeys(lab for lab, _ in groups))
    floors = np.array([settings.floors.get(v.basis, OTHER_FLOOR) for v in variables])
    centre = p0.copy() if settings.norm_center == "start" else np.zeros_like(p0)
    wn2 = max(settings.norm_weight, 0.0)
    if wn2:
        labels.append("norm")
    got: Dict[float, Optional[Dict[str, float]]] = {}                # value -> {label: Σ r²} (None: unsolvable)

    def point(x: float):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        trial = dict(values)
        trial[names[j]] = float(x)
        try:
            out = evaluate(trial)
        except Cancelled:
            raise
        except Exception:
            out = None
        if out is None:
            got[float(x)] = None
            return
        rv = residuals(out)
        accept(out)
        row = {lab: 0.0 for lab in labels}
        for lab, sl in groups:
            row[lab] += float(rv[sl] @ rv[sl])
        if wn2:
            pv = p0.copy()
            pv[j] = x
            row["norm"] = wn2 * float(np.sum(((pv - centre) / floors) ** 2))
        got[float(x)] = row

    def total_of(x):
        r_ = got.get(float(x))
        return np.nan if r_ is None else sum(r_.values())

    mid = n // 2
    try:
        for i in list(range(mid, n)) + list(range(mid - 1, -1, -1)):
            if i == mid - 1:
                accept(cur)                                         # downward from the current state again
            point(grid[i])
        # a finer look between the neighbours of the lowest value (the minimum is rarely on the coarse grid)
        tots = np.array([total_of(x) for x in grid])
        if np.isfinite(tots).any():
            b = int(np.nanargmin(tots))
            lo, hi = grid[max(b - 1, 0)], grid[min(b + 1, n - 1)]
            fine = [x for x in np.linspace(lo, hi, 14)[1:-1] if float(x) not in got]
            accept(cur)
            for x in sorted(fine, key=lambda x: abs(x - p0[j])):
                point(x)
    finally:
        set_values(values)
    xs = np.array(sorted(got))
    total = np.array([total_of(x) for x in xs])
    parts = {lab: np.array([np.nan if got[float(x)] is None else got[float(x)][lab] for x in xs]) for lab in labels}
    return dict(name=var.name, label=var.label or var.name, values=xs, total=total, parts=parts,
                current=float(p0[j]), current_total=float(total_of(p0[j])), limit=float(lim))


def linear_step(lin: Dict, wanted: Dict[Tuple[int, str], float]):
    """Parameters for new wanted target values from the linear model of a live drag (microseconds).

    ``wanted`` maps (target index, "T" or x key) to its new value; rows not given keep their original target.
    Returns (parameter values {name: value}, predicted target quantities {(target index, key): value})."""
    J, r0, rows = lin["J"], lin["r0"].copy(), lin["rows"]
    for i, (ti, key, tol, t0) in enumerate(rows):
        if (ti, key) in wanted:
            r0[i] += (t0 - wanted[(ti, key)]) / tol
    n = J.shape[1]
    A, b = J, -r0
    if lin["wn"]:
        D = np.diag(lin["wn"] * lin["lim"] / lin["floors"])
        n0 = lin["wn"] * (lin["p0"] - lin["centre"]) / lin["floors"]
        A = np.vstack([J, D])
        b = np.concatenate([-r0, -n0])
    AtA = A.T @ A
    u = np.linalg.solve(AtA + 1e-6 * max(np.trace(AtA) / max(n, 1), 1e-12) * np.eye(n), A.T @ b)
    m = float(np.max(np.abs(u))) if n else 0.0
    if m > lin["max_total"]:
        u *= lin["max_total"] / m
    p = lin["p0"] + u * lin["lim"]
    pred_r = lin["r0"] + J @ u
    predicted = {}
    for i, (ti, key, tol, t0) in enumerate(rows):
        predicted[(ti, key)] = t0 + pred_r[i] * tol          # the quantity itself (target + residual × tol)
    return dict(zip(lin["names"], p.tolist())), predicted
