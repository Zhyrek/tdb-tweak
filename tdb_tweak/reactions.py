"""Diagram ▸ Invariant Reactions: a table of the invariant reactions and congruent points of the current map.

Binary three-phase invariants are classified from two point equilibria at the middle phase's composition, just
above and just below the reaction: one phase above and two below is a eutectic-type reaction (the middle phase
decomposes on cooling), two above and one below a peritectic-type one (it forms on cooling).  The liquids among the
phases then name it (eutectic, monotectic, eutectoid, metatectic; peritectic, syntectic, peritectoid).  On a ternary
isothermal section the three-phase triangles are listed (the section has no reaction direction)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import units as U
from .optimize import reaction_text

HEADERS = ["Type", "Reaction", "T", "Compositions", "ΔT"]
STEPS_K = (0.3, 1.0, 3.0)     # fallback: how far above/below the reaction the classifying equilibria are taken


def is_liquid(phase: str) -> bool:
    p = phase.split("#")[0].upper()
    return p.startswith("LIQ") or p == "IONIC_LIQ"


def reaction_name(high: Sequence[str], low: Sequence[str]) -> str:
    """Name of a binary three-phase reaction from the phases stable above (high) and formed below (low)."""
    if len(high) == 1:                                       # one phase decomposes on cooling
        if is_liquid(high[0]):
            return "monotectic" if any(is_liquid(p) for p in low) else "eutectic"
        return "metatectic" if any(is_liquid(p) for p in low) else "eutectoid"
    n_liq = sum(1 for p in high if is_liquid(p))
    return {0: "peritectoid", 1: "peritectic"}.get(n_liq, "syntectic")


def _base(p: str) -> str:
    return p.split("#")[0]


def _outer_pair_side(res, xs: Sequence[float], names: Sequence[str], T: float, tol: float = 2e-3) -> int:
    """Which side of the invariant the two-phase region of the outer phases (names[0], names[2]) lies on, from the
    map itself: the boundary lines of that pair that start at the invariant point, and which way they run from it.
    > 0 above (peritectic-type), < 0 below (eutectic-type), 0 when the map does not tell."""
    x0, x2 = xs[0], xs[2]
    pair = sorted([_base(names[0]), _base(names[2])])
    votes = 0
    for b in getattr(res, "boundaries", []):
        if not b.partner or b.partner_x is None or len(b.x) < 2:
            continue
        if sorted([_base(b.phase), _base(b.partner)]) != pair:
            continue
        X, P, Y = (np.asarray(a, dtype=float) for a in (b.x, b.partner_x, b.y))
        lo, hi = np.minimum(X, P), np.maximum(X, P)
        at = np.flatnonzero((np.abs(Y - T) < 0.05) & (np.abs(lo - x0) < tol) & (np.abs(hi - x2) < tol))
        for k in at:
            for nb in (k - 1, k + 1):
                if 0 <= nb < len(Y) and abs(Y[nb] - T) > 0.01:
                    votes += int(np.sign(Y[nb] - T))
    return votes


def _count(engine, req, values, T: float, B: str, x: float) -> int:
    """Distinct phases at a point (composition sets of one phase at the same composition count once)."""
    seen = []
    for p, f, comp in engine.point(req, values, T, {B: x}):
        if f <= 1e-4:
            continue
        if not any(_base(p) == q and abs(comp[B] - xq) < 1e-3 for q, xq in seen):
            seen.append((_base(p), comp[B]))
    return len(seen)


def classify(engine, req, values: Dict[str, float], res) -> List[Tuple[Tuple[str, ...], str]]:
    """For each binary invariant of the map (names, xs, Ts): (phases stable above, type), or ((), "") when
    undecided.  The map's boundary lines decide; point equilibria just above and below the reaction at the middle
    phase's composition are the fallback."""
    B = req.elements[1]
    out = []
    for names, xs, ys in unique_invariants(res.invariants):
        order = np.argsort(np.asarray(xs, dtype=float))
        names = [names[i] for i in order]
        xs = [float(xs[i]) for i in order]
        T = float(np.mean(ys))
        got = ((), "")
        if xs[2] - xs[0] > 1e-6 and min(xs[1] - xs[0], xs[2] - xs[1]) > 1e-6:
            side = _outer_pair_side(res, xs, names, T)
            if side == 0 and engine is not None:
                for dT in STEPS_K:
                    try:
                        above = _count(engine, req, values, T + dT, B, xs[1])
                        below = _count(engine, req, values, T - dT, B, xs[1])
                    except Exception:
                        continue
                    if above == 1 and below >= 2:
                        side = -1
                    elif below == 1 and above >= 2:
                        side = 1
                    if side:
                        break
            if side < 0:
                got = ((names[1],), reaction_name([names[1]], [names[0], names[2]]))
            elif side > 0:
                got = ((names[0], names[2]), reaction_name([names[0], names[2]], [names[1]]))
        out.append(got)
    return out


def unique_invariants(invariants, tol_a: float = 1e-3, tol_b: float = 0.05):
    """The map's invariants without repeats (the mapper can find one reaction from several sides).  Binary:
    (names, x, T) compared within tol_a in x and tol_b K; ternary: (names, x(B), x(C)) within tol_a in both."""
    out = []

    def key(n, a, b):
        return sorted(zip((_base(p) for p in n), np.asarray(a, dtype=float), np.asarray(b, dtype=float)))

    for n, a, b in invariants:
        k = key(n, a, b)
        dup = False
        for n2, a2, b2 in out:
            k2 = key(n2, a2, b2)
            if [p for p, _, _ in k] == [p for p, _, _ in k2] and \
                    all(abs(u - w) < tol_a and abs(y - z) < tol_b for (_, u, y), (_, w, z) in zip(k, k2)):
                dup = True
                break
        if not dup:
            out.append((n, a, b))
    return out


def _binary_comp(view, x: float) -> str:
    A, B = view.elements
    v = float(U.binary_x_to_display(np.array([x]), A, B, view.masses, view.x_unit)[0])
    return f"{v:.4g}" if U.scale(view.x_unit) == 100.0 else f"{v:.4f}"


def _ternary_comp(view, b: float, c: float) -> str:
    A, B, C = view.elements
    d = U.x_to_display({A: 1 - b - c, B: b, C: c}, [A, B, C], view.masses, view.x_unit, [B, C])
    fmt = "{:.4g}" if U.scale(view.x_unit) == 100.0 else "{:.4f}"
    return f"{B.capitalize()} {fmt.format(float(d[B]))}, {C.capitalize()} {fmt.format(float(d[C]))}"


def _match_dT(names: Sequence[str], T: float, ghost: Sequence[Tuple[Sequence[str], float]]) -> Optional[float]:
    key = sorted(n.split("#")[0] for n in names)
    cands = [Tg for ng, Tg in ghost if sorted(n.split("#")[0] for n in ng) == key]
    if not cands:
        return None
    Tg = min(cands, key=lambda t: abs(t - T))
    return T - Tg if abs(T - Tg) < 200.0 else None


def rows(view, res, classes: Optional[List] = None, ghost=None, t_unit: str = "K") -> List[List[str]]:
    """Table rows [type, reaction, T, compositions, ΔT] of a binary map or a ternary isothermal section, hottest
    first; ``classes`` from classify (binary), ``ghost`` the checkpoint/reference map (for ΔT)."""
    items = []
    if view.kind == "binary":
        gh = [] if ghost is None else \
            [(list(n), float(np.mean(ys))) for n, xs, ys in ghost.invariants] + \
            [(list(c.phases), float(c.T)) for c in getattr(ghost, "congruent", [])]
        for k, (names, xs, ys) in enumerate(unique_invariants(res.invariants)):
            T = float(np.mean(ys))
            order = np.argsort(np.asarray(xs, dtype=float))
            ns = [names[i] for i in order]
            high, kind = classes[k] if classes and k < len(classes) else ((), "")
            text = reaction_text(ns, high) if high else " + ".join(ns)
            comp = "; ".join(f"{n} {_binary_comp(view, float(xs[i]))}" for n, i in zip(ns, order))
            items.append((T, kind or "invariant (three phases)", text, comp, _match_dT(ns, T, gh)))
        for c in getattr(res, "congruent", []):
            ph = list(c.phases)
            liq = [p for p in ph if is_liquid(p)]
            if liq:
                kind, text = "congruent melting", f"{liq[0]} → {[p for p in ph if p != liq[0]][0]}"
            else:
                kind, text = "congruent transformation", " = ".join(ph)
            items.append((float(c.T), kind, text, _binary_comp(view, float(c.x)),
                          _match_dT(ph, float(c.T), gh)))
    elif view.kind == "ternary":
        T = float(res.request.temperature)
        for names, xb, xc in unique_invariants(res.invariants, tol_b=1e-3):
            comp = "; ".join(f"{n} ({_ternary_comp(view, float(b), float(c))})" for n, b, c in zip(names, xb, xc))
            items.append((T, "three-phase field", " + ".join(names), comp, None))
    items.sort(key=lambda t: -t[0])
    out = []
    for T, kind, text, comp, dT in items:
        out.append([kind, text, f"{float(U.t_from_K(T, t_unit)):.6g}", comp, "" if dT is None else f"{dT:+.3g}"])
    return out


def to_tsv(headers: Sequence[str], table: Sequence[Sequence[str]]) -> str:
    return "\n".join("\t".join(r) for r in [list(headers)] + [list(r) for r in table]) + "\n"


def to_markdown(headers: Sequence[str], table: Sequence[Sequence[str]]) -> str:
    esc = [[c.replace("|", "\\|") for c in r] for r in [list(headers)] + [list(r) for r in table]]
    lines = ["| " + " | ".join(esc[0]) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in esc[1:]]
    return "\n".join(lines) + "\n"
