"""Targets stay on their isothermal section, images per section, A/B comparison, forced tie triangles, and the
order-disorder parameter fix."""
import os

import numpy as np
import pytest

from tdb_tweak.engine import Engine, MapRequest
from tdb_tweak.tdbmodel import TDBDocument

ALCRNI = os.path.join(os.path.dirname(__file__), "alcrni.tdb")
COMPS = ("AL", "CR", "NI", "VA")
# B2 at x(Cr) = 0.684 (disordered: both sublattices alike), 1600 K
B2_DOF = np.array([[1.0, 101325.0, 1600.0, 0.316, 0.684, 0.0, 0.0, 0.316, 0.684, 0.0, 0.0]])


def _b2_energy(doc, values):
    e = Engine()
    e.set_database(doc.compute_text(), list(doc.parameter_values()))
    models, prf = e._models(COMPS, ("B2",), values)
    prf.update_parameters({k: float(values[k]) for k in e.param_names})
    out = np.zeros(1)
    prf["B2"].obj_2d(out, np.ascontiguousarray(B2_DOF))
    return float(out[0])


def test_disordered_part_parameters_reach_the_ordered_phase():
    # B2's disordered part is BCC_A2: a symbolic BCC_A2 coefficient used to keep its placeholder (0) inside B2
    plain = TDBDocument.from_file(ALCRNI)
    g0 = _b2_energy(plain, plain.parameter_values())
    d = TDBDocument.from_file(ALCRNI)
    r = next(x for x in d.rows if x.kind == "COEF" and x.phase == "BCC_A2" and x.meaning().endswith("L0(AL,CR), a"))
    d.live.add(r.rid)
    vals = d.parameter_values()
    assert _b2_energy(d, vals) == pytest.approx(g0, abs=1e-6)
    vals[r.symbol] += 10000.0                              # an edit now changes B2 too (x(Al)·x(Cr)·10000)
    assert _b2_energy(d, vals) - g0 == pytest.approx(0.316 * 0.684 * 10000.0, rel=1e-3)


def test_targets_keep_their_section():
    from tdb_tweak.optui import _distance, home_T, on_section
    req = MapRequest("ternary", ("AL", "CR", "NI"), temperature=1273.0)
    e = dict(kind="tietriangle", names=["A", "B", "C"], T=1273.0, want_T=1273.0, elements=["AL", "CR", "NI"],
             req=req, cur_x={"A|CR": 0.1, "A|NI": 0.1, "B|CR": 0.5, "B|NI": 0.1, "C|CR": 0.1, "C|NI": 0.5})
    other = dict(e, T=1283.0, req=None)                    # the same triangle on the neighbouring section
    assert home_T(e) == 1273.0 and on_section(e, 1273.0) and not on_section(e, 1283.0)
    assert not np.isfinite(_distance(e, other))
    assert _distance(e, dict(e)) == 0.0
    assert not np.isfinite(_distance(e, dict(e, elements=["AL", "CR", "FE"])))


def test_ternary_images_belong_to_one_section():
    from tdb_tweak.app import MainWindow
    from tdb_tweak.calibration import Calibration
    from tdb_tweak.diagram import View
    c = Calibration("x.png", kind="ternary", elements=["AL", "CR", "NI"], section_T_K=1273.15)
    assert Calibration.from_dict(c.to_dict()).section_T_K == 1273.15
    view = lambda T: View(kind="ternary", elements=("AL", "CR", "NI"), temperature=T)
    assert MainWindow._image_on_view(c, view(1273.15))
    assert not MainWindow._image_on_view(c, view(1373.15))
    c.section_T_K = None                                    # older calibrations: every section
    assert MainWindow._image_on_view(c, view(1373.15))


def test_ab_toggle_reuses_the_drawn_figure():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from tdb_tweak.abcompare import ABToggle
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    img = ax.imshow(np.zeros((4, 4, 3)), extent=(0, 1, 0, 1))
    line, = ax.plot([0, 1], [0, 1])
    draws = []
    canvas.mpl_connect("draw_event", lambda ev: draws.append(1))
    ab = ABToggle(fig, canvas)
    canvas.draw()
    assert ab.cycle() == "image" and img.get_visible() and not line.get_visible()
    assert ab.cycle() == "tdb" and not img.get_visible() and line.get_visible()
    assert ab.cycle() == "both" and img.get_visible() and line.get_visible()
    n = len(draws)
    for _ in range(6):                                      # every mode has been shown: no more rendering
        ab.cycle()
    assert len(draws) == n
    canvas.draw()                                           # anything else redraws: the bitmaps are dropped
    assert list(ab._bitmaps) == [ab.mode]
    img.remove()
    ab.apply()
    assert ab.cycle() is None and ab.mode == "both"         # nothing to compare with


def test_forced_tie_triangle_brings_back_a_vanished_one():
    from tdb_tweak.optimize import InvariantTarget, OptSettings, Variable, optimize_invariant
    d = TDBDocument.from_file(ALCRNI)
    for r in d.rows:
        if r.kind == "COEF" and r.phase in ("LIQUID", "B2", "BCC_A2") and len(r.elements) >= 2:
            d.live.add(r.rid)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    req = MapRequest("ternary", ("AL", "CR", "NI"), temperature=1273, xstep=0.02)
    v0 = d.parameter_values()
    corners = {"B2": (0.022, 0.395), "B2#2": (0.486, 0.005), "LIQUID": (0.128, 0.16)}    # on the map at v0

    def liquid_triangles(vals):
        return [sorted(n) for n, _, _ in e.run(req, vals).invariants if "LIQUID" in n]

    v1 = dict(v0)
    v1["TWKC00021"] = -40000.0                              # BCC_A2 L0(Al,Cr): the triangle is gone (B2+L12+liquid)
    assert ["B2", "B2#2", "LIQUID"] not in liquid_triangles(v1)
    want = {f"{n}|{el}": c[i] for n, c in corners.items() for i, el in enumerate(("CR", "NI"))}
    tgt = InvariantTarget(tuple(corners), 1273, x_target=want, kind="tietriangle", corners_guess=corners,
                          force=True, x_tol=0.01)
    var = [Variable(s, "const") for s in ("TWKC00021", "TWKC00000", "TWKC00036", "TWKC00037")]
    res = optimize_invariant(e, req, v1, var, tgt, OptSettings(max_iter=8))
    assert "more stable" in res.iterations[0].note          # it started metastable
    assert res.converged and res.iterations[-1].note.endswith("stable"), res.message
    vals = dict(v1)
    vals.update(res.iterations[-1].values)
    assert vals["TWKC00021"] < -50000                       # back near the original -54900
    assert ["B2", "B2#2", "LIQUID"] in liquid_triangles(vals)


CUMG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "Cu-Mg", "Cu-Mg-mcmc.tdb")


def test_forced_binary_eutectic_replaces_the_laves_phase():
    # Cu-Mg has L -> FCC + Laves and L -> Laves + CuMg2; force L -> FCC + CuMg2 at 820 K instead
    from tdb_tweak.optimize import InvariantTarget, OptSettings, Variable, optimize_invariant
    d = TDBDocument.from_file(CUMG)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    req = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500, tstep=5, xstep=0.01)
    v0 = d.parameter_values()
    corners = {"FCC_A1": (0.08,), "LIQUID": (0.45,), "CUMG2": (0.667,)}
    tgt = InvariantTarget(tuple(corners), 820, T_target=820, x_target={"FCC_A1": 0.08, "LIQUID": 0.45},
                          corners_guess=corners, force=True, high=("LIQUID",), T_tol=2, x_tol=0.005)
    var = [Variable(s, b) for s, b in (("VV0010", "const"), ("VV0021", "const"), ("VV0019", "const"),
                                       ("VV0005", "const"), ("VV0011", "T"))]
    res = optimize_invariant(e, req, v0, var, tgt, OptSettings(max_iter=10))
    assert "LAVES_C15" in res.iterations[0].note and "more stable" in res.iterations[0].note
    assert res.converged and res.iterations[-1].note.endswith("stable"), res.message
    vals = dict(v0)
    vals.update(res.iterations[-1].values)
    inv = {tuple(sorted(n)): (dict(zip(n, xs)), float(np.mean(ys))) for n, xs, ys in e.run(req, vals).invariants}
    x, T = inv[("CUMG2", "FCC_A1", "LIQUID")]
    assert T == pytest.approx(820, abs=3) and x["LIQUID"] == pytest.approx(0.45, abs=0.01)
    assert x["FCC_A1"] == pytest.approx(0.08, abs=0.01)


def test_four_phase_reaction_type_and_direction():
    # Al-Cr-Ni: the ternary eutectic L -> gamma (L12_FCC) + beta (B2) + alpha-Cr (B2#2) near 1556 K
    from tdb_tweak.optimize import InvariantTarget, OptSettings, Variable, optimize_invariant
    d = TDBDocument.from_file(ALCRNI)
    for r in d.rows:
        if r.kind == "COEF" and r.phase in ("LIQUID", "B2", "BCC_A2") and len(r.elements) >= 2:
            d.live.add(r.rid)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    req = MapRequest("ternary", ("AL", "CR", "NI"), temperature=1575, xstep=0.04)
    corners = {"LIQUID": (0.33, 0.48), "L12_FCC": (0.39, 0.505), "B2": (0.13, 0.54), "B2#2": (0.80, 0.15)}
    var = [Variable(s, "const") for s in ("TWKC00000", "TWKC00012", "TWKC00021", "TWKC00023")]

    def run(high, T=None, n=0):
        tgt = InvariantTarget(tuple(corners), 1575, T_target=T, x_target={f"{p}|{el}": None for p in corners
                                                                          for el in ("CR", "NI")},
                              kind="invariant4", corners_guess=corners, force=True, high=high, T_tol=2.0)
        return optimize_invariant(e, req, d.parameter_values(), var, tgt, OptSettings(max_iter=n))

    it = run(("LIQUID",)).iterations[0]                        # class I as it is: found, stable, right way round
    assert it.T == pytest.approx(1556.2, abs=0.5) and it.note.endswith("stable")
    assert it.x["B2|NI"] == pytest.approx(0.552, abs=0.01) and it.x["B2#2|CR"] == pytest.approx(0.799, abs=0.01)
    assert "runs the other way" in run(("L12_FCC", "B2", "B2#2")).iterations[0].note     # class III
    assert "not on their sides" in run(("LIQUID", "B2#2")).iterations[0].note           # class II
    res = run(("LIQUID",), T=1600.0, n=4)                     # move it to 1600 K
    assert res.converged and abs(res.iterations[-1].T - 1600) < 2 and res.iterations[-1].note.endswith("stable")


def test_forced_reaction_at_a_given_point():
    # T and compositions given: evaluated at that point (no four-phase solve needed); checked with the exact solver
    from tdb_tweak.optimize import InvariantTarget, OptSettings, Variable, optimize_invariant, point_mode
    d = TDBDocument.from_file(ALCRNI)
    for r in d.rows:
        if r.kind == "COEF" and r.phase in ("LIQUID", "B2", "BCC_A2") and len(r.elements) >= 2:
            d.live.add(r.rid)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    req = MapRequest("ternary", ("AL", "CR", "NI"), temperature=1575, xstep=0.04)
    want = {"LIQUID": (0.30, 0.51), "L12_FCC": (0.364, 0.504), "B2": (0.164, 0.545), "B2#2": (0.685, 0.261)}
    xt = {f"{n}|{el}": c[i] for n, c in want.items() for i, el in enumerate(("CR", "NI"))}
    var = [Variable(s, "const") for s in ("TWKC00000", "TWKC00012", "TWKC00021", "TWKC00023")]
    tgt = InvariantTarget(tuple(want), 1575, T_target=1600.0, x_target=xt, kind="invariant4", corners_guess=want,
                          force=True, high=("LIQUID",))
    assert point_mode(tgt)
    res = optimize_invariant(e, req, d.parameter_values(), var, tgt, OptSettings(max_iter=6))
    assert res.converged and "on a common tangent, stable" in res.iterations[-1].note, res.message
    vals = d.parameter_values()
    vals.update(res.iterations[-1].values)
    free = InvariantTarget(tuple(want), 1600, x_target={k: None for k in xt}, kind="invariant4", corners_guess=want,
                           force=True, high=("LIQUID",))
    it = optimize_invariant(e, req, vals, var, free, OptSettings(max_iter=0)).iterations[0]
    assert it.T == pytest.approx(1600, abs=1.0)
    for k, val in xt.items():
        assert it.x[k] == pytest.approx(val, abs=0.006)
    # handles not arranged as the reaction (the liquid outside the others' triangle): a clear message
    bad = dict(xt, **{"LIQUID|CR": 0.9, "LIQUID|NI": 0.05})
    with pytest.raises(ValueError, match="not placed as that reaction"):
        optimize_invariant(e, req, d.parameter_values(), var,
                           InvariantTarget(tuple(want), 1575, T_target=1600.0, x_target=bad, kind="invariant4",
                                           corners_guess=want, force=True, high=("LIQUID",)), OptSettings(max_iter=0))


def test_reaction_side_check():
    from tdb_tweak.optui import _sides_ok
    assert _sides_ok([[0.5], [0.1], [0.9]], [True, False, False])          # eutectic: liquid between
    assert not _sides_ok([[0.95], [0.1], [0.9]], [True, False, False])
    pts = [[0.3, 0.3], [0.1, 0.1], [0.6, 0.1], [0.1, 0.6]]
    assert _sides_ok(pts, [True, False, False, False])                       # class I: inside the triangle
    assert not _sides_ok(pts, [True, True, False, False])
    quad = [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]                  # diagonals 0-1 and 2-3
    assert _sides_ok(quad, [True, True, False, False]) and not _sides_ok(quad, [True, False, True, False])
