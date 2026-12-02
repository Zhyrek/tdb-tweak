"""Diagram > Invariant Reactions: classification from the map, names, table rows, copying."""
import os

import numpy as np
import pytest

from tdb_tweak import reactions as R
from tdb_tweak.diagram import View
from tdb_tweak.engine import Engine, MapRequest
from tdb_tweak.tdbmodel import TDBDocument

ROOT = os.path.dirname(os.path.dirname(__file__))
GEN = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-generated.tdb")
ALCRNI = os.path.join(os.path.dirname(__file__), "alcrni.tdb")


def _map(path, req, edit=None):
    d = TDBDocument.from_file(path)
    vals = d.parameter_values()
    if edit:
        vals.update(edit)
    e = Engine()
    e.set_database(d.compute_text(), list(vals))
    return d, e, vals, e.run(req, vals)


def test_reaction_names():
    assert R.reaction_name(["LIQUID"], ["FCC_A1", "HCP_A3"]) == "eutectic"
    assert R.reaction_name(["LIQUID"], ["LIQUID#2", "FCC_A1"]) == "monotectic"
    assert R.reaction_name(["BCC_A2"], ["FCC_A1", "SIGMA"]) == "eutectoid"
    assert R.reaction_name(["BCC_A2"], ["LIQUID", "FCC_A1"]) == "metatectic"
    assert R.reaction_name(["LIQUID", "BCC_A2"], ["FCC_A1"]) == "peritectic"
    assert R.reaction_name(["BCC_A2", "SIGMA"], ["FCC_A1"]) == "peritectoid"
    assert R.reaction_name(["LIQUID", "LIQUID#2"], ["B2"]) == "syntectic"


def test_duplicates_are_merged():
    a = (["LIQUID", "B2", "B2#2"], np.array([0.2, 0.3, 0.4]), np.array([1200.0] * 3))
    b = (["LIQUID", "B2#2", "B2"], np.array([0.2, 0.4, 0.3]), np.array([1200.01] * 3))
    c = (["LIQUID", "B2", "B2#2"], np.array([0.2, 0.3, 0.4]), np.array([900.0] * 3))
    assert len(R.unique_invariants([a, b, c])) == 2


def test_copy_formats():
    heads, rows = ["A", "B"], [["x|y", "1"]]
    assert R.to_tsv(heads, rows) == "A\tB\nx|y\t1\n"
    assert R.to_markdown(heads, rows) == "| A | B |\n|---|---|\n| x\\|y | 1 |\n"


def test_cu_mg_reactions_and_delta_t():
    req = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500, tstep=10, xstep=0.01)
    d, e, vals, res = _map(GEN, req)
    cl = R.classify(e, req, vals, res)
    view = View(kind="binary", elements=("CU", "MG"), masses=d.masses())
    rows = R.rows(view, res, cl, None, "K")
    kinds = [r[0] for r in rows]
    assert kinds.count("eutectic") == 3 and kinds.count("congruent melting") == 2
    assert [float(r[2]) for r in rows] == sorted((float(r[2]) for r in rows), reverse=True)
    eut = next(r for r in rows if r[1] == "LIQUID → FCC_A1 + LAVES_C15")
    assert float(eut[2]) == pytest.approx(948.3, abs=0.5)
    _, _, _, ghost = _map(GEN, req, {"VV0021": vals["VV0021"] + 2000.0})      # a less stable liquid
    rows2 = R.rows(view, res, cl, ghost, "K")
    assert all(r[4] for r in rows2)                                          # every reaction matched
    assert float(next(r for r in rows2 if r[1] == eut[1])[4]) < 0           # the ghost's eutectic is hotter


def test_al_ni_peritectic_next_to_a_eutectic():
    # L + gamma -> gamma' at 1642.7 K, 0.9 K above L -> beta + gamma': the map's own lines decide
    req = MapRequest("binary", ("AL", "NI"), tmin=600, tmax=2200, tstep=10, xstep=0.01)
    d, e, vals, res = _map(ALCRNI, req)
    view = View(kind="binary", elements=("AL", "NI"), masses=d.masses())
    rows = R.rows(view, res, R.classify(e, req, vals, res), None, "K")
    by_T = {round(float(r[2])): r for r in rows}
    assert by_T[1643][0] == "peritectic" and by_T[1643][1].endswith("→ L12_FCC")
    assert by_T[1642][0] == "eutectic" and by_T[1642][1] == "LIQUID → B2 + L12_FCC"
    assert sum(1 for r in rows if round(float(r[2])) == 1218) == 1         # found three times, listed once


def test_ternary_section_rows():
    req = MapRequest("ternary", ("AL", "CR", "NI"), temperature=1273.0, xstep=0.02)
    d, e, vals, res = _map(ALCRNI, req)
    view = View(kind="ternary", elements=("AL", "CR", "NI"), masses=d.masses(), temperature=1273.0)
    rows = R.rows(view, res, None, None, "K")
    assert rows and all(r[0] == "three-phase field" and r[2] == "1273" for r in rows)
    assert all(r[3].count("Cr ") == 3 for r in rows)


def test_reactions_dialog(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("TDBTWEAK_SESSION_DIR", str(tmp_path))
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive
    from tdb_tweak.app import MainWindow
    w = MainWindow()
    try:
        w._confirm_discard = lambda: True
        w.open_tdb(GEN)
        req = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500, tstep=10, xstep=0.01)
        _, e, vals, res = _map(GEN, req)
        view = View(kind="binary", elements=("CU", "MG"), masses=w.doc.masses())
        dlg, heads, table = w._reactions_dialog(view, res, R.classify(e, req, vals, res))
        assert heads[2] == f"T ({w.t_unit.currentText()})" and len(heads) == 4      # no ghost: no ΔT column
        assert any(r[0] == "eutectic" for r in table)
        dlg.close()
    finally:
        w.runner.shutdown()
        w.pool.shutdown()
