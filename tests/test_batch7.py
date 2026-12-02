"""Projects keep the optimizer state and marked points; variables on a TDB without VV symbols; artifact checks;
parameter sensitivity; the clean (inlined) TDB export."""
import json
import os

import numpy as np
import pytest

from tdb_tweak.engine import MapRequest

ROOT = os.path.dirname(os.path.dirname(__file__))
GEN = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-generated.tdb")
ALCRNI = os.path.join(os.path.dirname(__file__), "alcrni.tdb")


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("TDBTWEAK_SESSION_DIR", str(tmp_path))
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive
    from tdb_tweak.app import MainWindow
    w = MainWindow()
    w._confirm_discard = lambda: True
    yield w
    w.runner.shutdown()
    w.pool.shutdown()


def test_jsoncodec_round_trip():
    from tdb_tweak.jsoncodec import decode, encode
    e = {"kind": "invariant4", "names": ["A", "B"], "high": ("A",), "req": MapRequest("ternary", ("AL", "CR", "NI")),
         "arr": np.array([1.0, 2.0]), "x": np.float64(0.5), "s": {"Q"}}
    back = decode(json.loads(json.dumps(encode(e))))
    assert back["req"] == e["req"] and back["high"] == ("A",) and back["s"] == {"Q"}
    assert isinstance(back["arr"], np.ndarray) and back["x"] == 0.5 and type(back["x"]) is float


def test_project_keeps_targets_variables_settings_and_marks(win, tmp_path):
    from PyQt6.QtCore import Qt
    w = win
    w.open_tdb(GEN)
    req = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500)
    w.opt.entries = [dict(kind="invariant", names=["LIQUID", "CUMG2", "FCC_A1"], T=820.0, want_T=830.0,
                          elements=["CU", "MG"], req=req, cur_x={"LIQUID": 0.6, "CUMG2": 0.667, "FCC_A1": 0.05}, want_x={"LIQUID": 0.62},
                          use_T=True, use_x={"LIQUID": True}, high=("LIQUID",), force=True)]
    vv = [r for r in w.doc.rows if r.kind == "VV"][:3]
    w.opt._set_variable_rows(vv)
    w.opt.panel.var_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    w.opt.panel.var_table.item(2, 3).setText("500")
    w.opt.panel.t_tol.setValue(2.5)
    w.opt.panel.fit_zpf.setChecked(True)
    w.opt.panel.norm.setCurrentText("1")
    w.mark_point(800.0, {"MG": 0.3}, "LIQUID", "FCC_A1")
    path = str(tmp_path / "p.tdbtweak")
    with open(path, "w") as f:
        json.dump(w.project_dict(), f)

    w.opt.entries, w.zpf = [], []
    w.opt.panel.t_tol.setValue(1.0)
    w.opt.panel.fit_zpf.setChecked(False)
    w.open_project(path)
    e = w.opt.entries[0]
    assert e["req"] == req and e["high"] == ("LIQUID",) and e["want_x"] == {"LIQUID": 0.62} and e["force"]
    p = w.opt.panel
    assert [r.symbol for r in p._rows] == [r.symbol for r in vv]
    assert p.var_table.item(1, 0).checkState() == Qt.CheckState.Unchecked and p.var_table.item(2, 3).text() == "500"
    assert p.t_tol.value() == 2.5 and p.fit_zpf.isChecked() and p.norm.currentText() == "1"
    marked = [z for z in w.zpf if getattr(z, "marked", False)]
    assert len(marked) == 1 and marked[0].tielines[0].T == 800.0
    assert marked[0].tielines[0].vertices[0].phase == "LIQUID"


def test_rows_shown_uses_coefficients_without_vv(win):
    w = win
    w.open_tdb(ALCRNI, ["AL", "NI"])
    assert not any(r.kind == "VV" for r in w.doc.rows)
    w.opt.fill_variables(selection=False, auto=True)          # automatic: only a hint, nothing made live
    assert not w.opt.panel._rows and not w.doc.live
    w.opt.fill_variables(selection=False)                     # the button: the coefficients shown
    assert w.opt.panel._rows and all(r.kind == "COEF" for r in w.opt.panel._rows)


CP_TDB = """\
ELEMENT VA VACUUM 0 0 0 !
ELEMENT A FCC_A1 10.0 0 0 !
ELEMENT B FCC_A1 20.0 0 0 !
FUNCTION VV0000 1 0; 10000 N !
PHASE LIQUID % 1 1 !
CONSTITUENT LIQUID :A,B: !
PARAMETER G(LIQUID,A;0) 1 -30*T*LN(T); 10000 N !
PARAMETER G(LIQUID,B;0) 1 -30*T*LN(T); 10000 N !
PARAMETER L(LIQUID,A,B;0) 1 VV0000*T*LN(T); 10000 N !
PARAMETER L(LIQUID,A,B;1) 298.15 -1000+2*T; 1000 Y -1000+2*T; 3000 N !
"""


def _engine(doc):
    from tdb_tweak.engine import Engine
    e = Engine()
    vals = doc.parameter_values()
    e.set_database(doc.compute_text(), list(vals))
    return e, vals


def test_negative_heat_capacity_is_found():
    from tdb_tweak.artifacts import heat_capacity_findings
    from tdb_tweak.tdbmodel import TDBDocument
    doc = TDBDocument(CP_TDB)
    e, vals = _engine(doc)
    comps = ("A", "B", "VA")

    def find(c):
        v = dict(vals, VV0000=c)
        models, prf = e._models(comps, ("LIQUID",), v)
        prf.update_parameters({k: float(v[k]) for k in e.param_names})
        return heat_capacity_findings(models, prf, ("LIQUID",), t_max=3000.0)

    assert find(0.0) == []                          # Cp = 30 J/mol/K everywhere
    f = find(200.0)                                 # mixed: Cp = 30 - 0.25·200 = -20 J/mol/K
    assert len(f) == 1 and "LIQUID" in f[0].text and "mixed" in f[0].text
    assert "-20" in f[0].text


def test_jump_between_temperature_ranges():
    from tdb_tweak.artifacts import continuity_findings
    from tdb_tweak.tdbmodel import TDBDocument
    doc = TDBDocument(CP_TDB)
    assert continuity_findings(doc, ["A", "B"]) == []
    r = next(x for x in doc.rows if x.kind == "COEF" and x.pname is not None and x.n_ranges == 2
             and x.range_index == 0 and x.basis == "const")
    doc.set_value(r, doc.value(r) + 500.0)
    f = continuity_findings(doc, ["A", "B"])
    assert len(f) == 1 and "1000 K" in f[0].text and "500" in f[0].text


def test_ternary_scan_covers_the_edges():
    from tdb_tweak.artifacts import _grid
    g = _grid(["A", "B", "C"], 0.1)
    assert any(p["C"] < 1e-5 for p in g) and any(p["B"] < 1e-5 for p in g)
    assert any(abs(p["B"] + p["C"] - 1) < 1e-5 for p in g)


def test_sensitivity_finds_dead_and_collinear_parameters():
    from tdb_tweak.optimize import sensitivity
    J = np.array([[1.0, 2.0, 0.0, 0.001],
                  [0.5, 1.01, 1.0, 0.0],
                  [0.0, 0.0, 0.2, 0.0]])
    lev, col = sensitivity(J, ["a", "b", "c", "d"])
    assert lev["a"] == pytest.approx(np.hypot(1.0, 0.5)) and lev["d"] == pytest.approx(0.001)
    assert [(x, y) for x, y, _ in col] == [("a", "b")]          # d is too weak to count; c is independent


def test_clean_export_inlines_vv_symbols():
    from tdb_tweak.cleanexport import compare
    from tdb_tweak.tdbmodel import TDBDocument
    d = TDBDocument.from_file(GEN)
    d.set_value(next(r for r in d.rows if r.symbol == "VV0005"), -15000.5)
    d.set_value(next(r for r in d.rows if r.symbol == "VV0004"), 0.0)          # FCC L0 b: the term disappears
    text, removed = d.render_inlined()
    assert removed == len(d.vvdefs) and "VV0" not in text
    line = next(x for x in text.splitlines() if x.startswith("PARAMETER L(FCC_A1,CU,MG;0)"))
    assert "-15000.5" in line and "*T" not in line
    assert "-34437.6+11.4282*T" in text
    diff, _ = compare(d.render(), text, ["CU", "MG"])
    assert diff < 1e-6
    again = TDBDocument(text)                       # still a valid TDB for the editor
    assert not again.vvdefs and not again.warnings


def test_clean_export_keeps_a_range_that_becomes_zero():
    from tdb_tweak.tdbmodel import TDBDocument
    d = TDBDocument(CP_TDB)
    text, removed = d.render_inlined()              # VV0000 = 0: L0 is just "0"
    assert removed == 1 and "PARAMETER L(LIQUID,A,B;0) 1 0; 10000 N !" in text


def test_export_clean_tdb_from_the_window(win, tmp_path):
    win.open_tdb(GEN)
    out = str(tmp_path / "clean.tdb")
    assert win.export_clean_tdb(out)
    assert "FUNCTION VV" not in open(out).read()


def test_probe_lists_how_far_other_phases_are():
    from tdb_tweak.engine import Engine
    from tdb_tweak.tdbmodel import TDBDocument
    d = TDBDocument.from_file(GEN)
    vals = d.parameter_values()
    e = Engine()
    e.set_database(d.compute_text(), list(vals))
    req = MapRequest("binary", ("CU", "MG"))
    stable, others = e.point(req, vals, 900.0, {"MG": 0.3}, dormant=True)
    assert {p for p, _, _ in stable} == {"FCC_A1", "LAVES_C15"}
    names = [p for p, _, _ in others]
    assert "LIQUID" in names and "CUMG2" in names and "FCC_A1" not in names
    dfs = [df for _, df, _ in others]
    assert dfs == sorted(dfs) and all(df >= 0 for df in dfs)
    assert e.point(req, vals, 900.0, {"MG": 0.3}) == stable          # the plain call is unchanged


def test_ternary_pointer_readout():
    from tdb_tweak import units as U
    from tdb_tweak.diagram import View, ternary_coord_text
    view = View(kind="ternary", elements=("AL", "CR", "NI"))
    x, y = U.tri_to_xy(0.25, 0.35)
    assert ternary_coord_text(view, float(x), float(y)) == "Al 40.0, Cr 25.0, Ni 35.0 at.%"
    assert ternary_coord_text(view, -0.5, 0.0) == ""


HOT_TDB = """\
ELEMENT VA VACUUM 0 0 0 !
ELEMENT A GRAPH 10.0 0 0 !
ELEMENT B BAD 20.0 0 0 !
PHASE LIQUID % 1 1 !
CONSTITUENT LIQUID :A,B: !
PARAMETER G(LIQUID,A;0) 1 -40*T*LN(T); 10000 N !
PARAMETER G(LIQUID,B;0) 1 -40*T*LN(T); 10000 N !
PHASE GRAPH % 1 1 !
CONSTITUENT GRAPH :A: !
PARAMETER G(GRAPH,A;0) 1 -40*T*LN(T)+10*T-48000; 10000 N !
PHASE BAD % 2 1 1 !
CONSTITUENT BAD :A:B: !
PARAMETER G(BAD,A:B;0) 1 -80*T*LN(T)-200000; 10000 N !
"""


def test_high_melting_element_is_not_an_artifact():
    # A's solid (GRAPH) melts at 4800 K, like graphite: expected at 4000 K near pure A; the AB compound BAD never
    # melts: an artifact
    from tdb_tweak.artifacts import scan
    from tdb_tweak.tdbmodel import TDBDocument
    doc = TDBDocument(HOT_TDB)
    e, vals = _engine(doc)
    f = scan(e, ["A", "B"], vals)
    warn = [x.text for x in f if x.severity == "warning"]
    notes = [x.text for x in f if x.severity == "note"]
    assert any(t.startswith("BAD is stable at 4000 K") for t in warn)
    assert not any(t.startswith("GRAPH") for t in warn)
    assert any("A is still solid on its own at 4000 K" in t for t in notes)
