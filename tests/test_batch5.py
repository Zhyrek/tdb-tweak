"""Thermochemical data in the optimiser, dataset weights, reference values, tidy on save, property curves,
shortcut list."""
import json
import os

import numpy as np
import pytest

from tdb_tweak.engine import Engine, MapRequest
from tdb_tweak.optimize import OptSettings, Variable, optimize_invariant
from tdb_tweak.tdbmodel import ReferenceValues, TDBDocument

ROOT = os.path.dirname(os.path.dirname(__file__))
CUMG = os.path.join(ROOT, "examples", "Cu-Mg")
GEN = os.path.join(CUMG, "Cu-Mg-generated.tdb")
MCMC = os.path.join(CUMG, "Cu-Mg-mcmc.tdb")
REQ = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500, tstep=10, xstep=0.01)


@pytest.fixture(scope="module")
def gen():
    d = TDBDocument.from_file(GEN)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    return d, e


@pytest.fixture(scope="module")
def data():
    from tdb_tweak import thermo, zpf
    zd, _ = zpf.load_paths([os.path.join(CUMG, "zpf")])
    td, _ = thermo.load_paths([os.path.join(CUMG, "thermo"), os.path.join(CUMG, "activity")])
    return zd, td


def test_thermo_score_follows_parameter_edits(gen, data):
    from tdb_tweak.thermo import thermo_score
    d, e = gen
    v = d.parameter_values()
    s0 = thermo_score(e, REQ, v, data[1]).rms
    v["VV0021"] += 20000                                   # liquid L0, a
    assert thermo_score(e, REQ, v, data[1]).rms > s0 + 2     # (the cached models used to keep the first values)


def test_fitting_thermo_data_keeps_energies(gen, data):
    from tdb_tweak.thermo import thermo_score
    d, e = gen
    zd, td = data
    var = [Variable(s, r.basis) for s, r in {x.symbol: x for x in d.rows if x.kind == "VV"}.items()]
    v0 = d.parameter_values()
    out = {}
    for both in (False, True):
        res = optimize_invariant(e, REQ, v0, var, [], OptSettings(fit_zpf=True, zpf_data=zd, fit_thermo=both,
                                                                 thermo_data=td, max_iter=3))
        v = dict(v0)
        v.update(res.iterations[-1].values)
        out[both] = (res.iterations[-1].zpf_rms, thermo_score(e, REQ, v, td).rms)
        if both:
            assert res.iterations[-1].thermo_rms == pytest.approx(out[both][1], rel=1e-6)
    assert out[False][1] > 5 and out[True][1] < 3            # ZPF only wrecks the enthalpies; both keeps them
    assert out[True][0] < 500                                # and the diagram still fits


def test_dataset_weights(gen, data):
    from tdb_tweak.thermo import thermo_score
    from tdb_tweak.zpfscore import zpf_score
    d, e = gen
    zd, td = data
    assert sorted(x.file_weight for x in zd if x.file_weight != 1) == [10.0, 10.0]
    v = d.parameter_values()
    s = zpf_score(e, REQ, v, zd)
    big = max(zd, key=lambda x: s.per_dataset.get(x.path, (0, 0))[0])
    big.weight = 0.0                                          # left out of the score
    try:
        s0 = zpf_score(e, REQ, v, zd)
        assert s0.n < s.n and s0.rms < s.rms
    finally:
        big.weight = big.file_weight
    t1 = thermo_score(e, REQ, v, td)
    for x in td:
        x.weight *= 2
    try:
        assert thermo_score(e, REQ, v, td).rms == pytest.approx(2 * t1.rms, rel=1e-6)   # σ / weight
    finally:
        for x in td:
            x.weight = x.file_weight


def test_weighted_copy(tmp_path):
    from tdb_tweak.espei_export import weighted_copy
    src = os.path.join(CUMG, "zpf")
    files = sorted(os.listdir(src))
    a, b = os.path.join(src, files[0]), os.path.join(src, files[1])
    n = weighted_copy(src, str(tmp_path), {a: {"weight": 3.0, "enabled": True}, b: {"weight": 1.0, "enabled": False}})
    assert n == 2
    assert json.load(open(tmp_path / files[0]))["weight"] == 3.0
    assert json.load(open(tmp_path / files[1]))["disabled"] is True
    assert sorted(os.listdir(tmp_path)) == files


def test_reference_values_match_by_meaning():
    a, b = TDBDocument.from_file(GEN), TDBDocument.from_file(MCMC)
    R = ReferenceValues(a, b)
    # the two files number their VV symbols differently; the rows still match by phase, term and coefficient
    for r in a.rows:
        twin = next(x for x in b.rows if x.meaning() == r.meaning())
        assert R.value(r) == pytest.approx(b.value(twin))


def test_tidy_candidates_and_check(gen, data):
    from tdb_tweak import tidy
    d, e = gen
    rows = {r.symbol: r for r in d.rows if r.kind == "VV"}
    a = rows["VV0021"]                                         # liquid L0, a (J/mol)
    b = rows["VV0020"]                                         # liquid L0, b (J/mol/K)
    d.set_value(a, d.value(a) - 0.123456789)
    d.set_value(b, d.value(b) + 1.23456789e-4)
    try:
        c = dict((r.symbol, v) for r, v in tidy.candidates(d))
        assert set(c) == {"VV0021", "VV0020"}
        assert abs(c["VV0021"] - d.value(a)) <= 0.5 and abs(c["VV0020"] - d.value(b)) * 1000 <= 0.5
        assert len(f"{c['VV0021']:.10g}".lstrip("-").replace(".", "").rstrip("0")) <= 5
        v = d.parameter_values()
        changes = dict(c)
        changes["VV0019"] = v["VV0019"] + 5000                 # a "rounding" that would change the fit
        acc, n = tidy.check(e, [REQ], v, changes, zpf=data[0])
        assert set(acc) == {"VV0021", "VV0020"} and n < 10
    finally:
        d.set_value(a, d.original_value(a))
        d.set_value(b, d.original_value(b))


def test_property_curves(data):
    from tdb_tweak.thermo import plottable_outputs, property_curves
    d = TDBDocument.from_file(MCMC)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    assert "HM_MIX" in plottable_outputs(data[1], ["CU", "MG"])
    r = property_curves(e, REQ, d.parameter_values(), 1100.0, "HM_MIX", data[1])
    x, y = r["curves"]["LIQUID"]
    assert x[0] < 0.005 and x[-1] > 0.995 and abs(y[0]) < 100 and abs(y[-1]) < 100 and y.min() < -5000
    liq = [p for p in r["points"] if p[1] == "LIQUID"]
    assert len(liq) >= 20 and all(0 < p[2] < 1 for p in liq)


def test_shortcut_list_and_reference_column(qapp_window):
    w = qapp_window
    rows = w.shortcut_rows()
    assert any(what == "Keyboard Shortcuts" for _, _, what in rows)
    assert any("Alt" in k or "⌥" in k for _, k, _ in rows)
    w.open_tdb(GEN)
    w.set_reference(MCMC)
    assert w.params.model.columnCount() == 4
    w.stop_comparing()
    assert w.params.model.columnCount() == 3


@pytest.fixture
def qapp_window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("TDBTWEAK_SESSION_DIR", str(tmp_path))
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from tdb_tweak.app import MainWindow
    w = MainWindow()
    yield w
    w.runner.shutdown()
    w.pool.shutdown()
