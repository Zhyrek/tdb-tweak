"""Error vs value of one optimizer parameter (Optimize ▸ right-click a parameter), and the main window fitting a
1920×1080 screen."""
import os
import time

import numpy as np
import pytest

from tdb_tweak.engine import Engine, MapRequest
from tdb_tweak.optimize import HELD_LABEL, InvariantTarget, OptSettings, Variable, optimize_invariant
from tdb_tweak.tdbmodel import TDBDocument

ROOT = os.path.dirname(os.path.dirname(__file__))
CUMG = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-mcmc.tdb")
GEN = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-generated.tdb")
REQ = MapRequest("binary", ("CU", "MG"), tmin=500, tmax=1500, tstep=10, xstep=0.01)
PHASES = ("LAVES_C15", "LIQUID", "FCC_A1")


@pytest.fixture(scope="module")
def setup():
    d = TDBDocument.from_file(CUMG)
    e = Engine()
    e.set_database(d.compute_text(), list(d.parameter_values()))
    variables = {r.symbol: Variable(r.symbol, r.basis, r.meaning()) for r in d.rows if r.kind == "VV"}
    return d, e, variables


def test_profile_sweeps_one_parameter_and_finds_a_lower_error(setup):
    d, e, variables = setup
    vals = d.parameter_values()
    tgt = InvariantTarget(PHASES, 1004.84, T_target=990.0)
    s = OptSettings(profile="VV0011", hold_others=True)
    res = optimize_invariant(e, REQ, vals, [variables["VV0011"]], tgt, s)
    pr = res.profile
    xs, tot = pr["values"], pr["total"]
    assert np.all(np.diff(xs) > 0) and pr["current"] in xs
    assert xs[0] == pytest.approx(vals["VV0011"] - pr["limit"]) and xs[-1] == pytest.approx(vals["VV0011"] + pr["limit"])
    assert len(xs) > s.profile_steps                                    # the finer look around the minimum
    assert pr["current_total"] == pytest.approx(((1004.84 - 990.0) / 1.0) ** 2, rel=0.05)
    i = int(np.nanargmin(tot))
    assert tot[i] < 0.2 * pr["current_total"]                          # one parameter can move this eutectic 15 K
    assert HELD_LABEL in pr["parts"] and any("LIQUID" in k for k in pr["parts"] if k != HELD_LABEL)
    ok = np.isfinite(tot)
    assert np.allclose(tot[ok], sum(np.asarray(v)[ok] for v in pr["parts"].values()))
    # the engine is left at the values it was given
    again = optimize_invariant(e, REQ, vals, [variables["VV0011"]], tgt, OptSettings(profile="VV0011", profile_steps=3))
    assert again.profile["current_total"] == pytest.approx(pr["current_total"], rel=1e-6)


def test_barely_acting_parameter_gives_a_flat_profile(setup):
    d, e, variables = setup
    tgt = InvariantTarget(PHASES, 1004.84, T_target=990.0)
    pr = optimize_invariant(e, REQ, d.parameter_values(), [variables["VV0006"]], tgt,
                            OptSettings(profile="VV0006", profile_steps=7)).profile
    tot = pr["total"][np.isfinite(pr["total"])]
    assert np.ptp(tot) < 0.01 * tot.mean()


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
    for pw in list(w._plot_windows):
        pw.close()
    w.runner.shutdown()
    w.pool.shutdown()
    # delete the window now (not whenever the garbage collector gets to it, possibly inside a later test's event
    # loop)
    from PyQt6.QtCore import QCoreApplication, QEvent
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    QApplication.processEvents()


def _wait(cond, timeout=180):
    from PyQt6.QtWidgets import QApplication
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.02)
    return cond()


def test_window_fits_a_1920_screen(win):
    win.open_tdb(GEN)
    win.tabs.setCurrentWidget(win.opt.panel)
    assert win.minimumSizeHint().width() <= 1800
    assert win.params_dock.toggleViewAction().text() and win.overlays_dock.toggleViewAction().text()


def test_error_profile_window(win):
    w = win
    w.open_tdb(GEN)
    w.redraw()
    assert _wait(lambda: not w.runner.running and w.result is not None)
    item = next(i for i in w.opt._items if i.get("kind") == "invariant")
    w.opt.add(item)
    w.opt.entries[0]["want_T"] = w.opt.entries[0]["T"] - 10
    w.opt.fill_variables(selection=False, auto=True)
    i = next(k for k, r in enumerate(w.opt.panel._rows) if r.symbol == "VV0001")
    w.opt.error_profile(i)
    pw = w._plot_windows[-1]
    assert _wait(lambda: pw.result is not None)
    assert pw.result["name"] == "VV0001" and np.isfinite(pw.result["total"]).sum() > 10
    best = pw._best(pw.result)
    n_undo = w.params.undo_stack.count()
    pw.apply_value(best[0])
    assert w.doc.parameter_values()["VV0001"] == pytest.approx(float(f"{best[0]:.6g}"))
    assert w.params.undo_stack.count() == n_undo + 1
    w.update_plot_windows()                               # not recomputed on edits: marked stale instead
    assert "Recompute" in pw.status.text()
    pw.close()
