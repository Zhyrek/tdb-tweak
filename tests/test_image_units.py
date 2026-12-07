"""Reference images in a different temperature (or % vs fraction) unit than the diagram: the calibration dialog
converts values filled in from the diagram, and images are drawn in the diagram's units."""
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
GEN = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-generated.tdb")


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("TDBTWEAK_SESSION_DIR", str(tmp_path))
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841 - kept alive
    from tdb_tweak.app import MainWindow
    w = MainWindow()
    w._confirm_discard = lambda: True
    w.open_tdb(GEN)
    yield w
    w.runner.shutdown()
    w.pool.shutdown()


@pytest.fixture
def framed(tmp_path):
    from PIL import Image
    img = np.full((400, 500, 3), 255, np.uint8)
    img[50:52, 60:460] = 0
    img[348:350, 60:460] = 0
    img[50:350, 60:62] = 0
    img[50:350, 458:460] = 0
    p = str(tmp_path / "frame.png")
    Image.fromarray(img).save(p)
    return p


def _new_dialog(w, path):
    """As Images ▸ Add does it: bounds from the diagram, in its units."""
    from tdb_tweak.calibdialog import CalibrationDialog
    from tdb_tweak.calibration import Calibration
    cal = Calibration(path, kind="binary", t_unit=w.t_unit.currentText(), x_unit=w.x_unit.currentText())
    cal.elements = list(w.diagram_elements())
    cal.bounds = [0.0, 100.0, float(w.tmin.value()), float(w.tmax.value())]
    cal.default_points()
    return CalibrationDialog(path, w.subsystem, cal, parent=w)


def _T(cal, role):
    return next(p.b for p in cal.points if p.role == role)


def _set_bound(dlg, i, v):
    dlg.b[i].setText(str(v))
    dlg.b[i].editingFinished.emit()


def test_choosing_the_image_unit_converts_the_prefilled_values(win, framed):
    win.t_unit.setCurrentText("°C")
    dlg = _new_dialog(win, framed)
    assert _T(dlg.cal, "y1") == pytest.approx(26.85)          # frame corners got the diagram's °C range
    dlg.t_unit.setCurrentText("K")
    assert dlg.cal.bounds[2:] == pytest.approx([300.0, 2000.0])
    assert (_T(dlg.cal, "y1"), _T(dlg.cal, "y2")) == pytest.approx((300.0, 2000.0))
    _set_bound(dlg, 2, 400)                                    # the image's axis actually starts at 400 K
    assert _T(dlg.cal, "y1") == pytest.approx(400.0) and dlg.cal.bounds[2] == pytest.approx(400.0)


def test_typed_values_are_relabelled_not_converted(win, framed):
    win.t_unit.setCurrentText("°C")
    dlg = _new_dialog(win, framed)
    _set_bound(dlg, 2, 300)                                    # read off a K image before choosing the unit
    _set_bound(dlg, 3, 2000)
    assert (_T(dlg.cal, "y1"), _T(dlg.cal, "y2")) == pytest.approx((300.0, 2000.0))
    dlg.t_unit.setCurrentText("K")
    assert dlg.cal.bounds[2:] == pytest.approx([300.0, 2000.0])
    assert (_T(dlg.cal, "y1"), _T(dlg.cal, "y2")) == pytest.approx((300.0, 2000.0))


def test_existing_calibration_unit_change_relabels(win, framed):
    from tdb_tweak.calibdialog import CalibrationDialog
    dlg = _new_dialog(win, framed)
    cal = dlg.cal
    dlg2 = CalibrationDialog(framed, win.subsystem, cal, parent=win)     # reopened: points are placed
    before = _T(dlg2.cal, "y1")
    dlg2.t_unit.setCurrentText("°F" if cal.t_unit != "°F" else "K")
    assert _T(dlg2.cal, "y1") == pytest.approx(before)


def test_mole_fraction_choice_scales_prefilled_compositions(win, framed):
    win.x_unit.setCurrentText("at.%")
    dlg = _new_dialog(win, framed)
    dlg.x_unit.setCurrentText("mole fraction")
    assert dlg.cal.bounds[:2] == pytest.approx([0.0, 1.0])
    assert next(p.a for p in dlg.cal.points if p.role == "x2") == pytest.approx(1.0)
    dlg.x_unit.setCurrentText("wt.%")                         # not a linear change: left alone
    assert dlg.cal.bounds[:2] == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize("unit,lo,hi", [("°C", 26.85, 1726.85), ("°F", 80.33, 3140.33), ("K", 300.0, 2000.0)])
def test_kelvin_image_is_drawn_in_the_diagram_unit(win, framed, unit, lo, hi):
    from tdb_tweak.app import ImageEntry
    from tdb_tweak.calibdialog import load_rgba
    from tdb_tweak.calibration import Calibration, detect_frame, place_from_frame
    cal = Calibration(framed, kind="binary", t_unit="K", x_unit="mole fraction", elements=list(win.diagram_elements()),
                      bounds=[0.0, 1.0, 300.0, 2000.0])
    place_from_frame(cal, detect_frame(load_rgba(framed)))
    win.images.append(ImageEntry(cal))
    win._apply_image_setup(cal)
    win.t_unit.setCurrentText(unit)
    win.x_unit.setCurrentText("at.%")
    view = win.current_view()
    (arr, ext, alpha), = win._visible_images(view)
    assert ext[:2] == pytest.approx((0.0, 100.0))
    assert ext[2:] == pytest.approx((lo, hi), abs=0.01)
    ax = win.figure.axes[0]
    assert ax.get_ylim() == pytest.approx((lo, hi), abs=0.01)


def test_checking_an_image_keeps_the_temperature_unit(win, framed):
    from tdb_tweak.calibration import Calibration
    win.t_unit.setCurrentText("°C")
    win.x_unit.setCurrentText("at.%")
    cal = Calibration(framed, kind="binary", t_unit="K", x_unit="wt.%", elements=list(win.diagram_elements()))
    win._apply_image_setup(cal)
    assert win.t_unit.currentText() == "°C" and win.x_unit.currentText() == "wt.%"
