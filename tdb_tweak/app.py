"""tdb-tweak main window."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                             QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                             QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton,
                             QSizePolicy, QSlider, QSpinBox, QTabWidget, QToolBar, QToolButton, QVBoxLayout,
                             QWidget)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import build_info
from . import units as U
from .calibdialog import CalibrationDialog, load_rgba
from .calibration import Calibration
from .diagram import PhaseColors, View, draw_all
from .engine import MapRequest, MapResult, cg_available
from .optui import OptController
from .paramtable import ParamPanel
from .screenfit import ElidedLabel, fit_to_screen
from .tdbmodel import TDBDocument
from .views import ResultCache, SavedView, auto_name, request_key, same_diagram, values_stamp
from .worker import MapRunner
from .zpf import ZPFDataset, ZPFTieline, ZPFVertex, load_paths, matching, temperatures

KINDS = [("binary", "Binary T–x"), ("ternary", "Ternary isothermal"), ("isopleth", "Isopleth")]


def _marked_to_json(ds: ZPFDataset) -> dict:
    """Unsaved hand-marked points, kept in the project file."""
    return asdict(ds)


def _marked_from_json(d: dict) -> ZPFDataset:
    d = dict(d)
    d["tielines"] = [ZPFTieline(float(t["T"]), [ZPFVertex(**v) for v in t["vertices"]]) for t in d.get("tielines", [])]
    ds = ZPFDataset(**d)
    ds.marked = True
    return ds


def _spin(lo, hi, val, step, decimals=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    s.setMinimumWidth(80)
    return s


class CheckListDialog(QDialog):
    def __init__(self, title: str, items: List[str], checked: set, parent=None, min_checked: int = 1):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.min_checked = min_checked
        self.list = QListWidget()
        for it in items:
            w = QListWidgetItem(it)
            w.setFlags(w.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            w.setCheckState(Qt.CheckState.Checked if it in checked else Qt.CheckState.Unchecked)
            self.list.addItem(w)
        allb, noneb = QPushButton("All"), QPushButton("None")
        allb.clicked.connect(lambda: self._set_all(True))
        noneb.clicked.connect(lambda: self._set_all(False))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(allb)
        row.addWidget(noneb)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addWidget(self.list)
        lay.addLayout(row)
        lay.addWidget(bb)
        self.resize(320, 480)

    def _set_all(self, on: bool):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def checked(self) -> List[str]:
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def _ok(self):
        if len(self.checked()) < self.min_checked:
            QMessageBox.warning(self, self.windowTitle(), f"Choose at least {self.min_checked}.")
            return
        self.accept()


class ImageEntry:
    def __init__(self, cal: Calibration):
        self.cal = cal
        self._rgba: Optional[np.ndarray] = None
        self._rect = None
        self._rect_key = None

    @property
    def rgba(self) -> np.ndarray:
        if self._rgba is None:
            self._rgba = load_rgba(self.cal.image_path)
        return self._rgba

    def rectified(self):
        key = json.dumps(self.cal.to_dict(), sort_keys=True, default=str)
        if key != self._rect_key:
            self._rect = self.cal.rectify(self.rgba)
            self._rect_key = key
        return self._rect


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("tdb-tweak")
        fit_to_screen(self, 1600, 950)
        self.settings = QSettings("tdb-tweak", "tdb-tweak")
        self.doc: Optional[TDBDocument] = None
        self.phase_db = None
        self.subsystem: List[str] = []
        self.excluded_phases: set = set()
        self.images: List[ImageEntry] = []
        self.zpf: List[ZPFDataset] = []
        self.thermo: List = []                       # thermo.ThermoDataset
        self.result: Optional[MapResult] = None
        self.result_values_stamp = None
        self.colors = PhaseColors()
        self.stale = False
        self._view_key = None
        self._zoom = None              # user zoom kept across redraws of the same diagram
        self._last_drawn = None        # limits after the last draw (to detect zooming)
        self._pending_zoom = None      # limits to apply on the next draw (from a saved view)
        self.views: List[SavedView] = []
        self._active_view: Optional[int] = None
        self.cache = ResultCache()
        self._queue: List[Tuple] = []  # (request, label[, values]) still to map ("Map all views", ghost maps)
        self.checkpoint: Optional[Dict] = None   # {"vv": {...}, "coef": {...}} parameter snapshot for the ghost
        self.reference: Optional[TDBDocument] = None     # another TDB to compare with (replaces the checkpoint ghost)
        self.ghost_on = True
        self._nudge_timer = QTimer(self)
        self._nudge_timer.setSingleShot(True)
        self._nudge_timer.setInterval(350)
        self._nudge_timer.timeout.connect(lambda: self.redraw(fast=True))
        self._pending = None           # (request key, stamp, label) of the running job
        self._zpf_artists = []
        self._picked_T: Optional[float] = None
        self._map_started = 0.0

        self.runner = MapRunner(self)
        from .pool import MapPool
        self.pool = MapPool()
        self._pool_jobs: List[tuple] = []          # (future, request key, stamp, label)
        self._pool_timer = QTimer(self)
        self._pool_timer.setInterval(100)
        self._pool_timer.timeout.connect(self._poll_pool)
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.cancelled.connect(self._on_cancelled)
        self.runner.status.connect(lambda s: self.statusBar().showMessage(s, 8000))
        self.runner.probe_ready.connect(self._on_probe)
        self.runner.scan_ready.connect(self._on_scan)
        self.runner.task_ready.connect(self._on_task)
        self._plot_windows: List = []
        self._task_owner: Dict[int, object] = {}
        self._task_callbacks: Dict[int, object] = {}        # task id -> function of the result (str: an error)
        self._plots_timer = QTimer(self)
        self._plots_timer.setSingleShot(True)
        self._plots_timer.setInterval(300)
        self._plots_timer.timeout.connect(self.update_plot_windows)

        self._build_ui()
        self._build_menus()
        self._update_kind_widgets()
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(60_000)
        self._autosave_timer.timeout.connect(self.autosave)
        self._autosave_timer.start()

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._docks_sized:
            # side panels: as before on a wide screen, narrower on a 1920 or laptop screen (the diagram keeps the
            # rest); never below what their contents need
            self._docks_sized = True
            W = self.width()
            pw = max(self.params_dock.minimumSizeHint().width(), min(560, int(W * 0.25)))
            ow = max(self.overlays_dock.minimumSizeHint().width(), min(540, int(W * 0.24)))
            self.resizeDocks([self.params_dock, self.overlays_dock], [pw, ow], Qt.Orientation.Horizontal)

    # ===================================================================================== UI construction
    def _build_ui(self):
        # --- parameter dock ---
        self.params = ParamPanel()
        self.params.changed.connect(self._on_values_changed)
        self.params.committed.connect(self._on_committed)
        self.params.nudged.connect(self._nudge_timer.start)
        self.params.changed.connect(lambda *_: self._plots_timer.start())
        self.params.subsystemRequested.connect(self.choose_subsystem)
        dock = QDockWidget("Parameters", self)
        dock.setObjectName("params")
        dock.setWidget(self.params)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                         | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.params_dock = dock

        # --- diagram controls ---
        self.kind = QComboBox()
        for k, label in KINDS:
            self.kind.addItem(label, k)
        self.el = [QComboBox() for _ in range(3)]
        self.el_label = [QLabel("A"), QLabel("x:"), QLabel("C")]
        self.t_unit = QComboBox()
        self.t_unit.addItems(U.T_UNITS)
        self.x_unit = QComboBox()
        self.x_unit.addItems(U.X_UNITS)
        self.solver = QComboBox()
        self.solver.addItem("auto", "auto")
        self.solver.addItem("pycalphad", "pycalphad")
        self.solver.addItem("pycalphad-cg", "cg")
        if not cg_available():
            for i in (0, 2):
                self.solver.model().item(i).setEnabled(False)
            self.solver.setCurrentIndex(1)
            self.solver.setToolTip("pycalphad-cg is not installed: pip install pycalphad-cg (or the [cg] extra)")
        else:
            self.solver.setToolTip("Solver. auto: both solvers (pycalphad, column generation pycalphad-cg) are "
                                   "timed on the first map of a diagram (and every 30 maps after); the faster one "
                                   "is used")
        self.phases_btn = QPushButton("Phases…")
        self.redraw_btn = QPushButton("Redraw")
        self.redraw_btn.setToolTip("Map the diagram with the current values and settings (F5)")
        self.redraw_btn.setStyleSheet("font-weight: bold;")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.auto_cb = QAction("Redraw on Commit", self)      # in the Diagram menu
        self.auto_cb.setCheckable(True)
        self.auto_cb.setToolTip("Map again each time a value is committed (Enter) in the table")
        self.state_lbl = ElidedLabel("")
        self._state_tip = ""

        self.tmin = _spin(-500, 10000, 300, 50, 2)
        self.tmax = _spin(-500, 10000, 2000, 50, 2)
        self.tstep = _spin(0.1, 500, 10, 1, 2)
        self.tsec = _spin(-500, 10000, 1000, 10, 2)
        self.xmin = _spin(0, 100, 0, 1, 3, " %")
        self.xmax = _spin(0, 100, 100, 1, 3, " %")
        self.xstep = _spin(0.01, 20, 1, 0.5, 3, " %")
        self.ymin = _spin(0, 100, 0, 1, 3, " %")
        self.ymax = _spin(0, 100, 100, 1, 3, " %")
        self.fixed = _spin(0, 100, 10, 1, 3, " %")
        self.pdens = QSpinBox()
        self.pdens.setRange(20, 5000)
        self.pdens.setValue(500)
        self.pdens.setSingleStep(50)
        self.pdens.setToolTip("Sampling density of mapping's global-minimum check (pycalphad default 500).\n"
                              "It takes most of the mapping time: lower is faster but may miss phases.")
        self.tielines = QCheckBox("Tie-lines")
        self.t_unit.setToolTip("Temperature unit")
        self.x_unit.setToolTip("Composition unit")

        row1 = QHBoxLayout()
        row1.addWidget(self.kind)
        for lab, c in zip(self.el_label, self.el):
            row1.addWidget(lab)
            row1.addWidget(c)
        row1.addSpacing(8)
        row1.addWidget(self.t_unit)
        row1.addWidget(self.x_unit)
        row1.addSpacing(8)
        row1.addWidget(self.solver)
        row1.addWidget(self.phases_btn)
        row1.addSpacing(8)
        row1.addWidget(self.state_lbl, 1)
        row1.addWidget(self.cancel_btn)
        row1.addWidget(self.redraw_btn)

        self.row2 = QHBoxLayout()
        self.lbl_T = QLabel("T from")
        self.lbl_Tto = QLabel("to")
        self.lbl_Tstep = QLabel("step")
        self.lbl_Tsec = QLabel("T")
        self.lbl_x = QLabel("x from")
        self.lbl_xto = QLabel("to")
        self.lbl_xstep = QLabel("step")
        self.lbl_y = QLabel("C from")
        self.lbl_yto = QLabel("to")
        self.lbl_fixed = QLabel("fixed")
        for w in (self.lbl_T, self.tmin, self.lbl_Tto, self.tmax, self.lbl_Tstep, self.tstep, self.lbl_Tsec,
                  self.tsec, self.lbl_x, self.xmin, self.lbl_xto, self.xmax, self.lbl_y, self.ymin, self.lbl_yto,
                  self.ymax, self.lbl_xstep, self.xstep, self.lbl_fixed, self.fixed):
            self.row2.addWidget(w)
        self.row2.addSpacing(8)
        pl = QLabel("pdens")
        pl.setToolTip(self.pdens.toolTip())
        self.row2.addWidget(pl)
        self.row2.addWidget(self.pdens)
        self.row2.addWidget(self.tielines)
        self.row2.addStretch(1)

        self.figure = Figure(figsize=(9, 6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.canvas.mpl_connect("pick_event", self._on_pick)
        from .abcompare import ABToggle, LABELS
        self.ab = ABToggle(self.figure, self.canvas)
        self.toolbar.addSeparator()
        self.ab_btn = self.toolbar.addAction(LABELS["both"], self.toggle_ab)
        self.ab_btn.setToolTip("Compare the computed diagram with the literature image: both → image only → "
                               "TDB only (Ctrl+B). Switching reuses the drawn figure; nothing is mapped again.")
        self.fit_btn = self.toolbar.addAction("Fit to image", self.fit_ranges_to_image)
        self.fit_btn.setToolTip("Set the mapping ranges to the region shown by the visible literature image "
                                "(maps faster)")
        self.reset_view_btn = self.toolbar.addAction("Reset view", self.reset_view)
        self.reset_view_btn.setToolTip("Back to the full mapped range (Ctrl+0)")

        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(4, 4, 4, 4)
        cl.addLayout(row1)
        cl.addLayout(self.row2)
        cl.addWidget(self._build_views_bar())
        cl.addWidget(self.toolbar)
        cl.addWidget(self.canvas, 1)
        self.setCentralWidget(central)

        # --- overlay docks ---
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)         # (off by default on macOS: the tab bar would set the width)
        self.tabs.addTab(self._build_images_tab(), "Images")
        self.tabs.setTabToolTip(0, "Literature images")
        self.tabs.addTab(self._build_zpf_tab(), "Data")
        self.opt = OptController(self)
        self.tabs.addTab(self.opt.panel, "Optimize")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.tabs.addTab(self.log, "Log")
        from PyQt6.QtWidgets import QUndoView
        self.history = QUndoView(self.params.undo_stack)
        self.history.setEmptyLabel("(file as opened)")
        self.history.setToolTip("Every change in order; click a step to go back (or forward) to it")
        self.tabs.addTab(self.history, "History")
        odock = QDockWidget("Overlays", self)
        odock.setObjectName("overlays")
        odock.setWidget(self.tabs)
        odock.setFeatures(dock.features())
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, odock)
        self.overlays_dock = odock
        self._docks_sized = False

        # --- signals ---
        self.kind.currentIndexChanged.connect(self._on_kind_changed)
        for c in self.el:
            c.currentIndexChanged.connect(self._on_elements_changed)
        self.t_unit.currentTextChanged.connect(self._on_t_unit_changed)
        self.x_unit.currentTextChanged.connect(lambda *_: self.replot())
        self.tsec.valueChanged.connect(lambda *_: self._on_section_T_changed())
        self.tielines.toggled.connect(lambda *_: self.replot())
        self.phases_btn.clicked.connect(self.choose_phases)
        self.redraw_btn.clicked.connect(self.redraw)
        self.cancel_btn.clicked.connect(self.runner.cancel)
        for sp in (self.tmin, self.tmax, self.tstep, self.xmin, self.xmax, self.xstep, self.ymin, self.ymax,
                   self.fixed, self.pdens):
            sp.valueChanged.connect(lambda *_: self._update_state_label())
        self.solver.currentIndexChanged.connect(lambda *_: self._update_state_label())
        self._t_unit_prev = self.t_unit.currentText()
        self.statusBar().showMessage("Open a TDB file (File ▸ Open TDB…)")

    def _build_images_tab(self) -> QWidget:
        w = QWidget()
        self.img_list = QListWidget()
        self.img_list.itemChanged.connect(self._on_image_toggled)
        self.img_list.currentRowChanged.connect(self._on_image_selected)
        self.img_list.itemDoubleClicked.connect(lambda *_: self.calibrate_image())
        add, cal, rem = QPushButton("Add…"), QPushButton("Calibrate…"), QPushButton("Remove")
        add.clicked.connect(self.add_image)
        cal.clicked.connect(self.calibrate_image)
        rem.clicked.connect(self.remove_image)
        self.alpha = QSlider(Qt.Orientation.Horizontal)
        self.alpha.setRange(5, 100)
        self.alpha.setValue(60)
        self.alpha.valueChanged.connect(self._on_alpha)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(cal)
        row.addWidget(rem)
        arow = QHBoxLayout()
        arow.addWidget(QLabel("Opacity"))
        arow.addWidget(self.alpha)
        note = QLabel("Checking an image switches the diagram to its type and elements; it is drawn in the "
                      "diagram's temperature unit (at.% vs wt.% switches the composition unit). "
                      "Calibrations are also saved next to the image (*.tdbtweak.json).")
        note.setWordWrap(True)
        note.setStyleSheet("color:#666;")
        lay = QVBoxLayout(w)
        lay.addLayout(row)
        lay.addWidget(self.img_list, 1)
        lay.addLayout(arow)
        lay.addWidget(note)
        return w

    def _build_zpf_tab(self) -> QWidget:
        w = QWidget()
        self.zpf_list = QListWidget()
        self.zpf_list.itemChanged.connect(self._on_zpf_toggled)
        self.zpf_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.zpf_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.zpf_list.customContextMenuRequested.connect(self._data_menu)
        addf, addd, rem, clr = QPushButton("Files…"), QPushButton("Folder…"), QPushButton("Remove"), QPushButton("Clear")
        addf.setToolTip("Load ESPEI dataset files (ZPF and thermochemical)")
        addd.setToolTip("Load every ESPEI dataset in a folder")
        save_marked = QPushButton("Save marks…")
        save_marked.setToolTip("Write the points marked with right-click ▸ Mark data point here as ESPEI ZPF datasets")
        save_marked.clicked.connect(self.save_marked)
        addf.clicked.connect(self.add_zpf_files)
        addd.clicked.connect(self.add_zpf_folder)
        rem.clicked.connect(self.remove_zpf)
        clr.clicked.connect(self.clear_zpf)
        self.zpf_tol = _spin(0, 500, 5, 1, 1, " K")
        self.zpf_tol.valueChanged.connect(lambda *_: (self._refresh_zpf_temps(), self.replot()))
        self.zpf_temps = QListWidget()
        self.zpf_temps.itemDoubleClicked.connect(self._on_zpf_temp_activated)
        self.map_picked_btn = QPushButton("Map section at picked point's T")
        self.map_picked_btn.setEnabled(False)
        self.map_picked_btn.clicked.connect(self._map_at_picked)
        row = QHBoxLayout()
        for b in (addf, addd, save_marked):
            row.addWidget(b)
        row2 = QHBoxLayout()
        row2.addWidget(rem)
        row2.addWidget(clr)
        row2.addStretch(1)
        trow = QHBoxLayout()
        tl = QLabel("Ternary: data within ±")
        tl.setToolTip("On a ternary section, show the data points whose temperature is within this of the section's")
        trow.addWidget(tl)
        trow.addWidget(self.zpf_tol)
        trow.addStretch(1)
        self.zpf_misfit_cb = QCheckBox("Outline points by misfit")
        self.zpf_misfit_cb.setChecked(True)
        self.zpf_misfit_cb.setToolTip("Fill: the phase. Outline: the largest driving force of the point's tie-line with the current parameters "
                                      "(green = fits, red = 1000 J/mol or more off; thicker = worse)")
        self.zpf_misfit_cb.toggled.connect(lambda *_: self.replot())
        lay = QVBoxLayout(w)
        lay.addLayout(row)
        lay.addLayout(row2)
        lay.addWidget(self.zpf_list, 2)
        lay.addLayout(trow)
        lay.addWidget(self.zpf_misfit_cb)
        tlab = QLabel("Temperatures in the data (double-click to map that section):")
        tlab.setWordWrap(True)
        lay.addWidget(tlab)
        lay.addWidget(self.zpf_temps, 1)
        lay.addWidget(self.map_picked_btn)
        return w

    def _build_menus(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self._act(fm, "Open TDB…", self.open_tdb_dialog, QKeySequence.StandardKey.Open)
        self._act(fm, "Save TDB", self.save_tdb, QKeySequence.StandardKey.Save)
        self._act(fm, "Save TDB As…", self.save_tdb_as, QKeySequence("Ctrl+Shift+S"))
        self._act(fm, "Save as Next Version", self.save_next_version, QKeySequence("Ctrl+Alt+V"))
        self.tidy_act = self._act(fm, "Tidy Values When Saving", lambda on: self.settings.setValue("tidy_on_save", on))
        self.tidy_act.setCheckable(True)
        self.tidy_act.setChecked(str(self.settings.value("tidy_on_save", "false")).lower() == "true")
        self.tidy_act.setToolTip("Round the values edited since opening to 5 significant figures before saving "
                                 "(more where a term would move by over 0.5 J/mol at 1000 K); with data loaded, "
                                 "roundings that change the ZPF or thermochemical score are left out. One undo step.")
        fm.setToolTipsVisible(True)
        self._act(fm, "Show Changes…", self.show_changes, QKeySequence("Ctrl+D"))
        self._act(fm, "Export Clean TDB…", lambda: self.export_clean_tdb()).setToolTip(
            "A copy with every VV symbol written as its number, zero terms dropped and the VV FUNCTIONs removed "
            "(checked against the current energies)")
        fm.addSeparator()
        self._act(fm, "Compare With TDB…", self.compare_with_tdb)
        self._act(fm, "Stop Comparing", self.stop_comparing)
        fm.addSeparator()
        self._act(fm, "Open Project…", self.open_project_dialog, QKeySequence("Ctrl+Shift+O"))
        self._act(fm, "Save Project…", self.save_project_dialog, QKeySequence("Ctrl+Alt+S"))
        fm.addSeparator()
        self._act(fm, "Quit", self.close, QKeySequence.StandardKey.Quit)
        em = mb.addMenu("&Edit")
        undo = self.params.undo_stack.createUndoAction(self, "Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.params.undo_stack.createRedoAction(self, "Redo")
        redo.setShortcut(QKeySequence.StandardKey.Redo)
        em.addAction(undo)
        em.addAction(redo)
        em.addSeparator()
        self._act(em, "Revert All Edits", self.revert_all)
        em.addSeparator()
        self._act(em, "Save Checkpoint", self.save_checkpoint, QKeySequence("Ctrl+K"))
        self._act(em, "Revert to Checkpoint", self.revert_to_checkpoint, QKeySequence("Ctrl+Shift+K"))
        self._act(em, "Elements to Edit…", self.choose_subsystem)
        tm = mb.addMenu("&Tools")
        self._act(tm, "ESPEI MCMC Polish…", self.espei_polish)
        vm = mb.addMenu("&Diagram")
        self._act(vm, "Redraw", self.redraw, QKeySequence("F5"))
        a = self._act(vm, "Redraw ", self.redraw, QKeySequence("Ctrl+R"))
        a.setVisible(False)
        self._act(vm, "Cancel Mapping", self.runner.cancel, QKeySequence("Esc"))
        vm.addAction(self.auto_cb)
        self._act(vm, "Fit Ranges to Image", self.fit_ranges_to_image)
        self._act(vm, "Reset View", self.reset_view, QKeySequence("Ctrl+0"))
        self._act(vm, "Compare With Image (A/B)", self.toggle_ab, QKeySequence("Ctrl+B"))
        self.ghost_act = self._act(vm, "Show Checkpoint Ghost", self.toggle_ghost, QKeySequence("Ctrl+G"))
        self.ghost_act.setCheckable(True)
        self.ghost_act.setChecked(True)
        self._act(vm, "Check for Artifacts", self.check_artifacts)
        self._act(vm, "Invariant Reactions…", self.show_reactions)
        self._act(vm, "Export Figure…", self.export_figure)
        wm = mb.addMenu("&Window")
        for d, key in ((self.params_dock, "Ctrl+1"), (self.overlays_dock, "Ctrl+2")):
            a = d.toggleViewAction()
            a.setShortcut(QKeySequence(key))
            wm.addAction(a)
        hm = mb.addMenu("&Help")
        self._act(hm, "Keyboard Shortcuts", self.show_shortcuts, QKeySequence("F1"))
        self._act(hm, "Open Log Folder", self.open_log_folder)
        self._act(hm, "About", lambda: QMessageBox.about(
            self, "tdb-tweak", f"tdb-tweak {build_info()}\n\nHand-tune TDB parameters against a pycalphad map.\n"
                               f"Column generation available: {'yes' if cg_available() else 'no'}"))

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # ===================================================================================== documents
    def open_tdb_dialog(self):
        start = self.settings.value("last_dir", os.getcwd())
        path, _ = QFileDialog.getOpenFileName(self, "Open TDB", start, "TDB files (*.tdb *.TDB);;All files (*)")
        if path:
            self.open_tdb(path)

    def open_tdb(self, path: str, subsystem: Optional[List[str]] = None) -> bool:
        if not self._confirm_discard():
            return False
        try:
            doc = TDBDocument.from_file(path)
            from pycalphad import Database
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from .tdbmodel import pycalphad_text
                phase_db = Database.from_string(pycalphad_text(doc.compute_text()), fmt="tdb")
        except Exception as ex:
            import traceback
            from . import build_info
            _file_log(f"could not read {path} (tdb-tweak {build_info()})\n" + traceback.format_exc())
            where = ""
            if isinstance(ex, SyntaxError) or "<unknown>" in str(ex):
                try:
                    bad = doc.bad_expression()
                except Exception:
                    bad = None
                where = f"\n\nThe expression pycalphad cannot read:\n{bad}" if bad else ""
            QMessageBox.critical(self, "Open TDB", f"Could not read {path}:\n{ex}{where}\n\n"
                                 f"tdb-tweak {build_info()}. Details are in {log_path()}.")
            return False
        self.settings.setValue("last_dir", os.path.dirname(path))
        self.doc, self.phase_db = doc, phase_db
        self.result = None
        self.cache.clear()
        self._queue = []
        self.checkpoint = {"vv": dict(doc.vv_values), "coef": dict(doc.coef_values)}
        self.excluded_phases = set()
        els = doc.element_list()
        self.subsystem = [e for e in (subsystem or els) if e in els]
        for w in doc.warnings:
            self._log(f"warning: {w}")
        self._log(f"opened {path}: {len(doc.rows)} editable numbers, {len(doc.vvdefs)} VV symbols")
        self.params.set_document(doc, self.subsystem)
        self._show_reference_column()
        self._fill_element_combos()
        self._update_title()
        self.stale = True
        self._update_state_label()
        if subsystem is None and len(els) > 3:
            QTimer.singleShot(0, self.choose_subsystem)
        self.replot()
        return True

    def _confirm_discard(self) -> bool:
        if self.doc is None or self.doc.modified_count() == 0:
            return True
        r = QMessageBox.question(self, "Unsaved edits",
                                 f"{self.doc.modified_count()} values were changed and not saved. Discard them?",
                                 QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Save
                                 | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return self.save_tdb()
        return r == QMessageBox.StandardButton.Discard

    def save_tdb(self) -> bool:
        if self.doc is None:
            return False
        if not self.doc.path:
            return self.save_tdb_as()
        return self._save_to(self.doc.path)

    def save_tdb_as(self) -> bool:
        if self.doc is None:
            return False
        path, _ = QFileDialog.getSaveFileName(self, "Save TDB as", self.doc.path or "", "TDB files (*.tdb)")
        return self._save_to(path) if path else False

    def export_clean_tdb(self, path: Optional[str] = None) -> bool:
        """A copy with the VV symbols inlined (TDBDocument.render_inlined), checked against the current energies."""
        if self.doc is None:
            return False
        if not self.doc.vvdefs:
            QMessageBox.information(self, "Export clean TDB", "This TDB has no VV symbols: Save TDB As… gives the "
                                                              "same file.")
            return False
        if path is None:
            base = os.path.splitext(self.doc.path or "untitled.tdb")[0]
            path, _ = QFileDialog.getSaveFileName(self, "Export clean TDB", base + "-clean.tdb", "TDB files (*.tdb)")
            if not path:
                return False
        text, removed = self.doc.render_inlined()
        from .cleanexport import compare
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            diff, where = compare(self.doc.render(), text, self.subsystem)
            problem = None if diff <= 1e-4 else f"its Gibbs energy differs by {diff:.3g} J/mol in {where}"
        except Exception as ex:                                           # noqa: BLE001 - reported, user decides
            problem = f"the check failed ({type(ex).__name__}: {ex})"
        finally:
            QApplication.restoreOverrideCursor()
        if problem is not None:
            ans = QMessageBox.warning(self, "Export clean TDB", f"The clean copy does not match the current "
                                      f"database: {problem}. Write it anyway?",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
            if ans != QMessageBox.StandardButton.Yes:
                return False
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        self._log(f"exported a clean TDB to {path}: {removed} VV symbols written into the expressions"
                  + ("" if problem else f"; energies checked over {'-'.join(self.subsystem)}"))
        self.statusBar().showMessage(f"Clean TDB written: {os.path.basename(path)}", 6000)
        return True

    def tidy_values(self) -> int:
        """Round the edited values (File ▸ Tidy Values When Saving); returns how many changed."""
        from . import tidy
        cands = tidy.candidates(self.doc)
        if not cands:
            return 0
        vals = self.doc.parameter_values()
        changes = {r.symbol: v for r, v in cands if r.symbol in vals}
        data = [d for d in self.zpf + self.thermo if d.enabled]
        accepted = dict(changes)
        if changes and data:
            reqs = []
            for g in [self.diagram_settings()] + [v_.settings for v_ in self.views]:
                rq, _ = self.request_from_settings(g)
                if rq is not None and tuple(rq.elements) not in {tuple(x.elements) for x in reqs} and \
                        all(e in self.subsystem for e in rq.elements):
                    reqs.append(rq)
            if reqs:
                from PyQt6.QtCore import QEventLoop
                self.runner.cancel()
                loop, box = QEventLoop(), {}
                tid = self.runner.submit_task("tidy", self.doc.compute_text(), list(vals), vals, reqs[0],
                                              {"requests": reqs, "changes": changes, "zpf": self.zpf,
                                               "thermo": self.thermo})

                def got(t, res):
                    if t == tid:
                        box["res"] = res
                        loop.quit()
                self.runner.task_ready.connect(got)
                QTimer.singleShot(180000, loop.quit)
                self.statusBar().showMessage("Tidying values (checking the data scores)…")
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    loop.exec()
                finally:
                    QApplication.restoreOverrideCursor()
                    self.runner.task_ready.disconnect(got)
                res = box.get("res")
                if isinstance(res, tuple):
                    accepted = res[0]
                else:
                    self._log(f"tidy: could not check the scores ({res or 'timed out'}): values left as they are")
                    return 0
        pairs = [(r, v) for r, v in cands if r.symbol not in changes or r.symbol in accepted]
        if pairs:
            self.params.use_values(pairs, "tidy values")
        kept = len(cands) - len(pairs)
        self._log(f"tidy: rounded {len(pairs)} value{'s' if len(pairs) != 1 else ''} to 5 significant figures" +
                  (f"; {kept} left as they were (rounding them changes the data scores)" if kept else ""))
        return len(pairs)

    def _save_to(self, path: str) -> bool:
        if self.tidy_act.isChecked():
            try:
                self.tidy_values()
            except Exception as ex:
                self._log(f"tidy failed: {ex}")
        try:
            n = self.doc.modified_count()
            self.doc.save(path)
            self.doc.path = path
            self.doc.mark_saved()
        except Exception as ex:
            QMessageBox.critical(self, "Save TDB", str(ex))
            return False
        self.params.rebuild()
        self._show_reference_column()
        self._update_title()
        self._log(f"saved {n} changed values to {path}")
        self.statusBar().showMessage(f"Saved {path}", 5000)
        return True

    def revert_all(self):
        self.params.revert_all()

    @staticmethod
    def next_version_path(path: str) -> str:
        import re as _re
        stem, ext = os.path.splitext(path)
        m = _re.match(r"^(.*)_v(\d+)$", stem)
        base, n = (m.group(1), int(m.group(2)) + 1) if m else (stem, 2)
        while os.path.exists(f"{base}_v{n}{ext}"):
            n += 1
        return f"{base}_v{n}{ext}"

    def save_next_version(self):
        if self.doc is None:
            return
        if not self.doc.path:
            self.save_tdb_as()
            return
        path = self.next_version_path(self.doc.path)
        if self._save_to(path):
            self.statusBar().showMessage(f"Saved as {os.path.basename(path)}", 6000)

    def show_changes(self):
        """A unified diff of the edits against the file as it was opened (or last saved)."""
        if self.doc is None:
            return
        import difflib
        name = os.path.basename(self.doc.path or "untitled.tdb")
        diff = "".join(difflib.unified_diff(self.doc.text.splitlines(keepends=True),
                                            self.doc.render().splitlines(keepends=True),
                                            fromfile=f"{name} (as opened/saved)", tofile=f"{name} (edited)", n=0))
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Changes — {self.doc.modified_count()} values")
        txt = QPlainTextEdit(diff or "No changes.")
        txt.setReadOnly(True)
        f = QFont("Menlo")
        f.setStyleHint(QFont.StyleHint.Monospace)
        txt.setFont(f)
        txt.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        lay = QVBoxLayout(dlg)
        lay.addWidget(txt)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        dlg.resize(1000, 600)
        dlg.exec()

    # autosave / last session ------------------------------------------------------------------------
    @staticmethod
    def session_path() -> str:
        from PyQt6.QtCore import QStandardPaths
        d = os.environ.get("TDBTWEAK_SESSION_DIR") or \
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation) or \
            os.path.join(os.path.expanduser("~"), ".tdb-tweak")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "last_session.tdbtweak")

    def autosave(self, keep_edits: bool = True):
        """Write the session; periodic autosaves keep unsaved edits (crash recovery)."""
        if self.doc is None or not self.doc.path:
            return
        try:
            d = self.project_dict()
            if not keep_edits:
                d.pop("unsaved_edits", None)
            with open(self.session_path(), "w") as f:
                json.dump(d, f)
        except Exception as ex:
            self._log(f"autosave failed: {ex}")

    def restore_session(self) -> bool:
        p = self.session_path()
        if not os.path.exists(p):
            return False
        try:
            self.open_project(p)
            self._log(f"reopened the last session ({p})")
            return self.doc is not None
        except Exception as ex:
            self._log(f"could not reopen the last session: {ex}")
            return False

    def _update_title(self):
        name = os.path.basename(self.doc.path) if self.doc and self.doc.path else "untitled"
        mod = f"  ({self.doc.modified_count()} changed)" if self.doc and self.doc.modified_count() else ""
        self.setWindowTitle(f"tdb-tweak — {name}{mod}")

    # ===================================================================================== subsystem / phases
    def choose_subsystem(self):
        if self.doc is None:
            return
        dlg = CheckListDialog("Elements to edit", self.doc.element_list(), set(self.subsystem), self, 2)
        if dlg.exec():
            self.subsystem = dlg.checked()
            self.params.set_elements(self.subsystem)
            self._fill_element_combos()

    def _fill_element_combos(self):
        els = self.subsystem
        cur = [c.currentText() for c in self.el]
        for i, c in enumerate(self.el):
            c.blockSignals(True)
            c.clear()
            c.addItems(els)
            if cur[i] in els:
                c.setCurrentText(cur[i])
            elif i < len(els):
                c.setCurrentIndex(i)
            c.blockSignals(False)
        if len(els) == 2 and self.kind.currentData() != "binary":
            self.kind.setCurrentIndex(0)
        self.kind.model().item(1).setEnabled(len(els) >= 3)
        self.kind.model().item(2).setEnabled(len(els) >= 3)
        self._on_elements_changed()

    def diagram_elements(self) -> Tuple[str, ...]:
        n = 2 if self.kind.currentData() == "binary" else 3
        return tuple(c.currentText() for c in self.el[:n])

    def available_phases(self, elements=None) -> List[str]:
        if self.phase_db is None:
            return []
        from pycalphad.core.utils import filter_phases, unpack_species
        comps = sorted(set(elements or self.diagram_elements()) | {"VA"})
        return sorted(filter_phases(self.phase_db, unpack_species(self.phase_db, comps), list(self.phase_db.phases)))

    def choose_phases(self):
        ph = self.available_phases()
        if not ph:
            return
        dlg = CheckListDialog("Phases in the diagram", ph, set(ph) - self.excluded_phases, self, 1)
        if dlg.exec():
            chosen = set(dlg.checked())
            self.excluded_phases = (self.excluded_phases - set(ph)) | (set(ph) - chosen)
            self.stale = True
            self._update_state_label()

    # ===================================================================================== diagram controls
    def _update_kind_widgets(self):
        k = self.kind.currentData()
        rng_T = k in ("binary", "isopleth")
        for w in (self.lbl_T, self.tmin, self.lbl_Tto, self.tmax, self.lbl_Tstep, self.tstep):
            w.setVisible(rng_T)
        for w in (self.lbl_Tsec, self.tsec):
            w.setVisible(k == "ternary")
        for w in (self.lbl_y, self.ymin, self.lbl_yto, self.ymax):
            w.setVisible(k == "ternary")
        for w in (self.lbl_fixed, self.fixed):
            w.setVisible(k == "isopleth")
        for w in (self.el[2], self.el_label[2]):
            w.setVisible(k != "binary")
        self.el_label[0].setText("A" if k != "ternary" else "Corners:")
        self.el_label[1].setText("x:" if k != "ternary" else "")
        self.el_label[2].setText("fixed:" if k == "isopleth" else "")
        self.tielines.setChecked(k == "ternary")
        self._update_range_labels()

    def _update_range_labels(self):
        els = self.diagram_elements() + ("?", "?", "?")
        B = els[1].capitalize()
        self.lbl_x.setText(f"x({B}) from")
        self.lbl_y.setText(f"x({els[2].capitalize()}) from")
        self.lbl_fixed.setText(f"x({els[2].capitalize()}) =")
        self.lbl_xstep.setText("step")
        tu = self.t_unit.currentText()
        for s in (self.tmin, self.tmax, self.tsec):
            s.setSuffix(f" {tu}")
        self.tstep.setSuffix(f" {'K' if tu == 'K' else tu}")

    def _on_kind_changed(self, *a):
        self._update_kind_widgets()
        self._on_elements_changed()

    def _on_elements_changed(self, *a):
        self._update_range_labels()
        self._refresh_zpf_temps()
        self.stale = True
        self._update_state_label()
        self.replot()

    def _on_t_unit_changed(self, new: str):
        old = self._t_unit_prev
        self._t_unit_prev = new
        for s in (self.tmin, self.tmax, self.tsec):
            s.blockSignals(True)
            s.setValue(float(U.t_from_K(U.t_to_K(s.value(), old), new)))
            s.blockSignals(False)
        if (old == "°F") != (new == "°F"):
            f = 9 / 5 if new == "°F" else 5 / 9
            self.tstep.setValue(self.tstep.value() * f)
        self._update_range_labels()
        self.replot()

    def _T_K(self, spin) -> float:
        return float(U.t_to_K(spin.value(), self.t_unit.currentText()))

    def _on_section_T_changed(self):
        if self.kind.currentData() == "ternary":
            self.stale = True
            self._update_state_label()
            self.replot()

    def diagram_settings(self) -> dict:
        """Everything that defines the current diagram (temperatures in K, compositions in at.%)."""
        return {
            "kind": self.kind.currentData(), "elements": list(self.diagram_elements()),
            "t_unit": self.t_unit.currentText(), "x_unit": self.x_unit.currentText(),
            "tmin_K": self._T_K(self.tmin), "tmax_K": self._T_K(self.tmax),
            "tstep": self.tstep.value() * (5 / 9 if self.t_unit.currentText() == "°F" else 1.0),
            "tsec_K": self._T_K(self.tsec), "xmin": self.xmin.value(), "xmax": self.xmax.value(),
            "xstep": self.xstep.value(), "ymin": self.ymin.value(), "ymax": self.ymax.value(),
            "fixed": self.fixed.value(), "pdens": self.pdens.value(), "solver": self.solver.currentData(),
            "cg": self.solver.currentData() == "cg",
            "tielines": self.tielines.isChecked(),
        }

    def apply_diagram_settings(self, g: dict, zoom=None):
        """Set every diagram control from ``g`` (one redraw at the end, no intermediate maps)."""
        widgets = [self.kind, *self.el, self.t_unit, self.x_unit, self.tmin, self.tmax, self.tstep, self.tsec,
                   self.xmin, self.xmax, self.xstep, self.ymin, self.ymax, self.fixed, self.pdens, self.solver,
                   self.tielines]
        for w in widgets:
            w.blockSignals(True)
        try:
            self.kind.setCurrentIndex([k for k, _ in KINDS].index(g.get("kind", "binary")))
            self._update_kind_widgets()
            for c, e in zip(self.el, g.get("elements", [])):
                c.setCurrentText(e)
            self.t_unit.setCurrentText(g.get("t_unit", "K"))
            self._t_unit_prev = self.t_unit.currentText()
            self.x_unit.setCurrentText(g.get("x_unit", "at.%"))
            tu = self.t_unit.currentText()
            self.tmin.setValue(float(U.t_from_K(g.get("tmin_K", 300), tu)))
            self.tmax.setValue(float(U.t_from_K(g.get("tmax_K", 2000), tu)))
            self.tsec.setValue(float(U.t_from_K(g.get("tsec_K", 1000), tu)))
            self.tstep.setValue(g.get("tstep", 10) * (9 / 5 if tu == "°F" else 1.0))
            for name in ("xmin", "xmax", "xstep", "ymin", "ymax", "fixed"):
                if name in g:
                    getattr(self, name).setValue(g[name])
            self.pdens.setValue(g.get("pdens", 500))
            sv = g.get("solver") or ("cg" if g.get("cg") else "pycalphad")
            if not cg_available() and sv in ("cg", "auto"):
                sv = "pycalphad"
            self.solver.setCurrentIndex(max(0, self.solver.findData(sv)))
            self.tielines.setChecked(g.get("tielines", g.get("kind") == "ternary"))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._update_range_labels()
        self._refresh_zpf_temps()
        self._pending_zoom = ("set", zoom)
        self.replot()

    def request_from_settings(self, g: dict) -> Tuple[Optional[MapRequest], str]:
        k = g["kind"]
        els = tuple(g["elements"][: 2 if k == "binary" else 3])
        if len(set(els)) != len(els):
            return None, "Choose different elements."
        missing = [e for e in els if e not in self.subsystem]
        if missing:
            return None, f"Elements {missing} are not in the edited set."
        if k in ("binary", "isopleth") and g["tmax_K"] <= g["tmin_K"]:
            return None, "The upper temperature must be above the lower one."
        if g["xmax"] <= g["xmin"] or (k == "ternary" and g["ymax"] <= g["ymin"]):
            return None, "The upper composition must be above the lower one."
        allowed = [p for p in self.available_phases(els) if p not in self.excluded_phases]
        req = MapRequest(kind=k, elements=els, phases=tuple(allowed) or None,
                         tmin=g["tmin_K"], tmax=g["tmax_K"], tstep=g["tstep"], temperature=g["tsec_K"],
                         xmin=g["xmin"] / 100, xmax=g["xmax"] / 100, xstep=g["xstep"] / 100,
                         ymin=g["ymin"] / 100, ymax=g["ymax"] / 100, fixed=g["fixed"] / 100,
                         use_cg=(g.get("solver") == "cg") or (bool(g.get("cg")) and not g.get("solver")),
                         solver="auto" if g.get("solver") == "auto" else "",
                         global_min_pdens=int(g.get("pdens", 500)))
        if k == "isopleth" and req.xmax + req.fixed > 1:
            req.xmax = 1 - req.fixed
        return req, ""

    def build_request(self) -> Optional[MapRequest]:
        return self.request_from_settings(self.diagram_settings())[0]

    def current_view(self) -> View:
        k = self.kind.currentData()
        return View(kind=k, elements=self.diagram_elements(), t_unit=self.t_unit.currentText(),
                    x_unit=self.x_unit.currentText(), masses=self.doc.masses() if self.doc else {},
                    temperature=self._T_K(self.tsec), fixed=self.fixed.value() / 100,
                    zpf_tolerance=self.zpf_tol.value(), tieline_every=3 if self.tielines.isChecked() else 0)

    # ===================================================================================== mapping
    def _stamp(self):
        return values_stamp(self.doc.compute_text(), self.doc.parameter_values())

    def _current_key(self):
        req = self.build_request()
        return request_key(req) if req is not None else None

    def redraw(self, fast: bool = False):
        """Map the current diagram. ``fast``: warm start from the previous map (used after nudges and commits);
        an explicit Redraw (F5) always maps in full."""
        if self.doc is None:
            return
        req, err = self.request_from_settings(self.diagram_settings())
        if req is None:
            QMessageBox.warning(self, "Diagram", err)
            return
        self._queue = []
        self._map(req, "", fast=bool(fast))

    def _map(self, req: MapRequest, label: str, from_queue: bool = False, values: Optional[Dict] = None,
             fast: bool = False, text: Optional[str] = None) -> bool:
        """Show the cached map for ``req`` with the current values (or ``values``), or start mapping it.

        Returns True when a mapping job was started."""
        ghost = values is not None
        if values is None:
            values = self.doc.parameter_values()
        text = text or self.doc.compute_text()
        key, stamp = request_key(req), values_stamp(text, values)
        hit = self.cache.get(key, stamp)
        if hit is not None and getattr(hit, "warm", False) and not fast and not ghost:
            hit = None                                       # an explicit redraw replaces a fast (warm) map
        if hit is not None:
            if not ghost and key == self._current_key():
                self.result = hit
                self._update_state_label(done=f"up to date ({hit.n_lines} lines; mapped in {hit.seconds:.2f} s)")
                self.replot()
            return False
        if self.runner.running and self._pending is not None:
            if self._pending[0] == key and self._pending[1] == stamp:
                return True                                  # already mapping exactly this
            if self._pending[4]:                             # interrupting "Map all": do that one later
                self._queue.insert(0, (self._pending[3], self._pending[2], self._pending[5], self._pending[6]))
        self._queue = [q for q in self._queue if not (request_key(q[0]) == key and
                                                       (len(q) > 2 and q[2] is not None) == ghost)]
        self._pending = (key, stamp, label, req, from_queue, values if ghost else None, text)
        self._map_started = time.perf_counter()
        self.runner.submit(text, list(values.keys()), values, req, zpf=self.zpf, warm=fast and not ghost,
                           thermo=self.thermo)
        self.cancel_btn.setEnabled(True)
        self._set_state(f"● mapping{' ' + label if label else ''}…", "#0a58ca")
        self._refresh_view_buttons()
        return True

    def _next_in_queue(self):
        while self._queue:
            item = self._queue.pop(0)
            req, label = item[0], item[1]
            values = item[2] if len(item) > 2 else None
            text = item[3] if len(item) > 3 else None
            n_left = len(self._queue)
            if self._map(req, f"{label} ({n_left} more queued)" if n_left else label, from_queue=True,
                         values=values, text=text):
                return

    def _on_progress(self, res: MapResult):
        label = self._pending[2] if self._pending else ""
        self._set_state(f"● mapping{' ' + label if label else ''}… "
                               f"{res.n_lines} lines, {time.perf_counter() - self._map_started:.1f} s", "#0a58ca")
        if request_key(res.request) == self._current_key() and self._pending is not None and self._pending[5] is None:
            self.result = res
            self.replot()

    def _on_finished(self, res: MapResult):
        self.cancel_btn.setEnabled(False)
        key = request_key(res.request)
        was_ghost = self._pending is not None and self._pending[5] is not None
        if self._pending is not None and self._pending[0] == key:
            self.cache.put(key, self._pending[1], res)
        self._pending = None
        if was_ghost:
            self.replot()
            self._next_in_queue()
            return
        msg = f"{res.n_lines} lines, {len(res.invariants)} invariants in {res.seconds:.2f} s" + \
            (" (fast)" if getattr(res, "warm", False) else "")
        ck = self._ghost_result(res.request)
        if res.zpf is not None and res.zpf.n:
            msg += f"  ·  {res.zpf.text()}"
            if ck is not None and ck.zpf is not None and ck.zpf.n:
                src = self._ghost_source(res.request)
                msg += f" ({src[3] if src else 'ghost'} {ck.zpf.rms:.0f})"
        if getattr(res, "thermo", None) is not None and res.thermo.n:
            msg += f"  ·  {res.thermo.text()}"
            if ck is not None and getattr(ck, "thermo", None) is not None and ck.thermo.n:
                msg += f" ({ck.thermo.rms:.2g}σ)"
        if res.message:
            msg += f"  ({res.message})"
        self._log(f"map {'-'.join(res.request.elements)} ({res.request.kind}"
                  f"{', cg' if res.request.use_cg else ''}): {msg}")
        if key == self._current_key():
            self.result = res
            self.replot()
            self.opt.refresh_invariants()
            self._queue_ghost(res.request)
            self._state_tip = ""
            if res.zpf is not None or getattr(res, "thermo", None) is not None:
                self._refresh_zpf_list()
                tips = []
                if res.zpf is not None and res.zpf.worst:
                    tips.append("Worst ZPF points (driving force, J/mol):\n" + "\n".join(
                        f"{a:8.0f}  {b}" for a, b in res.zpf.worst[:6]))
                th = getattr(res, "thermo", None)
                if th is not None and th.worst:
                    tips.append("Worst thermochemical points (σ):\n" + "\n".join(
                        f"{a:8.2f}  {b}" for a, b in th.worst[:6]))
                self._state_tip = "\n\n".join(tips)
        self._update_state_label(done=msg)
        self._next_in_queue()

    def _on_failed(self, msg: str):
        self.opt.failed(msg)
        self.cancel_btn.setEnabled(False)
        self._pending = None
        what = "optimize" if getattr(self.runner, "failed_opt", False) else "mapping"
        self._log(f"{what} failed: " + msg)
        self._set_state(f"● {what} failed (see Log)", "#b00")
        self.tabs.setCurrentWidget(self.log)
        self._next_in_queue()

    def _on_cancelled(self):
        self.opt.cancelled()
        self.cancel_btn.setEnabled(False)
        self._pending = None
        self._queue = []
        self._set_state("● cancelled", "#888")
        self._refresh_view_buttons()

    def _on_values_changed(self, needs_rebuild: bool):
        self.stale = True
        if needs_rebuild:
            self._log("a coefficient became editable: the next map recompiles the models once")
        self._update_state_label()
        self._update_title()

    def _on_committed(self):
        if self.auto_cb.isChecked():
            QTimer.singleShot(0, lambda: self.redraw(fast=True))

    def _update_state_label(self, done: Optional[str] = None):
        self._sync_active_view()
        self._refresh_view_buttons()
        if self.runner.running or self.doc is None:
            return
        key = self._current_key()
        if key is not None and self.cache.get(key, self._stamp()) is not None:
            self._set_state(f"● {done or 'up to date'}", "#198754")
        else:
            self._set_state("● not mapped with these settings/values — F5", "#c77700")

    def _set_state(self, text: str, color: str):
        self.state_lbl.setText(text)
        self.state_lbl.setStyleSheet(f"color:{color};")
        self.state_lbl.setToolTip(text + ("\n\n" + self._state_tip if self._state_tip else ""))

    # ===================================================================================== plotting
    @staticmethod
    def _image_on_view(c: Calibration, view: View) -> bool:
        """True when a visible image belongs to this diagram (a ternary image: to this isothermal section)."""
        if not c.visible or c.kind != view.kind or tuple(c.elements) != tuple(view.elements):
            return False
        if c.kind == "ternary" and c.section_T_K is not None and abs(c.section_T_K - view.temperature) > 0.01:
            return False
        return True

    def _visible_images(self, view: View):
        out, skipped = [], []
        for e in self.images:
            c = e.cal
            if not self._image_on_view(c, view):
                continue
            if U.is_mass(c.x_unit) != U.is_mass(view.x_unit):      # at.% <-> wt.% is not a linear change
                skipped.append(os.path.basename(c.image_path))
                continue
            try:
                arr, extent = e.rectified()
            except Exception as ex:
                self._log(f"image {c.image_path}: {ex}")
                continue
            if c.kind != "ternary":
                # temperature (K/°C/°F) and % vs fraction are linear changes: the image is drawn in the diagram's
                x0, x1, y0, y1 = extent
                f = U.scale(view.x_unit) / U.scale(c.x_unit)
                y0, y1 = (float(U.t_from_K(U.t_to_K(y, c.t_unit), view.t_unit)) for y in (y0, y1))
                extent = (x0 * f, x1 * f, y0, y1)
            out.append((arr, extent, c.alpha))
        if skipped:
            self.statusBar().showMessage("Not shown (at.% vs wt.%: switch the composition unit to see): "
                                         + ", ".join(skipped), 8000)
        return out

    # ----------------------------------------------------------------------------------- marked data points
    def mark_point(self, T: float, comp: Dict[str, float], phase: str, partner: str):
        """A data point marked by hand (e.g. read off a literature image): phase at this composition in
        equilibrium with partner (its composition unknown). Collected in the "Marked points" dataset."""
        from .espei_export import add_mark
        els = tuple(sorted(self.diagram_elements()))
        ds = next((d for d in self.zpf if getattr(d, "marked", False) and tuple(sorted(d.elements)) == els), None)
        if ds is None:
            ds = ZPFDataset(f"marked-points-{'-'.join(els)} (unsaved)", list(els), [], "Marked points",
                            "Marked by hand in tdb-tweak")
            ds.marked = True
            self.zpf.append(ds)
        add_mark(ds, T, phase, comp, partner)
        self._log(f"marked: {phase} (+{partner}) at {T:.6g} K, " +
                  ", ".join(f"x({e})={v:.4f}" for e, v in comp.items()))
        self._refresh_zpf_list()
        self._zpf_changed()

    def save_marked(self):
        from .espei_export import marked_to_dict, write
        marked = [d for d in self.zpf if getattr(d, "marked", False)]
        if not marked:
            QMessageBox.information(self, "Marked points", "No marked points yet: right-click on the diagram ▸ "
                                    "Mark data point here.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for the marked points (ESPEI ZPF datasets)")
        if not folder:
            return
        for d in marked:
            path = os.path.join(folder, d.path.replace(" (unsaved)", "") + ".json")
            write(path, marked_to_dict(d))
            d.path = path
            self._log(f"saved marked points to {path}")
        self._refresh_zpf_list()

    # ----------------------------------------------------------------------------------- ESPEI MCMC polish
    def espei_polish(self):
        if self.doc is None:
            return
        from .espei_polish import EspeiDialog
        symbols = sorted(n for n in self.doc.vvdefs if n not in self.doc.locked and
                         any(r.symbol == n for r in self.doc.rows_in(self.subsystem)))
        default_ds = os.path.dirname(os.path.dirname(self.zpf[0].path)) if self.zpf else ""
        overrides = {d.path: {"weight": d.weight, "enabled": d.enabled} for d in self.zpf + self.thermo
                     if os.path.exists(d.path) and (d.weight != getattr(d, "file_weight", 1.0) or not d.enabled)}
        dlg = EspeiDialog(self.doc.render(), symbols, default_ds, self, overrides=overrides)
        dlg.resultReady.connect(self._apply_espei)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()

    def _apply_espei(self, vals: Dict[str, float]):
        from .paramtable import apply_symbol_values
        n = apply_symbol_values(self.params, vals, "ESPEI MCMC polish")
        self._log(f"ESPEI MCMC polish: {n} values changed")
        self.redraw()

    # ----------------------------------------------------------------------------------- companion plot windows
    def _open_plot(self, win):
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        win.destroyed.connect(lambda *_: self._plot_windows.remove(win) if win in self._plot_windows else None)
        self._plot_windows.append(win)
        win.show()
        self._submit_plot(win)

    def _submit_plot(self, win):
        if self.doc is None:
            return
        got = win.task()
        if got is None:
            return
        kind, args = got
        vals = self.doc.parameter_values()
        tid = self.runner.submit_task(kind, self.doc.compute_text(), list(vals), vals, win.req, args)
        self._task_owner[tid] = win

    def update_plot_windows(self):
        for w in list(self._plot_windows):
            if getattr(w, "auto", True):
                self._submit_plot(w)
            else:
                w.mark_stale()                    # (expensive: recomputed on request)

    def _on_task(self, tid: int, result):
        cb = self._task_callbacks.pop(tid, None)
        if cb is not None:
            cb(result)
            return
        win = self._task_owner.pop(tid, None)
        if win is None or win not in self._plot_windows:
            return
        if any(t > tid and o is win for t, o in self._task_owner.items()):
            return                                    # a newer computation for this window is coming
        if isinstance(result, str):
            win.show_error(result)
        else:
            win.show_result(result)

    def open_gx(self, T: float):
        from .plotwin import GxWindow
        req = self.build_request()
        if req is None or req.kind != "binary":
            return
        self._open_plot(GxWindow(req, T, self.colors, self.t_unit.currentText(), self))

    def open_thermo(self, T: float):
        """A thermochemical property of the phases across the binary at T, with the loaded data."""
        from .plotwin import ThermoWindow
        from .thermo import plottable_outputs
        req = self.build_request()
        if req is None or req.kind != "binary":
            return
        outs = plottable_outputs(self.thermo, req.elements[:2]) or ["HM_MIX", "HM_FORM", "SM_MIX"]
        outs = sorted(outs, key=lambda o: (o != "HM_MIX", o))
        win = ThermoWindow(req, T, outs, lambda: [d for d in self.thermo if d.enabled], self.colors,
                           self.t_unit.currentText(), self)
        win.refresh = lambda: self._submit_plot(win)
        self._open_plot(win)

    def open_step(self, comp: Dict[str, float]):
        from .plotwin import StepWindow
        req = self.build_request()
        if req is None:
            return
        if req.kind == "ternary":
            tmin, tmax = self._T_K(self.tmin), self._T_K(self.tmax)
        else:
            tmin, tmax = req.tmin, req.tmax
        self._open_plot(StepWindow(req, comp, tmin, tmax, self.colors, self.t_unit.currentText(), self))

    # ----------------------------------------------------------------------------------- equilibrium probe
    def probe(self, T: float, x: Dict[str, float]):
        if self.doc is None:
            return
        req = self.build_request()
        if req is None:
            return
        from PyQt6.QtGui import QCursor
        self._probe_pos = QCursor.pos()
        self.statusBar().showMessage("computing the equilibrium…", 3000)
        vals = self.doc.parameter_values()
        self.runner.submit_probe(self.doc.compute_text(), list(vals), vals, req, T, x)

    def _on_probe(self, point, result):
        from PyQt6.QtWidgets import QToolTip
        T, x = point
        tu = self.t_unit.currentText()
        head = f"Equilibrium at {U.t_from_K(T, tu):.6g} {tu}, " + \
            ", ".join(f"x({e.capitalize()}) = {v * 100:.3g} %" for e, v in x.items())
        if isinstance(result, str):
            text = head + "\n" + result
        else:
            others = []
            if isinstance(result, tuple):
                result, others = result
            lines = [head]
            for ph, frac, comp in sorted(result, key=lambda t: -t[1]):
                c = ", ".join(f"{e.capitalize()} {v * 100:.4g}" for e, v in comp.items())
                lines.append(f"  {ph:<14s} {frac * 100:6.2f} %   ({c} at.%)")
            if others:
                lines.append("Not stable here (J/mol above the tangent plane, at its closest composition):")
                for ph, df, comp in others[:6]:
                    c = ", ".join(f"{e.capitalize()} {v * 100:.4g}" for e, v in comp.items())
                    lines.append(f"  {ph:<14s} {df:8.0f}   ({c} at.%)" if c else f"  {ph:<14s} {df:8.0f}")
            text = "\n".join(lines)
        self._log(text.replace("\n", " | "))
        QToolTip.showText(getattr(self, "_probe_pos", self.canvas.mapToGlobal(self.canvas.rect().center())),
                          f"<pre>{text}</pre>", self.canvas, self.canvas.rect(), 15000)

    def check_artifacts(self):
        if self.doc is None:
            return
        req = self.build_request()
        if req is None:
            return
        self.statusBar().showMessage("checking for artifacts (solids far above the melting points, high-T "
                                     "miscibility gaps, liquid at 300 K, negative heat capacities)…", 5000)
        vals = self.doc.parameter_values()
        self.runner.submit_scan(self.doc.compute_text(), list(vals), vals, req)

    def _on_scan(self, findings):
        if isinstance(findings, str):
            QMessageBox.warning(self, "Artifact check", findings)
            return
        from .artifacts import continuity_findings, parameter_findings
        if self.doc is not None:
            findings = list(findings) + parameter_findings(self.doc, self.subsystem) + \
                continuity_findings(self.doc, self.subsystem)
        if not findings:
            QMessageBox.information(self, "Artifact check", "No artifacts found: no solid stable far above the "
                                    "melting points, no high-temperature miscibility gap, no liquid at 300 K, no "
                                    "negative heat capacity, no parameter beyond its per-atom range, no jump between "
                                    "temperature ranges.")
            return
        for f in findings:
            self._log(f"artifact check ({f.severity}): {f.text}")
        QMessageBox.warning(self, "Artifact check", "\n".join(("⚠ " if f.severity == "warning" else "• ") + f.text
                                                              for f in findings))

    # ----------------------------------------------------------------------------------- checkpoint & ghost
    def checkpoint_values(self) -> Optional[Dict[str, float]]:
        """The checkpoint as parameter values of the current compute database."""
        if self.doc is None or self.checkpoint is None:
            return None
        vals = {}
        for name in self.doc.parameter_values():
            if name in self.doc.vvdefs:
                vals[name] = self.checkpoint["vv"].get(name, self.doc.vv_orig[name])
            else:
                rid = next((r.rid for r in self.doc.rows if r.symbol == name), None)
                vals[name] = self.checkpoint["coef"].get(rid, self.doc.coef_orig.get(rid, 0.0))
        return vals

    def _ghost_source(self, req):
        """(request, values, compute text, label) of the ghost map, or None."""
        if not self.ghost_on or req is None or self.doc is None:
            return None
        if self.reference is not None:
            from dataclasses import replace
            rreq = replace(req, phases=None)       # the reference's own phases of this system
            return rreq, self.reference.parameter_values(), self.reference.compute_text(), \
                os.path.basename(self.reference.path or "reference")
        ck = self.checkpoint_values()
        if ck is None or ck == self.doc.parameter_values():
            return None
        return req, ck, self.doc.compute_text(), "checkpoint"

    def _ghost_result(self, req) -> Optional[MapResult]:
        src = self._ghost_source(req)
        if src is None:
            return None
        rreq, vals, text, _ = src
        return self.cache.get(request_key(rreq), values_stamp(text, vals))

    def _queue_ghost(self, req):
        src = self._ghost_source(req)
        if src is None:
            return
        rreq, vals, text, label = src
        if self.cache.get(request_key(rreq), values_stamp(text, vals)) is None:
            self._queue.insert(0, (rreq, f"ghost ({label})", vals, text))

    def compare_with_tdb(self):
        path, _ = QFileDialog.getOpenFileName(self, "Compare with TDB", self.settings.value("last_dir", ""),
                                              "TDB files (*.tdb *.TDB);;All files (*)")
        if path:
            self.set_reference(path)

    def set_reference(self, path: str):
        try:
            self.reference = TDBDocument.from_file(path)
        except Exception as ex:
            QMessageBox.critical(self, "Compare with TDB", str(ex))
            return
        self.ghost_on = True
        self.ghost_act.setChecked(True)
        self._show_reference_column()
        self._log(f"comparing with {path}: it is drawn as the grey ghost; its values are in the table's "
                  f"Reference column")
        req = self.build_request()
        if req is not None:
            self._queue_ghost(req)
            if not self.runner.running:
                self._next_in_queue()
        self.replot()

    def _show_reference_column(self):
        from .tdbmodel import ReferenceValues
        if self.reference is None or self.doc is None:
            self.params.set_reference(None)
            return
        self.params.set_reference(ReferenceValues(self.doc, self.reference),
                                  os.path.basename(self.reference.path or "reference"))

    def stop_comparing(self):
        self.reference = None
        self._show_reference_column()
        self._log("stopped comparing: the ghost shows the checkpoint again")
        self.replot()

    def save_checkpoint(self):
        if self.doc is None:
            return
        self.checkpoint = {"vv": dict(self.doc.vv_values), "coef": dict(self.doc.coef_values)}
        self._log("checkpoint saved: the ghost now shows these parameters")
        self.statusBar().showMessage("Checkpoint saved (Ctrl+Shift+K reverts to it)", 4000)
        self.replot()

    def revert_to_checkpoint(self):
        if self.doc is None or self.checkpoint is None:
            return
        from .paramtable import apply_symbol_values
        vals = {n: v for n, v in self.checkpoint["vv"].items()}
        for r in self.doc.rows:
            if r.kind == "COEF" and r.rid in self.checkpoint["coef"]:
                vals[r.symbol] = self.checkpoint["coef"][r.rid]
        n = apply_symbol_values(self.params, vals, "revert to checkpoint")
        self._log(f"reverted {n} values to the checkpoint")
        if n:
            self.redraw()

    def toggle_ghost(self):
        self.ghost_on = self.ghost_act.isChecked()
        if self.ghost_on:
            req = self.build_request()
            if req is not None and not self.runner.running:
                self._queue_ghost(req)
                self._next_in_queue()
        self.replot()

    def replot(self):
        if self.doc is None:
            self.figure.clear()
            self.canvas.draw_idle()
            return
        view = self.current_view()
        res = self._result_for_display(view)
        if self.zpf_misfit_cb.isChecked() and res is not None and getattr(res, "zpf", None) is not None:
            view.zpf_misfit = res.zpf.per_tieline
        key = (view.kind, view.elements, view.t_unit, view.x_unit, view.temperature if view.kind == "ternary" else 0)
        if self._pending_zoom is not None:                 # a saved view was just applied
            self._zoom = self._pending_zoom[1]
            self._pending_zoom = None
        elif key != self._view_key:
            self._zoom = None
        else:
            cur = self._axes_limits()
            if cur is not None and self._last_drawn is not None and cur != self._last_drawn:
                self._zoom = cur                           # the user zoomed or panned since the last draw
        limits = self._zoom
        images = self._visible_images(view)
        self._mark_image_list()
        try:
            ghost = self._ghost_result(self.build_request())
            ax, self._zpf_artists = draw_all(self.figure, view, res, self.zpf, images, self.colors, limits,
                                             ghost=ghost)
        except Exception as ex:
            self._log(f"drawing failed: {ex}")
            return
        if limits is None:
            if images and view.kind != "ternary":
                x0 = min(i[1][0] for i in images)
                x1 = max(i[1][1] for i in images)
                y0 = min(i[1][2] for i in images)
                y1 = max(i[1][3] for i in images)
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
        self.opt.draw_overlay(ax)
        self.ab.apply()
        self._update_ab_button()
        src = self._ghost_source(self.build_request())
        if src is not None and self._ghost_result(self.build_request()) is not None:
            ax.text(0.01, 0.01, f"grey: {src[3]}", transform=ax.transAxes, fontsize=8, color="#888", zorder=10)
        self._last_drawn = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
        self._view_key = key
        self.toolbar.update()
        self.canvas.draw_idle()

    def toggle_ab(self):
        """Both → literature image only → computed diagram only (from the drawn figure: no mapping)."""
        if self.ab.cycle() is None:
            self.statusBar().showMessage("No literature image on this diagram to compare with.", 4000)
        self._update_ab_button()

    def _update_ab_button(self):
        from .abcompare import LABELS
        self.ab_btn.setText(LABELS[self.ab.mode])

    def _axes_limits(self):
        if not self.figure.axes:
            return None
        ax = self.figure.axes[0]
        return (tuple(ax.get_xlim()), tuple(ax.get_ylim()))

    def _result_for_display(self, view: View) -> Optional[MapResult]:
        """The up-to-date map of the current settings if cached, else the newest map of them (old values),
        else the last map of the same diagram type and elements."""
        if self.doc is not None:
            key = self._current_key()
            if key is not None:
                hit = self.cache.get(key, self._stamp())
                if hit is not None:
                    return hit
                if self.result is not None and request_key(self.result.request) == key:
                    return self.result
                old = self.cache.latest_for(key)
                if old is not None:
                    return old
        res = self.result
        if res is not None and (res.request.kind != view.kind or tuple(res.request.elements) != view.elements):
            return None
        if res is not None and view.kind == "ternary" and abs(res.request.temperature - view.temperature) > 1e-6:
            return None
        return res

    def reset_view(self):
        self._zoom = None
        self._last_drawn = None
        self._view_key = None
        self.figure.clear()
        self.replot()

    # ===================================================================================== saved views
    def _build_views_bar(self) -> QToolBar:
        bar = QToolBar()
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        bar.setStyleSheet(
            "QToolBar { border: 0; spacing: 4px; }"
            "QToolButton { padding: 2px 9px; border: 1px solid #b8b8b8; border-radius: 4px; }"
            "QToolButton:checked { background: #0a58ca; color: white; border-color: #0a58ca; }")
        self.views_bar = bar
        self._view_buttons: List[QToolButton] = []
        for i in range(9):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda i=i: self.apply_view(i))
        self._rebuild_views_bar()
        return bar

    def _rebuild_views_bar(self):
        bar = self.views_bar
        bar.clear()
        self._view_buttons = []
        bar.addWidget(QLabel(" Views: "))
        if not self.views:
            hint = QLabel("none yet — set up a diagram you will come back to and press “+ Save view”")
            hint.setStyleSheet("color: #888;")
            bar.addWidget(hint)
        for i, v in enumerate(self.views):
            b = QToolButton()
            b.setText(v.name)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, i=i: self.apply_view(i))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, i=i, b=b: self._view_menu(i, b.mapToGlobal(pos)))
            bar.addWidget(b)
            self._view_buttons.append(b)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        add = QToolButton()
        add.setText("+ Save view")
        add.setToolTip("Save the current diagram (type, elements, ranges, section, units, solver and zoom) as a button")
        add.clicked.connect(self.save_view)
        bar.addWidget(add)
        mall = QToolButton()
        mall.setText("Map all views")
        mall.setToolTip("Map every saved view with the current values, one after another in the background,\n"
                        "so switching between them is instant (views not mapped with the current values are italic)")
        mall.clicked.connect(self.map_all_views)
        bar.addWidget(mall)
        self._refresh_view_buttons()

    def _refresh_view_buttons(self):
        if not getattr(self, "_view_buttons", None):
            return
        stamp = self._stamp() if self.doc is not None else None
        running = self._pending[0] if (self._pending is not None and self.runner.running) else None
        for i, (b, v) in enumerate(zip(self._view_buttons, self.views)):
            b.setChecked(i == self._active_view)
            req = self.request_from_settings(v.settings)[0] if self.doc is not None else None
            k = request_key(req) if req is not None else None
            fresh = k is not None and self.cache.get(k, stamp) is not None
            f = QFont(b.font())
            f.setItalic(not fresh)
            b.setFont(f)
            state = "map up to date" if fresh else ("mapping now…" if k is not None and k == running
                                                    else "not mapped with the current values")
            short = f"Ctrl+{i + 1}" if i < 9 else ""
            b.setToolTip(f"{v.name}\n{state}\n{short}  ·  right-click: update, rename, move, delete")

    def apply_view(self, i: int):
        if self.doc is None or not (0 <= i < len(self.views)):
            return
        v = self.views[i]
        req, err = self.request_from_settings(v.settings)
        if req is None:
            self.statusBar().showMessage(f"View “{v.name}”: {err}", 8000)
            return
        self._active_view = i
        self.apply_diagram_settings(v.settings, zoom=[tuple(v.limits[0]), tuple(v.limits[1])]
                                    if v.limits else None)
        self._map(req, v.name)
        self._update_state_label()

    def _current_zoom(self):
        cur = self._axes_limits()
        if cur is not None and self._last_drawn is not None and cur != self._last_drawn:
            return cur
        return self._zoom

    def save_view(self):
        if self.doc is None:
            return
        g = self.diagram_settings()
        zoom = self._current_zoom()
        name, ok = QInputDialog.getText(self, "Save view", "Button name:", text=auto_name(g, zoom is not None))
        if not ok or not name.strip():
            return
        self.views.append(SavedView(name.strip(), g, [list(zoom[0]), list(zoom[1])] if zoom else None))
        self._active_view = len(self.views) - 1
        self._rebuild_views_bar()
        if len(self.views) >= 2:
            self.pool.warm_up()              # start the "Map all views" processes in the background

    def _view_menu(self, i: int, pos):
        m = QMenu(self)
        upd = m.addAction("Update to the current diagram and zoom")
        ren = m.addAction("Rename…")
        m.addSeparator()
        left = m.addAction("Move left")
        right = m.addAction("Move right")
        left.setEnabled(i > 0)
        right.setEnabled(i < len(self.views) - 1)
        m.addSeparator()
        dele = m.addAction("Delete")
        a = m.exec(pos)
        if a is None:
            return
        v = self.views[i]
        if a == upd:
            zoom = self._current_zoom()
            v.settings = self.diagram_settings()
            v.limits = [list(zoom[0]), list(zoom[1])] if zoom else None
            self._active_view = i
        elif a == ren:
            name, ok = QInputDialog.getText(self, "Rename view", "Button name:", text=v.name)
            if ok and name.strip():
                v.name = name.strip()
        elif a in (left, right):
            j = i - 1 if a == left else i + 1
            self.views[i], self.views[j] = self.views[j], self.views[i]
            if self._active_view in (i, j):
                self._active_view = j if self._active_view == i else i
        elif a == dele:
            del self.views[i]
            if self._active_view == i:
                self._active_view = None
            elif self._active_view is not None and self._active_view > i:
                self._active_view -= 1
        self._rebuild_views_bar()

    def _sync_active_view(self):
        """Un-highlight the active view once the diagram settings no longer match it."""
        if self._active_view is None or self.doc is None:
            return
        if self._active_view >= len(self.views) or \
                not same_diagram(self.views[self._active_view].settings, self.diagram_settings()):
            self._active_view = None

    def map_all_views(self):
        if self.doc is None or not self.views:
            return
        order = list(range(len(self.views)))
        if self._active_view is not None:
            order.remove(self._active_view)
            order.insert(0, self._active_view)
        stamp = self._stamp()
        jobs = []
        for i in order:
            req, err = self.request_from_settings(self.views[i].settings)
            if req is None:
                self._log(f"view “{self.views[i].name}” skipped: {err}")
            elif self.cache.get(request_key(req), stamp) is None:
                jobs.append((req, self.views[i].name))
        if not jobs:
            self.statusBar().showMessage("Every saved view is already mapped with the current values.", 5000)
            return
        if len(jobs) >= 2:
            try:
                self._map_in_pool(jobs)
                return
            except Exception as ex:
                self._log(f"parallel mapping unavailable ({ex}); mapping one after another")
        self._queue = jobs
        if not self.runner.running:
            self._next_in_queue()

    def _map_in_pool(self, jobs):
        vals = self.doc.parameter_values()
        text = self.doc.compute_text()
        stamp = values_stamp(text, vals)
        for req, label in jobs:
            fut = self.pool.submit(text, list(vals), vals, req, zpf=self.zpf, thermo=self.thermo)
            self._pool_jobs.append((fut, request_key(req), stamp, label))
        self._pool_total = len(self._pool_jobs)
        self._set_state(f"● mapping {len(jobs)} views in parallel…", "#0a58ca")
        self._pool_timer.start()

    def _poll_pool(self):
        still = []
        for fut, key, stamp, label in self._pool_jobs:
            if not fut.done():
                still.append((fut, key, stamp, label))
                continue
            try:
                res = fut.result()
            except Exception as ex:
                self._log(f"map of view “{label}” failed: {ex}")
                continue
            self.cache.put(key, stamp, res)
            self._log(f"map {label}: {res.n_lines} lines in {res.seconds:.2f} s (parallel)")
            if key == self._current_key() and stamp == self._stamp():
                self.result = res
                self.replot()
                self.opt.refresh_invariants()
        self._pool_jobs = still
        self._refresh_view_buttons()
        if still:
            done = self._pool_total - len(still)
            self._set_state(f"● mapping views in parallel… {done}/"
                                   f"{self._pool_total}", "#0a58ca")
        else:
            self._pool_timer.stop()
            self._update_state_label(done=f"{self._pool_total} views mapped")

    def _on_pick(self, ev):
        art = ev.artist
        info = getattr(art, "zpf_info", None)
        if not info or not len(ev.ind):
            return
        i = int(ev.ind[0])
        self.statusBar().showMessage(info[i], 10000)
        self._picked_T = art.zpf_T[i]
        self.map_picked_btn.setEnabled(self.kind.currentData() == "ternary")
        self.map_picked_btn.setText(f"Map section at {self._picked_T:.6g} K (picked point)")

    def export_figure(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export figure", "", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            self.figure.savefig(path, dpi=200, bbox_inches="tight")

    # ===================================================================================== images
    def add_image(self):
        if self.doc is None:
            QMessageBox.information(self, "Images", "Open a TDB first (the elements come from it).")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Add literature image", self.settings.value("img_dir", ""),
                                              "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif)")
        if not path:
            return
        self.settings.setValue("img_dir", os.path.dirname(path))
        cal = Calibration.load_sidecar(path)
        if cal is not None and QMessageBox.question(
                self, "Calibration found", "This image has a saved calibration. Use it?") != QMessageBox.StandardButton.Yes:
            cal = None
        if cal is None:
            kind = self.kind.currentData()
            cal = Calibration(path, kind=kind, t_unit=self.t_unit.currentText(), x_unit=self.x_unit.currentText())
            cal.elements = list(self.diagram_elements())
            if kind == "ternary":
                cal.mode = "points"
                full = 100.0 if cal.x_unit.endswith("%") else 1.0
                cal.bounds = [0.0, full, 0.0, full]
                cal.section_T_K = self._T_K(self.tsec)             # this isothermal section only
            else:
                full = 100.0 if cal.x_unit.endswith("%") else 1.0
                cal.bounds = [0.0, full, float(self.tmin.value()), float(self.tmax.value())]
            cal.default_points()
            dlg = CalibrationDialog(path, self.subsystem, cal, parent=self)
            if not dlg.exec():
                return
            cal = dlg.cal
        elif cal.kind == "ternary" and cal.section_T_K is None and self.kind.currentData() == "ternary":
            cal.section_T_K = self._T_K(self.tsec)                 # an older calibration: this section
        cal.image_path = os.path.abspath(cal.image_path)
        self.images.append(ImageEntry(cal))
        self._refresh_image_list(select=len(self.images) - 1)
        self._apply_image_setup(cal)

    def calibrate_image(self):
        i = self.img_list.currentRow()
        if i < 0 or self.doc is None:
            return
        e = self.images[i]
        import copy
        dlg = CalibrationDialog(e.cal.image_path, sorted(set(self.subsystem) | set(e.cal.elements)),
                                copy.deepcopy(e.cal), parent=self)
        if dlg.exec():
            e.cal = dlg.cal
            self._refresh_image_list(select=i)
            self._apply_image_setup(e.cal)

    def remove_image(self):
        i = self.img_list.currentRow()
        if i >= 0:
            del self.images[i]
            self._refresh_image_list()
            self.replot()

    def _refresh_image_list(self, select: Optional[int] = None):
        self.img_list.blockSignals(True)
        self.img_list.clear()
        for e in self.images:
            c = e.cal
            label = f"{os.path.basename(c.image_path)}  —  {'-'.join(x.capitalize() for x in c.elements)} " \
                    f"{c.kind}, {c.x_unit}" + ("" if c.kind == "ternary" else f", {c.t_unit}")
            if c.kind == "ternary" and c.section_T_K is not None:
                tu = self.t_unit.currentText()
                label += f", {float(U.t_from_K(c.section_T_K, tu)):.6g} {tu}"
            it = QListWidgetItem(label)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if c.visible else Qt.CheckState.Unchecked)
            it.setToolTip(c.image_path)
            self.img_list.addItem(it)
        self.img_list.blockSignals(False)
        self._mark_image_list()
        if select is not None:
            self.img_list.setCurrentRow(select)

    def _mark_image_list(self):
        """Grey the images that belong to another diagram or isothermal section than the one shown."""
        if not hasattr(self, "img_list") or self.doc is None:
            return
        view = self.current_view()
        grey = self.palette().color(self.palette().ColorGroup.Disabled, self.palette().ColorRole.Text)
        normal = self.palette().color(self.palette().ColorRole.Text)
        self.img_list.blockSignals(True)          # (item changes would read as check-box clicks)
        try:
            for i, e in enumerate(self.images):
                it = self.img_list.item(i)
                if it is None:
                    continue
                c = e.cal
                here = c.kind == view.kind and tuple(c.elements) == tuple(view.elements) and not (
                    c.kind == "ternary" and c.section_T_K is not None
                    and abs(c.section_T_K - view.temperature) > 0.01)
                it.setForeground(normal if here else grey)
                it.setToolTip(c.image_path + ("" if here else
                                              "\n(another diagram or section: check it to switch there)"))
        finally:
            self.img_list.blockSignals(False)
        self.img_list.viewport().update()

    def _on_image_toggled(self, item: QListWidgetItem):
        i = self.img_list.row(item)
        cal = self.images[i].cal
        cal.visible = item.checkState() == Qt.CheckState.Checked
        if cal.visible:
            self._apply_image_setup(cal)
        else:
            self.replot()

    def _on_image_selected(self, i: int):
        if 0 <= i < len(self.images):
            self.alpha.blockSignals(True)
            self.alpha.setValue(int(self.images[i].cal.alpha * 100))
            self.alpha.blockSignals(False)

    def _on_alpha(self, v: int):
        i = self.img_list.currentRow()
        if 0 <= i < len(self.images):
            self.images[i].cal.alpha = v / 100
            self.replot()

    def _apply_image_setup(self, cal: Calibration):
        """Switch the diagram to the image's type and elements (and to wt.% / at.% if the image uses the other;
        temperature units and % vs fraction are converted when the image is drawn)."""
        missing = [e for e in cal.elements if e not in self.subsystem]
        if missing:
            self.statusBar().showMessage(f"The image needs elements {missing} that are not in the edited set", 8000)
            self.replot()
            return
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex([k for k, _ in KINDS].index(cal.kind))
        self.kind.blockSignals(False)
        self._update_kind_widgets()
        for c, e in zip(self.el, cal.elements):
            c.blockSignals(True)
            c.setCurrentText(e)
            c.blockSignals(False)
        if cal.kind == "ternary" and cal.section_T_K is not None:
            self.tsec.blockSignals(True)
            self.tsec.setValue(float(U.t_from_K(cal.section_T_K, self.t_unit.currentText())))
            self.tsec.blockSignals(False)
        if U.is_mass(cal.x_unit) != U.is_mass(self.x_unit.currentText()):   # the T unit and % vs fraction convert
            self.x_unit.setCurrentText(cal.x_unit)
        self._view_key = None
        self._on_elements_changed()

    def fit_ranges_to_image(self):
        view = self.current_view()
        cands = [e.cal for e in self.images if self._image_on_view(e.cal, view)]
        if not cands or self.doc is None:
            QMessageBox.information(self, "Fit ranges", "No visible image for this diagram.")
            return
        c = cands[0]
        b0, b1, c0, c1 = c.bounds
        masses = self.doc.masses()
        if c.kind in ("binary", "isopleth"):
            A, B = c.elements[0], c.elements[1]
            if c.kind == "binary":
                xs = U.binary_x_from_display(np.array([b0, b1]), A, B, masses, c.x_unit)
            else:
                xs = np.array([b0, b1]) / U.scale(c.x_unit)
            self.xmin.setValue(max(0.0, float(np.min(xs)) * 100))
            self.xmax.setValue(min(100.0, float(np.max(xs)) * 100))
            tu = self.t_unit.currentText()
            self.tmin.setValue(float(U.t_from_K(U.t_to_K(min(c0, c1), c.t_unit), tu)))
            self.tmax.setValue(float(U.t_from_K(U.t_to_K(max(c0, c1), c.t_unit), tu)))
        else:
            A, B, C = c.elements
            s = U.scale(c.x_unit)
            corners = [(b, cc) for b in (b0, b1) for cc in (c0, c1) if b + cc <= s + 1e-9]
            fr = [U.x_from_display({B: b, C: cc}, [A, B, C], masses, c.x_unit) for b, cc in corners]
            self.xmin.setValue(max(0.0, min(f[B] for f in fr) * 100))
            self.xmax.setValue(min(100.0, max(f[B] for f in fr) * 100))
            self.ymin.setValue(max(0.0, min(f[C] for f in fr) * 100))
            self.ymax.setValue(min(100.0, max(f[C] for f in fr) * 100))
        self.stale = True
        self._update_state_label()

    # ===================================================================================== ZPF
    def add_zpf_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "ZPF datasets", self.settings.value("zpf_dir", ""),
                                                "ESPEI datasets (*.json)")
        if paths:
            self.settings.setValue("zpf_dir", os.path.dirname(paths[0]))
            self._add_zpf(paths)

    def add_zpf_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of ZPF datasets", self.settings.value("zpf_dir", ""))
        if d:
            self.settings.setValue("zpf_dir", d)
            self._add_zpf([d])

    def _add_zpf(self, paths: List[str]):
        """Load ESPEI datasets: ZPF data and thermochemical data (fixed-configuration, activities)."""
        from . import thermo
        ds, msgs = load_paths(paths)
        known = {d.path for d in self.zpf}
        new = [d for d in ds if d.path not in known]
        self.zpf += new
        tds, tmsgs = thermo.load_paths(paths)
        tknown = {d.path for d in self.thermo}
        tnew = [d for d in tds if d.path not in tknown]
        self.thermo += tnew
        for m in msgs + tmsgs:
            self._log(f"data: {m}")
        unresolved = sum(1 for d in tnew if d.excluded is None)
        self._log(f"data: loaded {len(new)} ZPF and {len(tnew)} thermochemical datasets"
                  + (f" ({unresolved} with tags not defined in an ESPEI input YAML next to the data: skipped)"
                     if unresolved else ""))
        self._refresh_zpf_list()
        self._zpf_changed()

    def _data_items(self):
        return [("zpf", d) for d in self.zpf] + [("thermo", d) for d in self.thermo]

    def remove_zpf(self):
        i = self.zpf_list.currentRow()
        items = self._data_items()
        if 0 <= i < len(items):
            kind, d = items[i]
            (self.zpf if kind == "zpf" else self.thermo).remove(d)
            self._refresh_zpf_list()
            self._zpf_changed()

    def clear_zpf(self):
        self.zpf, self.thermo = [], []
        self._refresh_zpf_list()
        self.replot()

    def _data_menu(self, pos):
        """Right-click on datasets: their weight (ESPEI's ``weight``: σ / weight in the fits and thermo score)."""
        items = self._data_items()
        rows = sorted({self.zpf_list.row(it) for it in self.zpf_list.selectedItems()})
        at = self.zpf_list.row(self.zpf_list.itemAt(pos)) if self.zpf_list.itemAt(pos) is not None else -1
        if at >= 0 and at not in rows:
            rows = [at]
        sel = [items[i][1] for i in rows if 0 <= i < len(items)]
        if not sel:
            return
        m = QMenu(self)
        cur = {d.weight for d in sel}
        title = f"Weight ({len(sel)} datasets)" if len(sel) > 1 else f"Weight (now ×{sel[0].weight:g})"
        wm = m.addMenu(title)
        for w_ in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0):
            a = wm.addAction("×0 — leave out of scores and fits" if w_ == 0 else f"×{w_:g}")
            a.setCheckable(True)
            a.setChecked(cur == {w_})
            a.triggered.connect(lambda _=False, w_=w_: self.set_data_weight(sel, w_))
        wm.addAction("Other…").triggered.connect(lambda: self._ask_data_weight(sel))
        if any(d.weight != getattr(d, "file_weight", 1.0) for d in sel):
            wm.addSeparator()
            wm.addAction("Back to the file's weight").triggered.connect(
                lambda: self.set_data_weight(sel, None))
        m.exec(self.zpf_list.mapToGlobal(pos))

    def _ask_data_weight(self, sel):
        w_, ok = QInputDialog.getDouble(self, "Dataset weight", "Weight (uncertainty = ESPEI's σ / weight):",
                                        float(sel[0].weight), 0.0, 1e6, 3)
        if ok:
            self.set_data_weight(sel, w_)

    def set_data_weight(self, datasets, weight: Optional[float]):
        for d in datasets:
            d.weight = float(getattr(d, "file_weight", 1.0) if weight is None else weight)
        self._log("data: weight " + ("reset to the files' values" if weight is None else f"×{weight:g}") +
                  " for " + ", ".join(d.label for d in datasets))
        self._refresh_zpf_list()
        self._zpf_changed()

    @staticmethod
    def _weight_tag(d) -> str:
        w_, fw = d.weight, getattr(d, "file_weight", 1.0)
        if w_ == fw and w_ == 1.0:
            return ""
        return f"  ×{w_:g}" + ("" if w_ == fw else f" (file ×{fw:g})")

    def _refresh_zpf_list(self):
        self.zpf_list.blockSignals(True)
        self.zpf_list.clear()
        score = self.result.zpf if (self.result is not None and getattr(self.result, "zpf", None)) else None
        tscore = self.result.thermo if (self.result is not None and getattr(self.result, "thermo", None)) else None
        for d in self.zpf:
            n = len(d.tielines)
            txt = f"{d.label}  [{'-'.join(sorted(d.elements))}, {n} tie-lines]{self._weight_tag(d)}"
            if score is not None and d.path in score.per_dataset:
                rms, k = score.per_dataset[d.path]
                txt += f"  —  {rms:.0f} J/mol"
            it = QListWidgetItem(txt)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if d.enabled else Qt.CheckState.Unchecked)
            it.setToolTip(f"{d.path}\nphases: {', '.join(d.phases)}\n{d.comment}\n"
                          "J/mol: RMS driving force of its points against the current parameters (0 = perfect)\n"
                          "Right-click: weight (σ / weight in the fits, as in ESPEI; ×0 leaves it out)")
            self.zpf_list.addItem(it)
        for d in self.thermo:
            txt = f"[{d.output}] {d.label}  ({'-'.join(sorted(d.elements))}, {', '.join(d.phases)}){self._weight_tag(d)}"
            if d.disabled:
                txt += "  — disabled in the file"
            elif d.excluded is None:
                txt += "  — tags unknown, skipped"
            elif tscore is not None and d.path in tscore.per_dataset:
                rms, k = tscore.per_dataset[d.path]
                txt += f"  —  {rms:.2g}σ"
            it = QListWidgetItem(txt)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if d.enabled else Qt.CheckState.Unchecked)
            it.setToolTip(f"{d.path}\n{d.comment}\nσ: RMS of (model − data) / ESPEI's standard deviation "
                          "(HM 500 J/mol, SM and CPM 0.2 J/mol/K, activities 500 J/mol in μ) / weight\n"
                          "Right-click: weight (×0 leaves it out)")
            self.zpf_list.addItem(it)
        self.zpf_list.blockSignals(False)
        self._refresh_zpf_temps()

    def _on_zpf_toggled(self, item: QListWidgetItem):
        self._data_items()[self.zpf_list.row(item)][1].enabled = item.checkState() == Qt.CheckState.Checked
        self._refresh_zpf_temps()
        self._zpf_changed()

    def _zpf_changed(self):
        """Cached maps carry the ZPF score of the data loaded when they were made: map again."""
        self.cache.clear()
        self._plots_timer.start()
        self.replot()
        if self.result is not None and self.doc is not None:
            self.redraw()

    def _refresh_zpf_temps(self):
        self.zpf_temps.clear()
        if self.kind.currentData() != "ternary":
            self.zpf_temps.addItem("(for ternary isothermal sections)")
            return
        tu = self.t_unit.currentText()
        for T, n in temperatures(self.zpf, self.diagram_elements()):
            it = QListWidgetItem(f"{T:g} K  ({U.t_from_K(T, tu):.6g} {tu})  —  {n} tie-lines")
            it.setData(Qt.ItemDataRole.UserRole, T)
            self.zpf_temps.addItem(it)

    def _on_zpf_temp_activated(self, item: QListWidgetItem):
        T = item.data(Qt.ItemDataRole.UserRole)
        if T is not None:
            self._map_section_at(float(T))

    def _map_at_picked(self):
        if self._picked_T is not None:
            self._map_section_at(self._picked_T)

    def _map_section_at(self, T: float):
        self.tsec.setValue(float(U.t_from_K(T, self.t_unit.currentText())))
        self.redraw()

    # ===================================================================================== projects
    def project_dict(self) -> dict:
        d = {
            "version": 1,
            "tdb": self.doc.path if self.doc else None,
            "subsystem": self.subsystem,
            "excluded_phases": sorted(self.excluded_phases),
            "diagram": self.diagram_settings(),
            "views": [v.to_dict() for v in self.views],
            "images": [e.cal.to_dict() for e in self.images],
            "zpf": [{"path": z.path, "enabled": z.enabled, "weight": z.weight} for z in self.zpf
                    if os.path.exists(z.path)],
            "thermo": [{"path": z.path, "enabled": z.enabled, "weight": z.weight} for z in self.thermo],
            "zpf_tolerance": self.zpf_tol.value(),
            "table": {"sort": self.params.sort_combo.currentIndex(), "nonvv": self.params.show_nonvv.isChecked(),
                      "lower": self.params.show_lower.isChecked()},
            "optimizer": self.opt.state(),
            "marked": [_marked_to_json(z) for z in self.zpf if getattr(z, "marked", False)
                       and not os.path.exists(z.path)],                 # saved ones are listed under "zpf"
        }
        if self.doc is not None:
            import hashlib
            d["tdb_sha1"] = hashlib.sha1(self.doc.text.encode()).hexdigest()
            d["locked"] = sorted(self.doc.locked)
            d["unsaved_edits"] = {
                "vv": {k: v for k, v in self.doc.vv_values.items() if v != self.doc.vv_orig[k]},
                "coef": {str(k): v for k, v in self.doc.coef_values.items() if v != self.doc.coef_orig[k]},
            }
        return d

    def save_project_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save project", self.settings.value("last_dir", ""),
                                              "tdb-tweak project (*.tdbtweak)")
        if path:
            if not path.endswith(".tdbtweak"):
                path += ".tdbtweak"
            with open(path, "w") as f:
                json.dump(self.project_dict(), f, indent=1)
            self._log(f"project saved to {path}")

    def open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", self.settings.value("last_dir", ""),
                                              "tdb-tweak project (*.tdbtweak)")
        if path:
            self.open_project(path)

    def open_project(self, path: str):
        with open(path) as f:
            d = json.load(f)
        base = os.path.dirname(os.path.abspath(path))

        def res(p):
            return p if (p is None or os.path.isabs(p)) else os.path.join(base, p)

        if d.get("tdb") and not self.open_tdb(res(d["tdb"]), d.get("subsystem")):
            return
        self.excluded_phases = set(d.get("excluded_phases", []))
        t = d.get("table", {})
        self.params.sort_combo.setCurrentIndex(t.get("sort", 1))
        self.params.show_nonvv.setChecked(t.get("nonvv", False))
        self.params.show_lower.setChecked(t.get("lower", True))
        g = d.get("diagram", {})
        if g:
            self.apply_diagram_settings(g)
        self.views = [SavedView.from_dict(v) for v in d.get("views", [])]
        self._active_view = None
        self._rebuild_views_bar()
        self.images = []
        for c in d.get("images", []):
            c = dict(c)
            c["image_path"] = res(c["image_path"])
            self.images.append(ImageEntry(Calibration.from_dict(c)))
        self._refresh_image_list()
        self.zpf = []
        zp = [res(z["path"]) for z in d.get("zpf", [])]
        if zp:
            ds, msgs = load_paths([p for p in zp if os.path.exists(p)])
            en = {res(z["path"]): z for z in d.get("zpf", [])}
            for x in ds:
                x.enabled = en.get(x.path, {}).get("enabled", True)
                x.weight = float(en.get(x.path, {}).get("weight", x.weight))
            self.zpf = ds
        self.thermo = []
        tp = [res(z["path"]) for z in d.get("thermo", [])]
        if tp:
            from . import thermo as _thermo
            tds, _ = _thermo.load_paths([p for p in tp if os.path.exists(p)])
            ten = {res(z["path"]): z for z in d.get("thermo", [])}
            for x in tds:
                x.enabled = ten.get(x.path, {}).get("enabled", True)
                x.weight = float(ten.get(x.path, {}).get("weight", x.weight))
            self.thermo = tds
        for m in d.get("marked", []):
            try:
                self.zpf.append(_marked_from_json(m))
            except (KeyError, TypeError, ValueError) as ex:
                self._log(f"marked points could not be restored: {ex}")
        self.zpf_tol.setValue(d.get("zpf_tolerance", 5))
        self._refresh_zpf_list()
        if self.doc is not None and d.get("locked"):
            known = {r.symbol for r in self.doc.rows}
            self.doc.locked = {x for x in d["locked"] if x in known}
            self.params.model.refresh_values()
        ed = d.get("unsaved_edits", {})
        import hashlib
        if self.doc is not None and (ed.get("vv") or ed.get("coef")) and d.get("tdb_sha1") and \
                d["tdb_sha1"] != hashlib.sha1(self.doc.text.encode()).hexdigest():
            self._log("the TDB file changed since the session was saved: its unsaved edits were not restored")
            ed = {}
        if self.doc is not None and (ed.get("vv") or ed.get("coef")):
            for r in self.doc.rows:
                if r.kind == "VV" and r.symbol in ed.get("vv", {}):
                    self.doc.set_value(r, ed["vv"][r.symbol])
                elif r.kind == "COEF" and str(r.rid) in ed.get("coef", {}):
                    self.doc.set_value(r, ed["coef"][str(r.rid)])
            self._log("restored unsaved edits from the project")
            self.params.rebuild()
            self._update_title()
        if self.opt.restore(d.get("optimizer")):
            self._log("coefficients chosen for the optimizer became parameters; mapping again with them")
            self.redraw()
        self.replot()

    # ===================================================================================== misc
    def _log(self, msg: str):
        self.log.appendPlainText(time.strftime("%H:%M:%S  ") + msg)
        _file_log(msg)

    # keys and gestures that are not menu items (the menus' own shortcuts are collected automatically)
    EXTRA_KEYS = [
        ("Parameter table", "↑ / ↓", "Choose a parameter"),
        ("Parameter table", "Alt+↑ / Alt+↓", "Change the value by one step (a: 100 J/mol, b: 0.1 J/mol/K, …); "
                                             "repeated steps are one undo step"),
        ("Parameter table", "Alt+Shift+↑ / ↓", "Ten steps"),
        ("Parameter table", "Ctrl+L", "Lock / unlock the selected rows"),
        ("Parameter table", "Double-click or type", "Edit a value"),
        ("Saved views", "Ctrl+1 … Ctrl+9", "Switch to view 1 … 9"),
        ("Diagram", "Right-click", "Targets, nodes, forced tie triangles and reactions, data marks, equilibrium "
                                   "here, G–x curve, thermochemistry, step plot, export"),
        ("Diagram", "Drag a target handle", "Move the feature (live drag: parameters follow; one undo step)"),
        ("Data list", "Right-click", "Dataset weight"),
        ("Image calibration", "Wheel", "Zoom"),
        ("Image calibration", "Right-drag, middle-drag or Shift+drag", "Pan"),
        ("Image calibration", "Drag a marker", "Move a calibration point"),
    ]

    def shortcut_rows(self):
        """(where, keys, what) for every menu item with a shortcut, then the other keys and gestures."""
        rows = []

        def walk(menu, path):
            for a in menu.actions():
                if a.menu() is not None:
                    walk(a.menu(), path + [a.menu().title().replace("&", "")])
                elif not a.isSeparator() and not a.shortcut().isEmpty():
                    rows.append((" ▸ ".join(path), a.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                                 a.text().replace("&", "").split("\t")[0]))
        for a in self.menuBar().actions():
            if a.menu() is not None:
                walk(a.menu(), [a.menu().title().replace("&", "")])
        extra = list(self.EXTRA_KEYS)
        if sys.platform == "darwin":             # the menus show macOS symbols; Qt's Ctrl is ⌘ there
            def mac(k):
                return k.replace("Ctrl+", "⌘").replace("Alt+Shift+", "⌥⇧").replace("Alt+", "⌥").replace("Shift+", "⇧")
            extra = [(w_, mac(k), d) for w_, k, d in extra]
        return rows + extra

    def show_shortcuts(self):
        from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem
        rows = self.shortcut_rows()
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard shortcuts")
        t = QTableWidget(len(rows), 3)
        t.setHorizontalHeaderLabels(["Where", "Keys", "Does"])
        for i, row in enumerate(rows):
            for j, c in enumerate(row):
                t.setItem(i, j, QTableWidgetItem(c))
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        lay = QVBoxLayout(dlg)
        lay.addWidget(t)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        dlg.resize(820, 560)
        dlg.exec()

    # ----------------------------------------------------------------------------------- invariant reactions
    def show_reactions(self):
        """Diagram ▸ Invariant Reactions: the reactions and congruent points of the current map in a table."""
        view = self.current_view()
        if self.doc is None:
            return
        if view.kind not in ("binary", "ternary"):
            QMessageBox.information(self, "Invariant reactions", "Binary diagrams and ternary isothermal sections "
                                                                 "only.")
            return
        res = self._result_for_display(view)
        if res is None:
            QMessageBox.information(self, "Invariant reactions", "Map this diagram first (F5).")
            return
        if view.kind == "binary" and res.invariants:
            vals = self.doc.parameter_values()
            tid = self.runner.submit_task("reactions", self.doc.compute_text(), list(vals), vals, res.request,
                                          {"result": res})
            self._task_callbacks[tid] = lambda out: self._reactions_dialog(
                view, res, None if isinstance(out, str) else out)
            self.statusBar().showMessage("classifying the reactions…", 3000)
        else:
            self._reactions_dialog(view, res, None)

    def _reactions_dialog(self, view, res, classes):
        from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem
        from . import reactions as R
        tu = self.t_unit.currentText()
        ghost = self._ghost_result(res.request)
        src = self._ghost_source(res.request)
        table = R.rows(view, res, classes, ghost, tu)
        heads = list(R.HEADERS)
        heads[1] = "Reaction (on cooling)" if view.kind == "binary" else "Phases"
        heads[2] = f"T ({tu})"
        unit = view.x_unit
        heads[3] = f"Compositions ({unit} {view.elements[1].capitalize()})" if view.kind == "binary" else \
            f"Compositions ({unit})"
        if ghost is not None and view.kind == "binary":
            heads[4] = f"ΔT vs {src[3] if src else 'ghost'} (K)"
        else:
            heads, table = heads[:4], [r[:4] for r in table]
        current = self.cache.get(self._current_key(), self._stamp()) is res if self._current_key() else False
        dlg = QDialog(self)
        system = "-".join(e.capitalize() for e in view.elements)
        dlg.setWindowTitle(f"Invariant reactions — {system}" +
                           (f" at {float(U.t_from_K(res.request.temperature, tu)):.6g} {tu}"
                            if view.kind == "ternary" else ""))
        lay = QVBoxLayout(dlg)
        notes = []
        if not table:
            notes.append("No invariant reactions or congruent points on this map.")
        if not current:
            notes.append("From the last map of this diagram: the values have changed since (F5 to update).")
        if view.kind == "binary" and classes is None and res.invariants:
            notes.append("The reaction types could not be worked out.")
        if notes:
            lay.addWidget(QLabel("\n".join(notes)))
        t = QTableWidget(len(table), len(heads))
        t.setHorizontalHeaderLabels(heads)
        for i, row in enumerate(table):
            for j, c in enumerate(row):
                t.setItem(i, j, QTableWidgetItem(c))
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(t)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        for label, fn in (("Copy (tab-separated)", R.to_tsv), ("Copy as Markdown", R.to_markdown)):
            b = bb.addButton(label, QDialogButtonBox.ButtonRole.ActionRole)
            b.clicked.connect(lambda _=False, f=fn: QApplication.clipboard().setText(f(heads, table)))
        bb.rejected.connect(dlg.close)
        lay.addWidget(bb)
        dlg.resize(900, 140 + 26 * max(3, len(table)))
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._reactions_dlg = dlg
        dlg.show()
        return dlg, heads, table

    def open_log_folder(self):
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.session_path())))

    def closeEvent(self, ev):
        if not self._confirm_discard():
            ev.ignore()
            return
        # the session reopens next time; edits the user just chose to discard are not carried over
        self.autosave(keep_edits=False)
        self.runner.shutdown()
        self.pool.shutdown()
        super().closeEvent(ev)


def log_path() -> str:
    return os.path.join(os.path.dirname(MainWindow.session_path()), "tdb-tweak.log")


def _file_log(msg: str):
    try:
        p = log_path()
        if os.path.exists(p) and os.path.getsize(p) > 2_000_000:        # keep the log small
            os.replace(p, p + ".old")
        with open(p, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + msg + "\n")
    except Exception:
        pass


def _install_excepthook():
    """Uncaught errors go to the log file and a message box (there is no console with pythonw on Windows)."""
    import traceback

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        _file_log("UNCAUGHT ERROR\n" + text)
        try:
            QMessageBox.critical(None, "tdb-tweak error",
                                 f"{etype.__name__}: {value}\n\nDetails are in {log_path()} "
                                 f"(Help ▸ Open Log Folder).")
        except Exception:
            pass
    sys.excepthook = hook


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setOrganizationName("tdb-tweak")
    _install_excepthook()
    _file_log(f"start (Python {sys.version.split()[0]}, {sys.platform})")
    app.setApplicationName("tdb-tweak")
    w = MainWindow()
    w.show()
    files = [a for a in argv[1:] if not a.startswith("-")]
    for a in files:
        if a.endswith(".tdbtweak"):
            w.open_project(a)
        elif a.lower().endswith(".tdb"):
            w.open_tdb(a)
    if not files and "--fresh" not in argv:
        w.restore_session()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
