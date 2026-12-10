"""Small companion plot windows (G-x curves, step plots) that follow parameter edits, and figure export."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QFileDialog, QLabel, QMenu, QVBoxLayout, QWidget

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import units as U
from .diagram import PhaseColors
from .screenfit import fit_to_screen


def export_figure(parent, fig, default_name: str = "figure.png"):
    path, _ = QFileDialog.getSaveFileName(parent, "Export figure", default_name,
                                          "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


class PlotWindow(QWidget):
    """A tool window with a matplotlib figure; right-click: Export figure…"""
    kind = ""

    def __init__(self, title: str, colors: PhaseColors, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle(title)
        fit_to_screen(self, 720, 520)
        self.colors = colors
        self.figure = Figure(figsize=(7, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.status = QLabel("computing…")
        self.status.setStyleSheet("color:#666;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.status)
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._menu)
        self.t_unit = "K"
        self.x_unit_pct = True

    def _menu(self, pos):
        m = QMenu(self)
        m.addAction("Export figure…").triggered.connect(
            lambda: export_figure(self, self.figure, self.windowTitle().replace(" ", "_") + ".png"))
        m.exec(QCursor.pos())

    def task(self):
        """(kind, args) of the computation to run with the current parameters."""
        raise NotImplementedError

    def show_result(self, res):
        raise NotImplementedError

    def show_error(self, msg: str):
        self.status.setText(f"<span style='color:#b00'>{msg}</span>")


class GxWindow(PlotWindow):
    kind = "gx"

    def __init__(self, req, T: float, colors: PhaseColors, t_unit: str, parent=None):
        A, B = req.elements[0], req.elements[1]
        super().__init__(f"G–x {A.capitalize()}-{B.capitalize()} at {U.t_from_K(T, t_unit):.6g} {t_unit}",
                         colors, parent)
        self.req, self.T, self.t_unit = req, float(T), t_unit
        self._limits = None

    def task(self):
        return "gx", {"T": self.T}

    def show_result(self, r: Dict):
        ax0 = self.figure.axes[0] if self.figure.axes else None
        keep = (tuple(ax0.get_xlim()), tuple(ax0.get_ylim())) if (ax0 is not None and self._limits is not None and
                                                                  (tuple(ax0.get_xlim()), tuple(ax0.get_ylim())) != self._limits) else None
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        gA, gB = r["ref"]
        ref = lambda x: (1 - x) * gA + x * gB
        A, B = r["elements"]
        lo, hi = [], []
        for ph, (x, g) in sorted(r["curves"].items()):
            d = (g - ref(x)) / 1000.0
            hi.append(np.nanmax(d))
            if len(x) == 1:
                ax.scatter(x * 100, d, s=40, color=self.colors(ph), zorder=4, label=ph, edgecolor="black", lw=0.6)
            else:
                ax.plot(x * 100, d, color=self.colors(ph), lw=1.6, label=ph)
            lo.append(np.nanmin(d))
        for x1, g1, x2, g2, phs in r["tangents"]:
            ax.plot([x1 * 100, x2 * 100], [(g1 - ref(x1)) / 1000, (g2 - ref(x2)) / 1000], color="black", lw=1.0,
                    ls="--", zorder=5)
            ax.scatter([x1 * 100, x2 * 100], [(g1 - ref(x1)) / 1000, (g2 - ref(x2)) / 1000], color="black", s=12,
                       zorder=6)
        ax.set_xlim(0, 100)
        if lo:
            bottom, top = min(lo), max(hi)
            pad = 0.12 * max(abs(bottom), 1.0)
            ax.set_ylim(bottom - pad, min(top, 0.0) + pad)
        ax.axhline(0, color="#bbb", lw=0.6)
        ax.set_xlabel(f"{B.capitalize()} (at.%)")
        ax.set_ylabel("G − G(pure-element line)  (kJ/mol)")
        ax.set_title(f"{U.t_from_K(r['T'], self.t_unit):.6g} {self.t_unit}   (dashed: common tangents of the equilibrium)",
                     fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        if keep:
            ax.set_xlim(*keep[0])
            ax.set_ylim(*keep[1])
        self._limits = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.status.setText("Follows your parameter edits.")


class StepWindow(PlotWindow):
    kind = "step"

    def __init__(self, req, comp: Dict[str, float], tmin: float, tmax: float, colors: PhaseColors, t_unit: str,
                 parent=None):
        txt = ", ".join(f"{e.capitalize()} {x * 100:.3g}" for e, x in comp.items())
        super().__init__(f"Step plot at {txt} at.%", colors, parent)
        self.req, self.comp, self.tmin, self.tmax, self.t_unit = req, dict(comp), float(tmin), float(tmax), t_unit

    def task(self):
        return "step", {"comp": self.comp, "tmin": self.tmin, "tmax": self.tmax}

    def show_result(self, r: Dict):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        T = U.t_from_K(r["T"], self.t_unit)
        for ph, f in sorted(r["fractions"].items()):
            ax.plot(T, f, color=self.colors(ph), lw=1.6, label=ph)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(float(T[0]), float(T[-1]))
        ax.set_xlabel(f"Temperature ({self.t_unit})")
        ax.set_ylabel("Phase fraction")
        txt = ", ".join(f"x({e.capitalize()}) = {x * 100:.3g} %" for e, x in r["composition"].items())
        ax.set_title(txt, fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.status.setText("Follows your parameter edits.")


class ThermoWindow(PlotWindow):
    """A thermochemical property (HM_MIX, HM_FORM, SM_MIX, …) of each phase across a binary at one temperature, with
    the loaded data; follows parameter edits."""
    kind = "thermo"

    def __init__(self, req, T: float, outputs, datasets, colors: PhaseColors, t_unit: str, parent=None):
        from PyQt6.QtWidgets import QComboBox, QHBoxLayout
        A, B = req.elements[0], req.elements[1]
        super().__init__(f"Thermochemistry {A.capitalize()}-{B.capitalize()} at {U.t_from_K(T, t_unit):.6g} {t_unit}",
                         colors, parent)
        self.req, self.T, self.t_unit, self.datasets = req, float(T), t_unit, datasets
        self.output = QComboBox()
        for o in outputs:
            self.output.addItem(o)
        row = QHBoxLayout()
        row.addWidget(QLabel("Property:"))
        row.addWidget(self.output)
        row.addStretch(1)
        self.layout().insertLayout(1, row)
        self.output.currentIndexChanged.connect(lambda *_: self.refresh())
        self.refresh = lambda: None                       # set by the main window (submits the computation)

    def task(self):
        ds = self.datasets() if callable(self.datasets) else self.datasets
        return "thermo", {"T": self.T, "output": self.output.currentText(), "datasets": list(ds)}

    def show_result(self, r: Dict):
        from .thermo import UNIT
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        prop = r["output"].split("_")[0]
        unit, f = UNIT.get(prop, ("", 1.0))
        A, B = r["elements"]
        for ph in sorted(r["curves"]):
            x, y = r["curves"][ph]
            if len(x) == 1:
                ax.scatter(x * 100, y * f, s=40, color=self.colors(ph), edgecolor="black", lw=0.6, zorder=4, label=ph)
            else:
                ax.plot(x * 100, y * f, color=self.colors(ph), lw=1.6, label=ph)
        markers = "osD^v<>pXh"
        labels = sorted({p[0] for p in r["points"]})
        for (lab, ph, x, val, Td, mv) in r["points"]:
            m = markers[labels.index(lab) % len(markers)]
            ax.plot([x * 100, x * 100], [val * f, mv * f], color=self.colors(ph), lw=0.8, alpha=0.7, zorder=3)
            ax.scatter([x * 100], [val * f], marker=m, s=28, facecolor=self.colors(ph), edgecolor="black", lw=0.6,
                       zorder=5)
        for lab in labels:
            Ts = sorted({p[4] for p in r["points"] if p[0] == lab})
            tt = ", ".join(f"{U.t_from_K(t, self.t_unit):.6g}" for t in Ts[:3]) + ("…" if len(Ts) > 3 else "")
            ax.scatter([], [], marker=markers[labels.index(lab) % len(markers)], s=28, facecolor="white",
                       edgecolor="black", lw=0.6, label=f"{lab} ({tt} {self.t_unit})")
        ax.axhline(0, color="#bbb", lw=0.6)
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"{B.capitalize()} (at.%)")
        ax.set_ylabel(f"{r['output']}  ({unit})")
        ax.set_title(f"Curves: {U.t_from_K(r['T'], self.t_unit):.6g} {self.t_unit}, each phase in its most stable "
                     f"state. Lines from the data: the model at that configuration and T", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        n = len(r["points"])
        self.status.setText(f"{n} data points. Follows your parameter edits." if n else
                            "No data for this property in this system (Data tab). Follows your parameter edits.")


SPANS = (0.1, 0.3, 1.0, 3.0, 10.0)


class ProfileWindow(PlotWindow):
    """Error vs value of one optimizer parameter: the optimizer's cost (Σ (miss / tolerance)² over the targets,
    held features and fitted data, plus the norm) as that parameter alone is swept around its current value, every
    other parameter as it is.  Shows where the minimum lies, how sharply the targets pin the parameter down and
    where a target jumps or stops being solvable.  Not recomputed on every edit (a sweep is ~25 solves): it says
    when the parameters have changed, and Recompute runs it again."""
    kind = "profile"
    auto = False

    def __init__(self, label: str, build, apply_value, colors: PhaseColors, parent=None):
        from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QPushButton
        super().__init__(f"Error vs value: {label}", colors, parent)
        self.build = build                    # span (× per-iteration limit) -> (request, args) or an error text
        self.apply_value = apply_value        # value -> None (sets the parameter, one undo step)
        self.req = None
        self.result = None
        self._cursor_x = None
        self.span = QComboBox()
        for s_ in SPANS:
            self.span.addItem(f"± {s_:g} × max change / iteration", s_)
        self.span.setCurrentIndex(SPANS.index(1.0))
        self.span.setToolTip("Range of the sweep around the current value, in the parameter's per-iteration limit "
                             "(the optimizer's Max Δ / iter)")
        self.recompute_btn = QPushButton("Recompute")
        row = QHBoxLayout()
        row.addWidget(QLabel("Range:"))
        row.addWidget(self.span)
        row.addStretch(1)
        row.addWidget(self.recompute_btn)
        self.layout().insertLayout(1, row)
        self.refresh = lambda: None           # set by the main window (submits the computation)
        self.span.currentIndexChanged.connect(lambda *_: self.refresh())
        self.recompute_btn.clicked.connect(lambda: self.refresh())
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_click)

    def task(self):
        got = self.build(float(self.span.currentData()))
        if isinstance(got, str):
            self.show_error(got)
            return None
        self.req, args = got
        import threading
        if getattr(self, "_cancel", None) is not None:
            self._cancel.set()                     # a newer sweep replaces the running one
        self._cancel = args["cancel"] = threading.Event()
        self.status.setText("computing… (31 values, each one solve of every target)")
        return "profile", args

    def closeEvent(self, ev):
        if getattr(self, "_cancel", None) is not None:
            self._cancel.set()
        super().closeEvent(ev)

    def mark_stale(self):
        if self.result is not None:
            self.status.setText("<span style='color:#c77700'>Parameters changed since this sweep — "
                                "Recompute.</span>")

    def _on_motion(self, ev):
        self._cursor_x = ev.xdata if ev.inaxes else None

    def _on_click(self, ev):
        if ev.dblclick and ev.inaxes and ev.xdata is not None and ev.button == 1:
            self.apply_value(float(ev.xdata))

    def _menu(self, pos):
        m = QMenu(self)
        pr = self.result
        if pr is not None:
            if self._cursor_x is not None:
                x = float(self._cursor_x)
                m.addAction(f"Set {pr['name']} to {x:.6g} (here)").triggered.connect(lambda: self.apply_value(x))
            best = self._best(pr)
            if best is not None:
                m.addAction(f"Set {pr['name']} to {best[0]:.6g} (lowest error)").triggered.connect(
                    lambda: self.apply_value(best[0]))
            m.addSeparator()
        m.addAction("Export figure…").triggered.connect(
            lambda: export_figure(self, self.figure, f"error-vs-{pr['name'] if pr else 'value'}.png"))
        m.exec(QCursor.pos())

    @staticmethod
    def _best(pr):
        tot = np.asarray(pr["total"], dtype=float)
        if not np.isfinite(tot).any():
            return None
        i = int(np.nanargmin(tot))
        return float(pr["values"][i]), float(tot[i])

    def show_result(self, pr: Dict):
        self.result = pr
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        xs = np.asarray(pr["values"], dtype=float)
        tot = np.asarray(pr["total"], dtype=float)
        ok = np.isfinite(tot)
        pos = tot[ok & (tot > 0)]
        log = len(pos) > 1 and pos.max() / max(pos.min(), 1e-12) > 50
        floor = max(pos.min() * 0.3, 1e-6) if len(pos) else 1e-6
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
                   "#bcbd22", "#7f7f7f"]
        parts = [(k, np.asarray(v, dtype=float)) for k, v in pr["parts"].items()]
        def shown(y):                         # log axis: zeros drawn at the floor; nan (unsolvable) stays a gap
            return np.where(np.isfinite(y) & (y <= 0), floor, y) if log else y

        if len(parts) > 1:
            for k, (lab, y) in enumerate(parts):
                ax.plot(xs, shown(y), color=palette[k % len(palette)], lw=1.2, marker=".", ms=3, label=lab)
        ax.plot(xs, shown(tot), color="black", lw=2.0, marker="o", ms=3.5, label="total", zorder=5)
        if (~ok).any():
            ax.scatter(xs[~ok], np.full((~ok).sum(), 0.0), marker="x", color="#b00", s=30, zorder=6,
                       transform=ax.get_xaxis_transform(), clip_on=False,
                       label="a target cannot be solved here")
        ax.axvline(pr["current"], color="#555", ls="--", lw=1.0, label="current value")
        best = self._best(pr)
        if best is not None and abs(best[0] - pr["current"]) > 1e-12:
            ax.axvline(best[0], color="#198754", ls=":", lw=1.2, label="lowest error")
        if log:
            ax.set_yscale("log")
        ax.set_xlim(float(xs.min()), float(xs.max()))
        ax.set_xlabel(f"{pr['label']}")
        ax.set_ylabel("error  Σ (miss / tolerance)²")
        ax.set_title("Only this parameter changes; every other value as it is now", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        bad = int((~ok).sum())
        cur = pr.get("current_total", np.nan)
        txt = []
        if best is not None:
            txt.append(f"current {pr['current']:.6g}: error {cur:.4g}" if np.isfinite(cur) else
                       f"current {pr['current']:.6g}")
            txt.append(f"lowest {best[1]:.4g} at {best[0]:.6g} ({(best[0] - pr['current']) / pr['limit']:+.2g} × limit)")
        if bad:
            txt.append(f"{bad} of {len(xs)} values unsolvable")
        self.status.setText("; ".join(txt) + ". Double-click the plot (or right-click) to set the parameter there.")
