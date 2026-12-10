"""Window sizes that fit the screen they open on (a 1920×1080 or a laptop screen as well as a large monitor)."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication, QPainter
from PyQt6.QtWidgets import QLabel, QSizePolicy, QWidget


def available(widget: QWidget):
    """Usable area (no menu bar / task bar) of the screen the widget is on, or of the primary screen."""
    scr = None
    try:
        scr = widget.screen()
    except Exception:
        pass
    if scr is None:
        scr = QGuiApplication.primaryScreen()
    return None if scr is None else scr.availableGeometry()


def fit_to_screen(widget: QWidget, w: int, h: int, frac: float = 0.92):
    """Resize to w×h, or to ``frac`` of the available screen area when that is smaller."""
    g = available(widget)
    if g is not None:
        w = min(w, int(g.width() * frac))
        h = min(h, int(g.height() * frac))
    widget.resize(max(w, 200), max(h, 150))


class ElidedLabel(QLabel):
    """A one-line plain-text label that shrinks with its layout and ends in "…" when cut (full text in the
    tooltip unless another tooltip is set)."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(60)

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        s.setWidth(60)
        return s

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        fm = self.fontMetrics()
        r = self.contentsRect()
        text = fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, r.width())
        p.drawText(r, int(self.alignment()) | int(Qt.AlignmentFlag.AlignVCenter), text)
