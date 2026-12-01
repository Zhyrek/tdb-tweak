"""Quick A/B comparison of the computed diagram with the literature image(s) under it.

The toggle cycles: both → literature image only → computed diagram only → both.  It never maps or redraws the
diagram from data: it only hides groups of the artists already on the axes, and the rendered bitmap of each mode is
kept, so after a mode has been shown once switching to it again just copies the pixels back (milliseconds).  Any
other redraw (a new map, zoom, pan, a resize, a live edit) drops the stored bitmaps.

Groups: the literature images (``ax.images``); the frame (axes, ticks, title, a ternary's triangle and grid: artists
with gid "frame"), always shown; everything else (boundaries, tie-lines, labels, legend, data, targets) is the
computed diagram.
"""
from __future__ import annotations

from typing import Dict, Optional

MODES = ("both", "image", "tdb")
LABELS = {"both": "A/B: both", "image": "A/B: image only", "tdb": "A/B: TDB only"}
BANNER = {"image": "literature image only", "tdb": "computed diagram only"}


class ABToggle:
    def __init__(self, figure, canvas):
        self.figure, self.canvas = figure, canvas
        self.mode = "both"
        self._bitmaps: Dict[str, object] = {}
        self._own = False
        self._banner = None
        canvas.mpl_connect("draw_event", self._on_draw)

    # --------------------------------------------------------------------------------------------- artists
    def _ax(self):
        return self.figure.axes[0] if self.figure.axes else None

    @staticmethod
    def _groups(ax):
        images = list(ax.images)
        frame = set(id(a) for a in ax.get_children() if a.get_gid() == "frame")
        keep = {id(ax.patch), id(ax.xaxis), id(ax.yaxis)}
        keep |= {id(getattr(ax, k)) for k in ("title", "_left_title", "_right_title") if hasattr(ax, k)}
        keep |= {id(s) for s in ax.spines.values()}
        img_ids = {id(a) for a in images}
        computed = [a for a in ax.get_children()
                    if id(a) not in img_ids and id(a) not in frame and id(a) not in keep and a.get_gid() != "ab-banner"]
        return images, computed

    def has_image(self) -> bool:
        ax = self._ax()
        return ax is not None and bool(ax.images)

    def apply(self):
        """Show the artists of the current mode (after a replot the new artists are all visible)."""
        ax = self._ax()
        if ax is None:
            return
        if self.mode != "both" and not ax.images:
            self.mode = "both"                       # nothing to compare on this diagram
        images, computed = self._groups(ax)
        for a in images:
            a.set_visible(self.mode != "tdb")
        for a in computed:
            a.set_visible(self.mode != "image")
        if self._banner is None or self._banner.axes is not ax:
            self._banner = ax.text(0.99, 0.99, "", transform=ax.transAxes, ha="right", va="top", fontsize=9,
                                   color="#a0006d", fontweight="bold", zorder=20, gid="ab-banner")
        self._banner.set_text(BANNER.get(self.mode, ""))
        self._banner.set_visible(self.mode != "both")

    # --------------------------------------------------------------------------------------------- cycling
    def cycle(self) -> Optional[str]:
        """Next mode; returns it, or None when this diagram has no literature image."""
        if not self.has_image():
            self.mode = "both"
            return None
        self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)])
        return self.mode

    def set_mode(self, mode: str):
        self.mode = mode
        self.apply()
        bg = self._bitmaps.get(mode)
        if bg is not None:
            self.canvas.restore_region(bg)          # the stored pixels of this mode: no rendering at all
            self.canvas.blit(self.figure.bbox)
            return
        self._own = True
        try:
            self.canvas.draw()                       # first time in this mode (since the last change): render once
        finally:
            self._own = False

    def _on_draw(self, ev):
        if not self._own:
            self._bitmaps.clear()                    # the diagram changed: the stored bitmaps are out of date
        try:
            self._bitmaps[self.mode] = self.canvas.copy_from_bbox(self.figure.bbox)
        except Exception:
            pass

    def invalidate(self):
        self._bitmaps.clear()
