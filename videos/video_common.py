"""Shared helpers for the silent explainer videos in videos/.

Every video is a list of Segment objects rendered in order. A segment has a
caption (one short sentence, mathtext allowed), an optional chapter name shown
in the top-left corner, an optional formula shown large in a dedicated area,
and a `draw` callback that updates the figure for a progress s in [0, 1].
The duration of a segment follows from the time needed to read its caption
and formula, so the viewer never needs to pause.

Before rendering, `check_layout` draws one frame per segment and fails if a
text object falls outside the figure: captions that overflow are caught here,
not by watching the video.

Requires numpy, matplotlib and ffmpeg.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

FPS = 30
W, H, DPI = 12.8, 7.2, 100
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "0.55"
URL = "github.com/GabrieleOliva/laplacian-at-work"
TITLE = "The Graph Laplacian at Work"

plt.rcParams.update({"font.size": 13, "mathtext.fontset": "dejavusans",
                     "axes.spines.top": False, "axes.spines.right": False})


class Segment:
    """One step of a video.

    caption   sentence at the bottom of the frame ('' for none)
    draw      callable(s) with s in [0, 1], updating the artists
    chapter   label in the top-left corner (kept until changed)
    formula   large mathtext line in the formula area ('' for none)
    seconds   duration; by default computed from the reading time
    hold      fraction of the segment, at the end, during which s stays 1
    """

    def __init__(self, caption="", draw=None, chapter=None, formula="",
                 seconds=None, hold=0.25):
        self.caption, self.draw, self.chapter = caption, draw, chapter
        self.formula, self.hold = formula, hold
        words = len(_plain(caption).split()) + 0.6 * len(_plain(formula).split())
        self.seconds = seconds if seconds is not None else max(3.5, 1.5 + words / 2.6)


def _plain(text):
    """Rough word count of a mathtext string."""
    out, inmath = [], False
    for ch in text:
        if ch == "$":
            inmath = not inmath
            out.append(" x ")
        elif not inmath:
            out.append(ch)
    return "".join(out)


AUTHOR = "Gabriele Oliva"
SITE = "coseritylab.it"
SERIES = ["Graphs and their matrices", "One least-squares problem", "Average consensus",
          "Laplacian graph drawing", "Spectral clustering",
          "Ranking from sparse pairwise comparisons"]
SERIES_TAG = {0: "introduction", 1: "overview"}     # the others: video k of 4


def _backdrop_graph(seed=3, n=90, aspect=W / H):
    """Random geometric graph filling the frame, with its Laplacian."""
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, 1, (n, 2)) * [aspect, 1.0]
    edges = set()
    for s in Delaunay(P).simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            if np.linalg.norm(P[a] - P[b]) < 0.22:
                edges.add((min(a, b), max(a, b)))
    # keep the largest connected component, so that consensus reaches agreement
    import networkx as nx
    G = nx.Graph(list(edges))
    keep = sorted(max(nx.connected_components(G), key=len))
    idx = {v: k for k, v in enumerate(keep)}
    P = P[keep]
    n = len(keep)
    E = np.array(sorted((idx[a], idx[b]) for a, b in edges if a in idx and b in idx))
    L = np.zeros((n, n))
    for a, b in E:
        L[a, b] = L[b, a] = -1
    L -= np.diag(L.sum(1))
    lam, Q = np.linalg.eigh(L)
    x0 = rng.uniform(-1, 1, n)
    return P, E, lam, Q, Q.T @ x0


class Frame:
    """Figure with the standard text areas of every video."""

    def __init__(self, name):
        self.fig = plt.figure(figsize=(W, H), dpi=DPI)
        self.fig.patch.set_facecolor("white")
        self.name = name
        self.header = self.fig.text(0.5, 0.955, name, ha="center", va="center",
                                    fontsize=21)
        self.chapter = self.fig.text(0.015, 0.955, "", ha="left", va="center",
                                     fontsize=12, color=GREY)
        self.caption = self.fig.text(0.5, 0.055, "", ha="center", va="center",
                                     fontsize=17, linespacing=1.4)
        self.formula = self.fig.text(0.5, 0.86, "", ha="center", va="center",
                                     fontsize=22, color="0.1")
        self.panels = []          # axes hidden on title cards
        self._build_card()

    # ---- title and end cards -------------------------------------------
    def _build_card(self):
        from matplotlib.collections import LineCollection
        from matplotlib.patches import FancyBboxPatch
        fig = self.fig
        bg = fig.add_axes([0, 0, 1, 1], zorder=-5)
        bg.set_xlim(0, W / H); bg.set_ylim(0, 1); bg.axis("off")
        P, E, lam, Q, c0 = _backdrop_graph()
        self._bg = dict(P=P, E=E, lam=lam, Q=Q, c0=c0)
        self._bg_edges = LineCollection(P[E], colors="0.80", lw=1.0, zorder=1)
        bg.add_collection(self._bg_edges)
        self._bg_nodes = bg.scatter(P[:, 0], P[:, 1], c=np.zeros(len(P)),
                                    cmap="coolwarm", vmin=-1, vmax=1, s=70,
                                    edgecolors="0.35", linewidths=0.5, zorder=2)
        panel = FancyBboxPatch((0.16, 0.22), 0.68, 0.56, transform=fig.transFigure,
                               boxstyle="round,pad=0.0,rounding_size=0.025",
                               facecolor="white", edgecolor="0.75", lw=1.2,
                               alpha=0.94, zorder=3)
        fig.patches.append(panel)
        self._bgax, self._panel = bg, panel
        kw = dict(ha="center", va="center", zorder=4)
        self.c_tag = fig.text(0.5, 0.71, "", fontsize=13, color=BLUE, **kw)
        self.c_title = fig.text(0.5, 0.585, "", fontsize=34, weight="bold",
                                color="0.12", **kw)
        self.c_sub = fig.text(0.5, 0.49, "", fontsize=19, color="0.30",
                              style="italic", linespacing=1.3, **kw)
        self.c_rule = fig.add_artist(plt.Line2D([0.36, 0.64], [0.425, 0.425],
                                                transform=fig.transFigure,
                                                color=ORANGE, lw=2.2, zorder=4))
        self.c_author = fig.text(0.5, 0.355, "", fontsize=17, color="0.15", **kw)
        self.c_url = fig.text(0.5, 0.285, "", fontsize=14, color=GREY,
                              family="monospace", **kw)
        self._card_artists = [self._bgax, self._panel, self.c_tag, self.c_title,
                              self.c_sub, self.c_rule, self.c_author, self.c_url]
        self._show_card(False)

    def _show_card(self, visible):
        for a in self._card_artists:
            a.set_visible(visible)

    def _bg_state(self, t):
        b = self._bg
        x = b["Q"] @ (np.exp(-b["lam"] * t) * b["c0"])
        x = x - x.mean()
        self._bg_nodes.set_array(x / max(np.abs(x).max(), 1e-12))

    def show_panels(self, visible):
        for ax in self.panels:
            ax.set_visible(visible)
        self.header.set_visible(visible)
        self.chapter.set_visible(visible)
        if visible:
            self._show_card(False)

    def set_card(self, tag, title, sub, author, url, t):
        self.show_panels(False)
        self.caption.set_text("")
        self.formula.set_text("")
        self._show_card(True)
        self.c_tag.set_text(tag)
        if len(title) > 30 and "\n" not in title:       # long title: two lines
            cut = min((i for i, ch in enumerate(title) if ch == " "),
                      key=lambda i: abs(i - len(title) / 2))
            title = title[:cut] + "\n" + title[cut + 1:]
        self.c_title.set_text(title)
        self.c_title.set_fontsize(34 if "\n" not in title else 30)
        self.c_title.set_linespacing(1.15)
        two = "\n" in title
        self.c_title.set_y(0.605 if two else 0.585)
        self.c_sub.set_y(0.470 if two else 0.49)
        self.c_sub.set_text(sub)
        self.c_sub.set_fontsize(19 if "\n" not in sub else 16)
        self.c_author.set_text(author)
        self.c_url.set_text(url)
        self._fit_in_panel()
        self._bg_state(t)

    def _fit_in_panel(self, margin=0.05):
        """Shrink any card text that would not fit inside the white panel."""
        renderer = self.fig.canvas.get_renderer()
        limit = (self._panel.get_width() - 2 * margin) * self.fig.bbox.width
        for txt in (self.c_tag, self.c_title, self.c_sub, self.c_author, self.c_url):
            while (txt.get_text() and txt.get_fontsize() > 8
                   and txt.get_window_extent(renderer).width > limit):
                txt.set_fontsize(txt.get_fontsize() - 1)


def title_segment(frame, name, subtitle):
    k = SERIES.index(name) if name in SERIES else None
    if k is None:
        tag = TITLE
    elif k in SERIES_TAG:
        tag = f"{TITLE}  \u00b7  {SERIES_TAG[k]}"
    else:
        tag = f"{TITLE}  \u00b7  video {k - 1} of {len(SERIES) - 2}"
    def draw(s):
        # the backdrop graph runs consensus: random colours smooth out
        frame.set_card(tag, name, subtitle, f"{AUTHOR}  \u00b7  {SITE}", URL,
                       t=6.0 * ease(s) ** 2)
    return Segment("", draw, seconds=5.0, hold=0.2)


def end_segment(frame):
    def draw(s):
        frame.set_card("Code, data, notebooks, exercises and videos", TITLE,
                       "One least-squares problem behind consensus,\n"
                       "graph drawing, clustering and ranking",
                       f"{AUTHOR}  \u00b7  {SITE}", URL, t=6.0 + 30 * ease(s))
    return Segment("", draw, seconds=5.0, hold=0.3)


def _tokens(text):
    """Split at spaces that are not inside $...$."""
    out, cur, inmath = [], "", False
    for ch in text:
        if ch == "$":
            inmath = not inmath
        if ch == " " and not inmath:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def wrap_to_width(frame, text_artist, text, max_frac=0.94):
    """Insert line breaks so that the text fits in max_frac of the width."""
    if not text:
        return text
    renderer = frame.fig.canvas.get_renderer()
    limit = max_frac * frame.fig.bbox.width
    lines, cur = [], ""
    for tok in _tokens(text):
        trial = tok if not cur else cur + " " + tok
        text_artist.set_text(trial)
        if cur and text_artist.get_window_extent(renderer).width > limit:
            lines.append(cur); cur = tok
        else:
            cur = trial
    lines.append(cur)
    return "\n".join(lines)


def _apply(frame, seg, s):
    if seg.chapter is not None:
        frame.chapter.set_text(seg.chapter)
    frame.show_panels(True)
    if getattr(seg, "_wrapped", None) is None:
        seg._wrapped = wrap_to_width(frame, frame.caption, seg.caption)
    frame.caption.set_text(seg._wrapped)
    frame.formula.set_text(seg.formula)
    if seg.draw is not None:
        seg.draw(s)


def _run(frame, segments, callback):
    current_chapter = ""
    for seg in segments:
        if seg.chapter is not None:
            current_chapter = seg.chapter
        n = max(1, int(round(seg.seconds * FPS)))
        active = max(1, int(round(n * (1 - seg.hold))))
        for f in range(n):
            s = min(1.0, f / active)
            frame.chapter.set_text(current_chapter)
            _apply(frame, seg, s)
            callback(seg, f, n)


def check_layout(frame, segments, snapshot_dir=None):
    """Fail if any visible text leaves the figure; optionally save snapshots."""
    fig = frame.fig
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    problems = []
    for k, seg in enumerate(segments):
        for s in (0.0, 1.0):
            _apply(frame, seg, s)
            fig.canvas.draw()
            texts = list(fig.texts)
            for ax in fig.axes:
                if not ax.get_visible():
                    continue
                texts += list(ax.texts)
                if not ax.axison:
                    continue
                texts += [ax.title, ax.xaxis.label, ax.yaxis.label]
                x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
                texts += [l for l in ax.get_xticklabels()
                          if x0 <= l.get_position()[0] <= x1]
                texts += [l for l in ax.get_yticklabels()
                          if y0 <= l.get_position()[1] <= y1]
            texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
            for t in texts:
                bb = t.get_window_extent(renderer)
                if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
                    problems.append(f"segment {k} (s={s}): text out of frame: "
                                    f"{t.get_text()[:60]!r}")
        if snapshot_dir:
            os.makedirs(snapshot_dir, exist_ok=True)
            fig.savefig(os.path.join(snapshot_dir, f"seg{k:02d}.png"), dpi=50)
    if problems:
        raise RuntimeError("layout check failed:\n" + "\n".join(sorted(set(problems))))
    return sum(seg.seconds for seg in segments)


def render(frame, segments, out, snapshot_dir=None):
    if not (os.environ.get("VIDEO_CHECK_ONLY") or os.environ.get("VIDEO_SNAPSHOTS")):
        snapshot_dir = None       # snapshots only when checking the layout
    total = check_layout(frame, segments, snapshot_dir)
    if os.environ.get("VIDEO_CHECK_ONLY"):
        print(f"layout ok, {total:.0f} s, snapshots in {snapshot_dir}")
        return
    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])
    with writer.saving(frame.fig, out, dpi=DPI):
        _run(frame, segments, lambda seg, f, n: writer.grab_frame())
    print(f"written {out} ({total:.0f} s)")


def ease(s):
    """Smooth start and stop."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(s, 0, 1))
