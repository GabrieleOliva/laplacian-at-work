"""Video 2: Laplacian graph drawing (Section 4), silent, with the theory.

Chapters: the problem (Problem 1 with b = 0 in each coordinate); without
constraints the layout collapses; anchoring (Tutte, leader-follower consensus);
normalizing (Hall and its degree-normalized variant); take-aways.
Graph and layouts are those of Figure 3 (code/fig3_drawing.py).

Usage: python v2_drawing.py [output.mp4]
"""
import itertools
import os
import sys

import numpy as np
from scipy.linalg import eigh
from matplotlib.collections import LineCollection

from video_common import (BLUE, ORANGE, GREY, Frame, Segment, title_segment,
                          end_segment, render, ease)
from common import SEED, fix_signs, graph_drawing, incidence, normalize_layout, spectra
from fig3_drawing import anchored_layout, crossings

LIM = 1.12                                  # half-width of the drawing boxes


def crossing_edges(edges, P):
    """Indices of the edges involved in at least one crossing."""
    def side(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    out = set()
    for (h, (a, b)), (k, (x, y)) in itertools.combinations(enumerate(edges), 2):
        if len({a, b, x, y}) < 4:
            continue
        d1, d2 = side(P[a], P[b], P[x]), side(P[a], P[b], P[y])
        d3, d4 = side(P[x], P[y], P[a]), side(P[x], P[y], P[b])
        if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
            out.update((h, k))
    return sorted(out)


def flow(M, X0, Xinf):
    """t -> Xinf + expm(-M t) (X0 - Xinf), via the eigendecomposition of M."""
    mu, U = np.linalg.eigh(M)
    C = U.T @ (X0 - Xinf)
    return lambda t: Xinf + U @ (np.exp(-mu * t)[:, None] * C)


class GraphPanel:
    """One drawing box: edges, free nodes, anchors, crossing highlights, label."""

    def __init__(self, fig, rect, edges, n):
        self.ax = ax = fig.add_axes(rect)
        self.edges = np.array(edges)
        self.ec = LineCollection(np.zeros((len(edges), 2, 2)), colors="0.6",
                                 lw=1.0, zorder=1)
        self.xc = LineCollection(np.zeros((0, 2, 2)), colors=ORANGE, lw=2.6,
                                 zorder=2)
        ax.add_collection(self.ec); ax.add_collection(self.xc)
        self.sc = ax.scatter(np.zeros(n), np.zeros(n), s=60, color=BLUE,
                             edgecolors="0.2", linewidths=0.6, zorder=3)
        self.an = ax.scatter([], [], s=95, marker="s", color=ORANGE,
                             edgecolors="0.2", linewidths=0.6, zorder=4)
        self.label = ax.text(0.5, 1.025, "", transform=ax.transAxes,
                             ha="center", va="bottom", fontsize=14, color="0.2")
        self.note = ax.text(0.5, -0.035, "", transform=ax.transAxes,
                            ha="center", va="top", fontsize=11, color=GREY)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)

    def set(self, X, anchors=(), cross=(), label="", note=""):
        free = np.setdiff1d(np.arange(len(X)), anchors)
        self.ec.set_segments(X[self.edges])
        self.xc.set_segments(X[self.edges[list(cross)]] if len(cross)
                             else np.zeros((0, 2, 2)))
        self.sc.set_offsets(X[free])
        self.an.set_offsets(X[list(anchors)] if len(anchors) else np.zeros((0, 2)))
        self.label.set_text(label)
        self.note.set_text(note)


def main(out):
    G, A, d, L, P_true, hull = graph_drawing()
    B, edges = incidence(G)
    lam, Q, *_ = spectra(L, d)
    n, m = G.number_of_nodes(), len(edges)
    hull = np.array(hull)
    free = np.setdiff1d(np.arange(n), hull)

    # one affine map for every layout drawn in the unit square (as in fig3)
    c, s0 = P_true.mean(0), np.abs(P_true - P_true.mean(0)).max()
    T = lambda P: (P - c) / s0
    X_true = T(P_true)

    # Hall and degree-normalized layouts, rescaled per axis as in Figure 3
    P_hall = np.column_stack([Q[:, 1], Q[:, 2]])
    mu, V = eigh(L, np.diag(d))
    V = fix_signs(V)
    P_kor = np.column_stack([V[:, 1], V[:, 2]])
    X_hall = normalize_layout(P_hall, per_axis=True)
    X_kor = normalize_layout(P_kor, per_axis=True)
    n_hall, n_kor = crossings(edges, P_hall), crossings(edges, P_kor)
    x_hall, x_kor = crossing_edges(edges, P_hall), crossing_edges(edges, P_kor)

    # Tutte: anchors on the convex hull, at their own positions
    P_tut, lmin = anchored_layout(L, list(hull), P_true[hull])
    X_tut = T(P_tut)
    n_tut = crossings(edges, P_tut)
    l2 = float(lam[1])

    # random initial positions in the unit square
    rng = np.random.default_rng(SEED)
    X0 = T(rng.random((n, 2)))
    # free flow  dP/dt = -L P  -> 1 1^T P(0) / n
    free_flow = flow(L, X0, np.ones((n, 1)) @ X0.mean(0, keepdims=True))
    # anchored flow (18): free nodes from random positions, anchors fixed
    LFF = L[np.ix_(free, free)]
    XF0 = T(rng.random((len(free), 2)))
    anch_flow_F = flow(LFF, XF0, X_tut[free])

    def anch_flow(t):
        X = X_tut.copy()
        X[free] = anch_flow_F(t)
        return X

    Tc, Ta = 9.0, 9.0
    tt = np.linspace(0, max(Tc, Ta), 1201)
    energy = np.array([0.5 * np.trace(free_flow(t).T @ L @ free_flow(t)) for t in tt])
    err = np.array([np.linalg.norm(anch_flow_F(t) - X_tut[free]) for t in tt])

    fr = Frame("Laplacian graph drawing")
    fig = fr.fig
    LEFT, RIGHT, CENTRE = ([0.03, 0.15, 0.44, 0.60], [0.53, 0.15, 0.44, 0.60],
                           [0.28, 0.15, 0.44, 0.60])
    g1 = GraphPanel(fig, LEFT, edges, n)
    g2 = GraphPanel(fig, RIGHT, edges, n)
    axp = fig.add_axes([0.58, 0.20, 0.37, 0.50])     # time plots
    fr.panels += [g1.ax, g2.ax, axp]

    (lp,) = axp.semilogy([], [], color=BLUE, lw=1.9)
    (lr1,) = axp.semilogy([], [], color=ORANGE, ls="--", lw=1.4)
    (lr2,) = axp.semilogy([], [], color=GREY, ls=":", lw=1.6)
    axp.set_xlim(0, Tc)
    axp.set_xlabel("time $t$", fontsize=12)
    plabel = axp.text(0.97, 0.95, "", transform=axp.transAxes, ha="right",
                      va="top", fontsize=12, color=ORANGE, linespacing=1.6)
    plabel2 = axp.text(0.97, 0.80, "", transform=axp.transAxes, ha="right",
                       va="top", fontsize=12, color=GREY)

    ghost = g1.ax.scatter(X0[:, 0], X0[:, 1], s=40, color="0.88", zorder=0)

    def plot(kind, t):
        axp.set_visible(kind is not None)
        if kind is None:
            return
        k = int(np.searchsorted(tt, t))
        if kind == "energy":
            lp.set_data(tt[:k + 1], energy[:k + 1])
            axp.set_ylim(1e-6, 2 * energy[0])
            axp.set_ylabel(r"energy $\mathcal{E}(P(t))$", fontsize=12)
            lr1.set_data([], []); lr2.set_data([], [])
            plabel.set_text(""); plabel2.set_text("")
        else:
            lp.set_data(tt[:k + 1], err[:k + 1])
            axp.set_ylim(1e-4, 3 * err[0])
            axp.set_ylabel(r"$\|P_{\mathcal{F}}(t)-P_{\mathcal{F}}^\star\|$",
                           fontsize=12)
            lr1.set_data(tt[:k + 1], err[0] * np.exp(-lmin * tt[:k + 1]))
            lr2.set_data(tt[:k + 1], err[0] * np.exp(-l2 * tt[:k + 1]))
            on = k > 0
            plabel.set_text(r"$e^{-\lambda_{\min}(L_{\mathcal{FF}})\,t}$" if on else "")
            plabel2.set_text(r"$e^{-\lambda_2(L)\,t}$" if on else "")

    def layout(two):
        ghost.set_visible(False)
        g1.ax.set_position(LEFT if two else CENTRE)
        g2.ax.set_visible(two)

    # ---- scene builders ----------------------------------------------------
    def true_alone(label="true positions", anchors=()):
        def draw(s):
            layout(False); plot(None, 0)
            g1.set(X_true, anchors=anchors, label=label)
        return draw

    def collapse(a, b):
        def draw(s):
            t = a + (b - a) * ease(s)
            layout(False); plot("energy", t)
            g1.ax.set_position(LEFT)
            g1.set(free_flow(t), label=r"$\dot P=-LP$,  $t=%.1f$" % t)
            ghost.set_visible(True)
        return draw

    def anchored(a, b, show_cross=False):
        def draw(s):
            t = a + (b - a) * ease(s)
            layout(False); plot("anchored", t)
            g1.ax.set_position(LEFT)
            X = anch_flow(t)
            cr = crossing_edges(edges, X) if show_cross else ()
            lab = (r"anchored flow,  $t=%.1f$" % t) if not show_cross else \
                  f"Tutte's layout: {crossings(edges, X)} crossings"
            g1.set(X, anchors=hull, cross=cr, label=lab)
        return draw

    def anchors_intro(s):
        layout(True); plot(None, 0)
        g1.set(X_true, anchors=hull, label="true positions, 10 anchors")
        g2.set(anch_flow(0.0), anchors=hull, label="free nodes at random")

    def tutte_vs_true(s):
        layout(True); plot(None, 0)
        g1.set(X_true, anchors=hull, label="true positions")
        g2.set(X_tut, anchors=hull, label=f"Tutte's layout: {n_tut} crossings")

    def morph(Xa, Xb, label_b, cross_b, left=None, show_cross=False):
        def draw(s):
            layout(True); plot(None, 0)
            u = ease(s)
            lx, ll = left if left is not None else (X_true, "true positions")
            g1.set(lx, label=ll)
            X = (1 - u) * Xa + u * Xb
            done = s >= 1.0
            g2.set(X, cross=cross_b if (show_cross and done) else (),
                   label=label_b if done else "",
                   note="axes rescaled for display" if done else "")
        return draw

    def compare(s):
        layout(True); plot(None, 0)
        g1.set(X_tut, anchors=hull, label=f"anchored (Tutte): {n_tut} crossings")
        g2.set(X_hall, cross=x_hall, label=f"normalized (Hall): {n_hall} crossings",
               note="axes rescaled for display")

    hall_lab = f"Hall's layout: {n_hall} crossings"
    kor_lab = f"degree-normalized: {n_kor} crossings"

    segs = [
        title_segment(fr, "Laplacian graph drawing", "Problem 1 in the plane"),
        Segment(r"The example: the Delaunay triangulation of $n=30$ random points, "
                r"with $77$ edges.",
                true_alone(), chapter="1  The problem"),
        Segment(r"Drawing a graph means placing each node at a point $\mathbf{p}_i$ "
                r"so that adjacent nodes are close.",
                true_alone(),
                formula=r"$\mathcal{E}(P)=\frac{1}{2}\sum_{\{v_i,v_j\}\in E}"
                        r"w_{ij}\,\|\mathbf{p}_i-\mathbf{p}_j\|^2"
                        r"=\frac{1}{2}\,\mathrm{tr}(P^\top LP)$"),
        Segment(r"This is Problem 1 with $\mathbf{b}=\mathbf{0}$, solved "
                r"independently in each column of $P$.",
                true_alone(),
                formula=r"$\mathcal{E}(P)=\frac{1}{2}\,\|B^\top P\|_{W,F}^2,"
                        r"\qquad P=[\mathbf{p}_1,\dots,\mathbf{p}_n]^\top"
                        r"\in\mathbb{R}^{n\times 2}$"),
        Segment("Start from random positions and follow the gradient flow of "
                "the energy.",
                collapse(0.0, 0.0), chapter="2  No constraint: collapse",
                formula=r"$\dot P=-LP$"),
        Segment("Every node moves toward its neighbours, and the energy drops "
                "to zero.",
                collapse(0.0, Tc), hold=0.2, seconds=9.0),
        Segment("The minimizers are the constant layouts: all nodes end on a "
                "single point.",
                collapse(Tc, Tc),
                formula=r"$\ker L=\mathrm{span}(\mathbf{1})\ \Rightarrow\ "
                        r"P(t)\to\frac{1}{n}\mathbf{1}\mathbf{1}^\top P(0)$"),
        Segment("The collapse can be prevented in two ways: fix some nodes, "
                "or normalize all of them.",
                true_alone()),
        Segment("Pin the 10 convex-hull nodes at their true positions; the "
                "other 20 nodes are free.",
                anchors_intro, chapter="3  Anchoring (Tutte)"),
        Segment("Minimizing over the free positions gives a linear system in "
                r"the grounded Laplacian $L_{\mathcal{FF}}$.",
                anchors_intro,
                formula=r"$L_{\mathcal{FF}}\,P_{\mathcal{F}}"
                        r"=-L_{\mathcal{FA}}\,P_{\mathcal{A}}$"),
        Segment(r"$L_{\mathcal{FF}}$ is positive definite, so the solution is "
                "unique and each free node sits at the barycentre of its neighbours.",
                tutte_vs_true,
                formula=r"$\mathbf{p}_i=\frac{1}{d_i}\sum_{j\in\mathcal{N}_i}"
                        r"w_{ij}\,\mathbf{p}_j,\qquad v_i\in\mathcal{F}$"),
        Segment("The anchors are fixed leaders and the free nodes follow "
                "a consensus flow.",
                anchored(0.0, 0.0),
                formula=r"$\dot{\mathbf{p}}_i(t)=\sum_{j\in\mathcal{N}_i}w_{ij}"
                        r"(\mathbf{p}_j(t)-\mathbf{p}_i(t)),\ v_i\in\mathcal{F};"
                        r"\qquad \mathbf{p}_i(t)\equiv\mathbf{p}_i,\ v_i\in\mathcal{A}$"),
        Segment(r"It converges at rate $\lambda_{\min}(L_{\mathcal{FF}})="
                f"{lmin:.3f}" r"$, faster than $\lambda_2(L)=" f"{l2:.3f}"
                r"$ without anchors.",
                anchored(0.0, Ta), hold=0.2, seconds=10.0),
        Segment("Tutte: planar, 3-connected, anchors on a convex outer face, "
                "hence no crossings.",
                anchored(Ta, Ta, show_cross=True)),
        Segment("Alternatively, fix the scale and the centre of the whole "
                "layout.",
                true_alone(), chapter="4  Normalizing (Hall)",
                formula=r"$\min_P\ \mathrm{tr}(P^\top LP)\quad\mathrm{s.t.}\quad "
                        r"P^\top P=I_2,\ \ P^\top\mathbf{1}_n=\mathbf{0}_2$"),
        Segment(r"The optimum uses the eigenvectors $\mathbf{q}_2$ and "
                r"$\mathbf{q}_3$ of $L$ (Proposition 4.2).",
                morph(X_true, X_hall, hall_lab, x_hall),
                formula=r"$P=[\mathbf{q}_2,\ \mathbf{q}_3],\qquad "
                        r"\min\ \mathrm{tr}(P^\top LP)=\lambda_2+\lambda_3$"),
        Segment("Hall's layout recovers the rough shape from the graph alone, "
                f"but has {n_hall} edge crossings.",
                morph(X_hall, X_hall, hall_lab, x_hall, show_cross=True)),
        Segment(r"With $P^\top DP=I_2$ and $P^\top D\mathbf{1}_n=\mathbf{0}_2$ "
                "it becomes a generalized eigenproblem.",
                morph(X_hall, X_kor, kor_lab, x_kor, left=(X_hall, hall_lab)),
                formula=r"$L\mathbf{v}=\mu\,D\mathbf{v}$"),
        Segment("The degree-normalized layout spreads the boundary more evenly, "
                f"but has {n_kor} crossings.",
                morph(X_kor, X_kor, kor_lab, x_kor, left=(X_true, "true positions"),
                      show_cross=True)),
        Segment("An affine constraint gives a linear system; a quadratic "
                "constraint gives an eigenproblem.",
                compare, chapter="5  Take-aways",
                formula=r"$L_{\mathcal{FF}}P_{\mathcal{F}}=-L_{\mathcal{FA}}"
                        r"P_{\mathcal{A}}\qquad\mathrm{vs.}\qquad "
                        r"L\mathbf{q}_i=\lambda_i\mathbf{q}_i$"),
        Segment("Minimizing the energy promises nothing about crossings; "
                "Tutte's hypotheses do.",
                compare),
        end_segment(fr),
    ]
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2_drawing.mp4")
