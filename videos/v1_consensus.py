"""Video 1: average consensus (Section 3), silent, with the theory.

Chapters: the problem; why it is Problem 1 (b = 0, no constraint); the sum is
conserved; eigenmodes and the rate e^{-lambda_2 t}; the example; take-aways.
Data and graph are those of Figure 2 (code/fig2_consensus.py).

Usage: python v1_consensus.py [output.mp4]
"""
import os
import sys

import numpy as np
from matplotlib.collections import LineCollection

from video_common import (BLUE, ORANGE, GREY, Frame, Segment, title_segment,
                          end_segment, render, ease)
from common import SEED, graph_consensus, spectra


def main(out):
    G, A, d, L, P = graph_consensus()
    lam, Q, *_ = spectra(L, d)
    n = G.number_of_nodes()
    x0 = np.random.default_rng(SEED).uniform(-1.0, 1.0, n)
    x_ave = float(x0.mean())
    c0 = Q.T @ x0
    traj = lambda t: Q @ (np.exp(-lam * t) * c0)
    T = 40.0
    tt = np.linspace(0, T, 2001)
    err = np.linalg.norm(Q[:, 1:] @ (np.exp(-np.outer(lam[1:], tt)) * c0[1:, None]), axis=0)
    edges = np.array(G.edges())
    hub = int(np.argmax(d))                     # node used to illustrate the update
    nbrs = np.nonzero(A[hub])[0]

    fr = Frame("Average consensus")
    fig = fr.fig
    axg = fig.add_axes([0.02, 0.15, 0.42, 0.66])
    axm = fig.add_axes([0.55, 0.50, 0.42, 0.26])
    axe = fig.add_axes([0.55, 0.15, 0.42, 0.26])
    fr.panels += [axg, axm, axe]

    # graph
    ec = LineCollection(P[edges], colors="0.82", lw=0.9, zorder=1)
    axg.add_collection(ec)
    sc = axg.scatter(P[:, 0], P[:, 1], c=np.zeros(n), cmap="coolwarm",
                     vmin=-1, vmax=1, s=85, edgecolors="0.25", linewidths=0.6,
                     zorder=2)
    hl = axg.scatter(P[nbrs, 0], P[nbrs, 1], s=260, facecolors="none",
                     edgecolors=ORANGE, linewidths=2.0, zorder=3)
    hh = axg.scatter([P[hub, 0]], [P[hub, 1]], s=420, facecolors="none",
                     edgecolors="k", linewidths=2.2, zorder=3)
    arrows = [axg.annotate("", xy=P[hub], xytext=P[j], zorder=4,
                           arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
              for j in nbrs]
    glabel = axg.text(0.5, -0.06, "", transform=axg.transAxes, ha="center",
                      fontsize=12, color="0.3")
    axg.set_aspect("equal"); axg.axis("off")
    axg.set_xlim(-0.03, 1.03); axg.set_ylim(-0.03, 1.03)

    # modes: |<x(0), q_i>| e^{-lambda_i t}
    idx = np.arange(1, n + 1)
    bars = axm.bar(idx, np.abs(c0), color=[ORANGE] + [BLUE] * (n - 1), width=0.8)
    axm.set_yscale("log"); axm.set_ylim(1e-4, 3); axm.set_xlim(0, n + 1)
    axm.set_ylabel(r"$|\langle \mathbf{x}(0),\mathbf{q}_i\rangle|\,e^{-\lambda_i t}$",
                   fontsize=12)
    axm.set_xlabel(r"mode $i$ (sorted by $\lambda_i$)", fontsize=11, labelpad=1)
    mlabel = axm.text(0.98, 0.92, "", transform=axm.transAxes, ha="right",
                      fontsize=12, color="0.25")

    # error
    (le,) = axe.semilogy([], [], color=BLUE, lw=1.8)
    (lb,) = axe.semilogy([], [], color=ORANGE, ls="--", lw=1.3)
    axe.set_xlim(0, T); axe.set_ylim(1e-4, 10)
    axe.set_xlabel("time $t$", fontsize=12)
    axe.set_ylabel(r"$\|\mathbf{x}(t)-x_{\mathrm{ave}}\mathbf{1}\|$", fontsize=12)
    elabel = axe.text(0.98, 0.85, "", transform=axe.transAxes, ha="right",
                      color=ORANGE, fontsize=12)

    def show(t, graph="values", update=False, modes=True, error=True, mode_text=""):
        x = traj(t)
        axg.set_position([0.02, 0.15, 0.42, 0.66] if (modes or error)
                         else [0.29, 0.15, 0.42, 0.66])
        if graph == "values":
            sc.set_array(x)
            glabel.set_text(r"colour: $x_i(t)$")
        else:
            dev = x - x_ave
            sc.set_array(dev / np.abs(dev).max())
            glabel.set_text("colour: deviation from the average (rescaled)")
        for art in [hl, hh] + arrows:
            art.set_visible(update)
        axm.set_visible(modes)
        for i, b in enumerate(bars):
            b.set_height(max(abs(c0[i]) * np.exp(-lam[i] * t), 1e-6))
        mlabel.set_text(mode_text)
        axe.set_visible(error)
        m = int(np.searchsorted(tt, t))
        le.set_data(tt[:m + 1], err[:m + 1])
        lb.set_data(tt[:m + 1], err[0] * np.exp(-lam[1] * tt[:m + 1]))
        elabel.set_text(r"$\|\mathbf{x}(0)-x_{\mathrm{ave}}\mathbf{1}\|\,e^{-\lambda_2 t}$"
                        if m > 0 else "")

    still = lambda **kw: (lambda s: show(0.0, **kw))
    run = lambda a, b, **kw: (lambda s: show(a + (b - a) * ease(s), **kw))

    segs = [
        title_segment(fr, "Average consensus", "Problem 1 with no data"),
        Segment(r"50 sensors, each holding a reading $x_i(0)$.",
                still(modes=False, error=False), chapter="1  The problem"),
        Segment(r"Goal: every sensor learns the average $x_{\mathrm{ave}}$, "
                r"talking only to its neighbours, with no central node.",
                still(modes=False, error=False)),
        Segment("The cost is the total disagreement across the edges.",
                still(modes=False, error=False), chapter="2  Why it is Problem 1",
                formula=r"$f(\mathbf{x})=\frac{1}{2}\|B^\top\mathbf{x}\|^2"
                        r"=\frac{1}{2}\sum_{\{i,j\}\in E} w_{ij}(x_i-x_j)^2"
                        r"=\frac{1}{2}\mathbf{x}^\top L\mathbf{x}$"),
        Segment(r"This is Problem 1 with edge data $\mathbf{b}=\mathbf{0}$ and no "
                r"constraint on $\mathbf{x}$.",
                still(modes=False, error=False),
                formula=r"$\min_{\mathbf{x}}\ \frac{1}{2}\|B^\top\mathbf{x}-\mathbf{b}\|_W^2,"
                        r"\qquad \mathbf{b}=\mathbf{0}$"),
        Segment("Its gradient flow moves each node toward its neighbours: "
                "a purely local rule.",
                still(modes=False, error=False, update=True),
                formula=r"$\dot{\mathbf{x}}=-L\mathbf{x},\qquad "
                        r"\dot x_i=\sum_{j\in\mathcal{N}_i} w_{ij}\,(x_j-x_i)$"),
        Segment(r"Since $\mathbf{1}^\top L=\mathbf{0}^\top$, the sum of the states "
                r"never changes.",
                still(modes=False, error=False), chapter="3  What is conserved",
                formula=r"$\frac{d}{dt}\,\mathbf{1}^\top\mathbf{x}"
                        r"=-\mathbf{1}^\top L\mathbf{x}=0$"),
        Segment(r"The minimizers are the constant vectors; with the sum fixed, "
                r"the only possible limit is $x_{\mathrm{ave}}\mathbf{1}$.",
                still(modes=False, error=False),
                formula=r"$\ker L=\mathrm{span}(\mathbf{1})\ \Rightarrow\ "
                        r"\mathbf{x}(t)\to x_{\mathrm{ave}}\mathbf{1}$"),
        Segment(r"Expand $\mathbf{x}(0)$ on the eigenvectors $\mathbf{q}_i$ of $L$: "
                r"each mode decays at its own rate $\lambda_i$.",
                still(error=False, mode_text="t = 0"), chapter="4  Modes",
                formula=r"$\mathbf{x}(t)=\sum_i e^{-\lambda_i t}\,"
                        r"\langle\mathbf{x}(0),\mathbf{q}_i\rangle\,\mathbf{q}_i$"),
        Segment(r"Mode 1 is the average and never decays ($\lambda_1=0$); "
                r"the fast modes vanish first.",
                run(0.0, 3.0, error=False, mode_text="fast modes vanish")),
        Segment(r"The last survivor is $\mathbf{q}_2$, the Fiedler vector: "
                r"$\lambda_2$ sets the speed.",
                run(3.0, 15.0, error=False, graph="deviation",
                    mode_text=r"only $\mathbf{q}_1$ and $\mathbf{q}_2$ remain")),
        Segment(r"On the example: the error settles on the slope "
                r"$e^{-\lambda_2 t}$, with $\lambda_2=0.181$.",
                run(0.0, 20.0, graph="deviation"), chapter="5  The example",
                hold=0.15),
        Segment("The colours show what is left of the disagreement: the pattern "
                "of the Fiedler vector.",
                run(20.0, T, graph="deviation"), hold=0.3),
        Segment(r"Consensus is the least-squares fit of a constant to the data; "
                r"its speed is the algebraic connectivity $\lambda_2$.",
                still(modes=False, error=False), chapter="6  Take-aways",
                formula=r"$x_{\mathrm{ave}}=\arg\min_c \sum_i (x_i(0)-c)^2,"
                        r"\qquad \|\mathbf{x}(t)-x_{\mathrm{ave}}\mathbf{1}\|"
                        r"\leq e^{-\lambda_2 t}\,\|\mathbf{x}(0)-x_{\mathrm{ave}}\mathbf{1}\|$"),
        Segment(r"In discrete time, $\mathbf{x}(k+1)=(I-\theta L)\mathbf{x}(k)$ "
                r"converges for $0<\theta<2/\lambda_n$ (Section 3).",
                lambda s: show(T, graph="values", modes=False, error=False)),
        end_segment(fr),
    ]
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1_consensus.mp4")
