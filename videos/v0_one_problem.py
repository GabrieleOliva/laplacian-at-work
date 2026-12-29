"""Video 0: one least-squares problem behind the four applications, silent.

Chapters: edges and differences; the master problem (Problem 1) and its normal
equations; the gradient flow, with consistent and inconsistent edge data
(Theorem 2.3); four constraints, four problems (Table 2); lambda_2 everywhere
(Section 7.2). The small graph and the numbers are those of Example 2.4.

Usage: python v0_one_problem.py [output.mp4]
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from video_common import (BLUE, ORANGE, GREEN, PINK, GREY, Frame, Segment,
                          title_segment, end_segment, render, ease)

# ----------------------------------------------------------------------
# Example 2.4: triangle v1 v2 v3 with a pendant node v4 attached to v3,
# unit weights, e1=(v1,v2), e2=(v2,v3), e3=(v3,v1), e4=(v3,v4)
# ----------------------------------------------------------------------
EDGES = [(0, 1), (1, 2), (2, 0), (2, 3)]
B = np.array([[1, 0, -1, 0], [-1, 1, 0, 0], [0, -1, 1, 1], [0, 0, 0, -1]], float)
L = B @ B.T
B_OK = np.array([1.0, 1.0, -2.0, 5.0])      # sums to zero around the triangle
B_BAD = np.array([1.0, 1.0, 1.0, 5.0])      # does not
X_SHOW = np.array([2.0, 1.0, 0.0, -5.0])    # node values of chapter 1
X0 = np.array([-1.0, 2.0, 1.0, -2.0])       # initial guess, zero sum
P = np.array([[0.0, 1.2], [0.0, 0.0], [1.05, 0.6], [2.3, 0.6]])
NODE_COL = [BLUE, ORANGE, GREEN, PINK]
T = 9.0

# rows of Table 2 (application, b, constraint, solution)
ROWS = [
    ("Average consensus", r"$\mathbf{0}$", "none",
     r"flow selects $x_{\mathrm{ave}}\mathbf{1}_n$"),
    ("Anchored drawing", r"$\mathbf{0}$", r"$\mathbf{x}_{\mathcal{A}}$ fixed",
     r"$L_{\mathcal{FF}}\mathbf{x}_{\mathcal{F}}=-L_{\mathcal{FA}}\mathbf{x}_{\mathcal{A}}$"),
    ("Spectral layout", r"$\mathbf{0}$",
     r"$X^\top X=I_d,\ X^\top\mathbf{1}_n=\mathbf{0}$",
     r"$[\mathbf{q}_2(L),\dots,\mathbf{q}_{d+1}(L)]$"),
    ("Spectral clustering", r"$\mathbf{0}$", r"indicator, relaxed to $X^\top DX=I_k$",
     r"eigvecs of $L\mathbf{v}=\mu D\mathbf{v}$, then $k$-means"),
    ("Sparse AHP", r"$\ln S_{ij}$", "none",
     r"$L\mathbf{r}=B\mathbf{b}$, $\widetilde{\mathbf{w}}=\exp(\mathbf{r})$"),
]
AFFINE = [0, 1, 4]

LAMBDA_ITEMS = [
    ("rate", "Consensus: disagreement decays as $e^{-\\lambda_2 t}$"),
    ("energy", "Drawing: the first Hall coordinate costs $\\lambda_2$"),
    ("certificate", "Clustering: Cheeger brackets the best cut"),
    ("conditioning", "Sparse AHP: errors grow by at most $1/\\sqrt{\\lambda_2}$"),
]
TABLE1 = [("consensus", 0.181), ("drawing", 0.651), ("clustering", 0.098),
          ("sparse AHP", 0.522)]


def fmt(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def flow(b, x0):
    """x(t) of xdot = -L x + B b from x0 (W = I)."""
    lam, Q = np.linalg.eigh(L)
    x_inf = np.linalg.pinv(L) @ B @ b + x0.mean()
    c = Q.T @ (x0 - x_inf)
    return (lambda t: x_inf + Q @ (np.exp(-lam * t) * c)), x_inf


def main(out):
    traj_ok, xs_ok = flow(B_OK, X0)
    traj_bad, xs_bad = flow(B_BAD, X0)
    tt = np.linspace(0, T, 601)

    fr = Frame("One least-squares problem")
    fig = fr.fig
    POS_LEFT, POS_MID = [0.02, 0.13, 0.46, 0.64], [0.27, 0.13, 0.46, 0.64]
    axg = fig.add_axes(POS_LEFT)
    axm = fig.add_axes([0.56, 0.16, 0.40, 0.58])        # matrix
    axb = fig.add_axes([0.58, 0.18, 0.38, 0.52])        # edge bars
    axt = fig.add_axes([0.58, 0.18, 0.38, 0.52])        # trajectories
    axtab = fig.add_axes([0.03, 0.12, 0.94, 0.68])      # Table 2
    axl = fig.add_axes([0.03, 0.14, 0.56, 0.62])        # lambda_2 list
    axs = fig.add_axes([0.73, 0.20, 0.23, 0.50])        # lambda_2 of Table 1
    fr.panels += [axg, axm, axb, axt, axtab, axl, axs]
    for ax in (axg, axm, axtab, axl):
        ax.set_xticks([]); ax.set_yticks([])

    # ---------------- graph
    axg.set_xlim(-1.05, 2.75); axg.set_ylim(-0.6, 1.8)
    axg.set_aspect("equal"); axg.axis("off")
    ctr = P[:3].mean(axis=0)
    edge_lines = [axg.plot(*P[[i, j]].T, color="0.75", lw=2.5, zorder=1)[0]
                  for i, j in EDGES]
    arrows = [axg.annotate("", xy=P[j], xytext=P[i], zorder=2,
                           arrowprops=dict(arrowstyle="-|>", color="0.35", lw=2.0,
                                           mutation_scale=22, shrinkA=24, shrinkB=24))
              for i, j in EDGES]
    elab, eoff = [], []
    for h, (i, j) in enumerate(EDGES):
        mid = (P[i] + P[j]) / 2
        d = P[j] - P[i]
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        if h < 3 and np.dot(nrm, mid - ctr) < 0:
            nrm = -nrm
        if h == 3:
            nrm = np.array([0.0, 1.0])
        pos = mid + [0.62, 0.42, 0.42, 0.24][h] * nrm
        if h == 0:                                   # vertical edge: label on its left
            pos = mid + np.array([-0.17, 0.0])
        elab.append(axg.text(*pos, "", ha="right" if h == 0 else "center",
                             va="center", fontsize=15, zorder=5))
    nodes = axg.scatter(P[:, 0], P[:, 1], s=1500, c="white", edgecolors=NODE_COL,
                        linewidths=2.5, zorder=3)
    nval = [axg.text(*P[k], "", ha="center", va="center", fontsize=14, zorder=4)
            for k in range(4)]
    name_off = [(0.0, 0.36), (0.0, -0.36), (0.05, -0.36), (0.0, -0.36)]
    nname = [axg.text(P[k, 0] + name_off[k][0], P[k, 1] + name_off[k][1],
                      f"$v_{k + 1}$", ha="center", va="center", fontsize=16,
                      color=NODE_COL[k], zorder=4) for k in range(4)]
    circ = axg.text(*ctr, r"$\circlearrowleft$", ha="center", va="center",
                    fontsize=40, color=PINK, zorder=2)
    glabel = axg.text(0.5, 0.0, "", transform=axg.transAxes, ha="center",
                      fontsize=13, color="0.3")

    # ---------------- matrix panel
    axm.set_xlim(-1.2, 4.2); axm.set_ylim(-0.6, 5.0); axm.axis("off")
    mcells = [[axm.text(c + 0.5, 3.5 - r, "", ha="center", va="center", fontsize=18)
               for c in range(4)] for r in range(4)]
    mrows = [axm.text(-0.5, 3.5 - r, f"$v_{r + 1}$", ha="center", va="center",
                      fontsize=15, color=NODE_COL[r]) for r in range(4)]
    mcols = [axm.text(c + 0.5, 4.3, "", ha="center", va="center", fontsize=15,
                      color="0.35") for c in range(4)]
    axm.plot([0, 0], [-0.1, 4.0], color="0.2", lw=1.5)
    axm.plot([4, 4], [-0.1, 4.0], color="0.2", lw=1.5)
    mtitle = axm.text(1.6, -0.45, "", ha="center", va="center", fontsize=15)

    # ---------------- edge bars
    idx = np.arange(4)
    bars_d = axb.bar(idx - 0.18, np.zeros(4), width=0.36, color=BLUE)
    bars_b = axb.bar(idx + 0.18, np.zeros(4), width=0.36, color="white",
                     edgecolor=ORANGE, linewidth=2.2)
    axb.axhline(0, color="0.3", lw=0.8)
    axb.set_xticks(idx); axb.set_xticklabels([f"$e_{h + 1}$" for h in range(4)],
                                             fontsize=14)
    axb.set_xlim(-0.6, 3.6); axb.set_ylim(-5.5, 6.5)
    axb.set_ylabel("edge quantity", fontsize=13)
    leg_d = axb.text(0.02, 0.95, r"$B^\top\mathbf{x}$ (differences)", color=BLUE,
                     transform=axb.transAxes, fontsize=13, va="top")
    leg_b = axb.text(0.02, 0.86, r"$\mathbf{b}$ (data)", color=ORANGE,
                     transform=axb.transAxes, fontsize=13, va="top")

    # ---------------- trajectories
    tlines = [axt.plot([], [], color=NODE_COL[k], lw=2.2)[0] for k in range(4)]
    tasym = [axt.axhline(0, color=NODE_COL[k], lw=1.0, ls="--") for k in range(4)]
    axt.set_xlim(0, T); axt.set_ylim(-5.2, 3.2)
    axt.set_xlabel("time $t$", fontsize=13)
    axt.set_ylabel("$x_i(t)$", fontsize=13)
    tlabel = axt.text(0.98, 0.96, "", transform=axt.transAxes, ha="right",
                      va="top", fontsize=13, color="0.25")

    # ---------------- Table 2
    axtab.set_xlim(0, 1); axtab.set_ylim(0, 1); axtab.axis("off")
    COLX = [0.11, 0.31, 0.41, 0.695]
    for x, h in zip(COLX, ["application", r"data $\mathbf{b}$",
                           r"constraint on $\mathbf{x}$", "solution"]):
        axtab.text(x, 0.95, h, fontsize=15, color="0.35", va="center")
    axtab.plot([0, 1], [0.905, 0.905], color="0.3", lw=1.0)
    ROWY = [0.80, 0.63, 0.46, 0.29, 0.12]
    tab_txt, tab_bg = [], []
    for r, row in enumerate(ROWS):
        tab_txt.append([axtab.text(x, ROWY[r], s, fontsize=15, va="center")
                        for x, s in zip(COLX, row)])
        tab_bg.append(axtab.add_patch(plt.Rectangle(
            (0, ROWY[r] - 0.075), 1, 0.15, color=GREEN if r in AFFINE else PINK,
            alpha=0.13, zorder=0, lw=0)))
    # one tiny glyph per row: the graph of the example, coloured by the answer
    lam, Q = np.linalg.eigh(L)
    q2 = Q[:, 1] * np.sign(Q[3, 1])
    gp = (P - P.mean(axis=0)) * np.array([0.03, 0.085])
    glyphs = []
    for r in range(5):
        c0 = np.array([0.045, ROWY[r]])
        segs = [axtab.plot(*(c0 + gp[[i, j]]).T, color="0.6", lw=1.0)[0]
                for i, j in EDGES]
        if r == 0:
            sc = axtab.scatter(*(c0 + gp).T, s=80, c=BLUE, edgecolors="0.2", zorder=3)
        elif r == 1:
            sc = axtab.scatter(*(c0 + gp).T, s=80, c=["k", "white", "white", "k"],
                               marker="o", edgecolors="0.2", zorder=3)
        elif r == 2:
            sc = axtab.scatter(*(c0 + gp).T, s=80, c=q2, cmap="coolwarm",
                               edgecolors="0.2", zorder=3)
        elif r == 3:
            sc = axtab.scatter(*(c0 + gp).T, s=80,
                               c=[BLUE if v < 0 else ORANGE for v in q2],
                               edgecolors="0.2", zorder=3)
        else:
            sz = 25 + 150 * (xs_ok - xs_ok.min()) / np.ptp(xs_ok)
            sc = axtab.scatter(*(c0 + gp).T, s=sz, c=GREEN, edgecolors="0.2",
                               zorder=3)
        glyphs.append(segs + [sc])

    # ---------------- lambda_2 everywhere
    axl.set_xlim(0, 1); axl.set_ylim(0, 1); axl.axis("off")
    LY = [0.86, 0.62, 0.38, 0.14]
    lam_kw = [axl.text(0.0, y, k, fontsize=20, color=ORANGE, va="center",
                       weight="bold") for (k, _), y in zip(LAMBDA_ITEMS, LY)]
    lam_tx = [axl.text(0.37, y, t, fontsize=15, va="center")
              for (_, t), y in zip(LAMBDA_ITEMS, LY)]
    sbars = axs.barh(np.arange(4)[::-1], [v for _, v in TABLE1], color=GREY,
                     height=0.6)
    axs.set_yticks(np.arange(4)[::-1])
    axs.set_yticklabels([k for k, _ in TABLE1], fontsize=13)
    axs.set_xlim(0, 0.8)
    axs.set_xticks([0, 0.4, 0.8])
    axs.set_xlabel(r"$\lambda_2(L)$ of the examples (Table 1)", fontsize=12)
    sval = [axs.text(v + 0.02, y, f"{v:.3f}", va="center", fontsize=12)
            for (_, v), y in zip(TABLE1, np.arange(4)[::-1])]

    # ------------------------------------------------------------------
    def show(layout="graph", x=None, arrows_on=False, elabels="none", b=None,
             cycle=False, matrix="B", bars_x=None, case=None, t=0.0, mtext="",
             rows=0, groups=False, items=0, active=-1, gl="", alpha=1.0):
        on_graph = layout.startswith("graph")
        axg.set_visible(on_graph)
        axg.set_position(POS_MID if layout == "graph" else POS_LEFT)
        axm.set_visible(layout == "graph+M")
        axb.set_visible(layout == "graph+bars")
        axt.set_visible(layout == "graph+traj")
        axtab.set_visible(layout == "table")
        axl.set_visible(layout == "lambda")
        axs.set_visible(layout == "lambda")
        if on_graph:
            for a in arrows:
                a.set_visible(arrows_on)
            for k in range(4):
                if x is None:
                    nval[k].set_text("")
                elif isinstance(x, str):
                    nval[k].set_text(x)
                else:
                    nval[k].set_text(fmt(x[k]))
            circ.set_visible(cycle)
            for h, (i, j) in enumerate(EDGES):
                tri = cycle and h < 3
                edge_lines[h].set_color(PINK if tri else "0.75")
                arrows[h].arrow_patch.set_color(PINK if tri else "0.35")
                lab, col = "", "k"
                if elabels == "name":
                    lab, col = f"$e_{h + 1}$", "0.35"
                elif elabels == "diff":
                    dv = x[i] - x[j]
                    lab, col = f"$x_{i + 1}-x_{j + 1}={fmt(dv)}$", BLUE
                elif elabels == "b":
                    lab, col = f"$b_{h + 1}={fmt(b[h])}$", ORANGE
                elif elabels == "res":
                    rv = x[i] - x[j] - b[h]
                    lab = f"$r_{h + 1}={fmt(rv)}$"
                    col = GREEN if abs(rv) < 0.005 else (PINK if tri else ORANGE)
                elab[h].set_text(lab)
                elab[h].set_color(col)
                elab[h].set_alpha(alpha)
            glabel.set_text(gl)
        if layout == "graph+M":
            M = B if matrix == "B" else L
            for r in range(4):
                for c in range(4):
                    mcells[r][c].set_text(f"{int(M[r, c])}")
                    mcells[r][c].set_color("0.75" if M[r, c] == 0 else "k")
                mcols[r].set_text(f"$e_{r + 1}$" if matrix == "B" else f"$v_{r + 1}$")
                mcols[r].set_color("0.35" if matrix == "B" else NODE_COL[r])
            mtitle.set_text(r"$B$:  $+1$ if the edge leaves, $-1$ if it enters"
                            if matrix == "B" else r"$L=BWB^\top$ (here $W=I$)")
        if layout == "graph+bars":
            dvals = B.T @ bars_x if bars_x is not None else np.zeros(4)
            for h in range(4):
                bars_d[h].set_height(dvals[h] * alpha)
                bars_b[h].set_height(b[h] if b is not None else 0.0)
            leg_b.set_visible(b is not None)
            for bar in bars_b:
                bar.set_visible(b is not None)
        if layout == "graph+traj":
            traj, xs = (traj_ok, xs_ok) if case == "ok" else (traj_bad, xs_bad)
            m = int(np.searchsorted(tt, t))
            X = np.array([traj(s) for s in tt[:m + 1]])
            for k in range(4):
                tlines[k].set_data(tt[:m + 1], X[:, k])
                tasym[k].set_ydata([xs[k], xs[k]])
            tlabel.set_text(mtext)
        if layout == "table":
            for r in range(5):
                vis = r < rows
                for a in tab_txt[r] + glyphs[r]:
                    a.set_visible(vis)
                    if hasattr(a, "set_alpha"):
                        a.set_alpha(1.0 if r != rows - 1 else alpha)
                tab_bg[r].set_visible(vis and groups)
        if layout == "lambda":
            for k in range(4):
                lam_tx[k].set_visible(k < items)
                lam_kw[k].set_color(ORANGE if k == active else "0.3")
            for k, bar in enumerate(sbars):
                bar.set_color(ORANGE if k == active and k != 2 else GREY)

    def still(**kw):
        return lambda s: show(**kw)

    def fade(**kw):
        return lambda s: show(alpha=ease(s), **kw)

    def run(case, a, b_, **kw):
        bb = B_OK if case == "ok" else B_BAD
        traj = traj_ok if case == "ok" else traj_bad
        def draw(s):
            t = a + (b_ - a) * ease(s)
            show(layout="graph+traj", x=traj(t), arrows_on=True, elabels="res",
                 b=bb, case=case, t=t, **kw)
        return draw

    def shift(s):
        c = 2.0 * np.sin(np.pi * ease(s))
        show(layout="graph+bars", x=X_SHOW + c, arrows_on=True, elabels="diff",
             bars_x=X_SHOW + c, gl=f"every node shifted by $c={fmt(c)}$")

    G = dict(arrows_on=True)
    segs = [
        title_segment(fr, "One least-squares problem",
                      "behind consensus, drawing, clustering and ranking"),
        # 1
        Segment("A small graph: a triangle with a pendant node, as in Example 2.4.",
                still(layout="graph"), chapter="1  Edges and differences"),
        Segment(r"Orient each edge arbitrarily; the incidence matrix $B$ records "
                r"the orientations.",
                still(layout="graph+M", elabels="name", **G)),
        Segment(r"Put a value $x_i$ on every node.",
                still(layout="graph+M", x=X_SHOW, elabels="name", **G),
                formula=r"$\mathbf{x}=(2,\,1,\,0,\,-5)^\top$"),
        Segment(r"$B^\top$ turns node values into edge differences.",
                fade(layout="graph+bars", x=X_SHOW, elabels="diff", bars_x=X_SHOW, **G),
                formula=r"$(B^\top\mathbf{x})_h=x_i-x_j$  for edge  $h=(v_i,v_j)$"),
        Segment("Adding the same constant to every node leaves all differences "
                "unchanged.", shift, formula=r"$B^\top\mathbf{1}_n=\mathbf{0}_m$"),
        # 2
        Segment(r"Now each edge carries a datum $b_h$, a measured or desired "
                r"difference.",
                still(layout="graph+bars", x="?", elabels="b", b=B_OK, **G),
                chapter="2  The master problem",
                formula=r"$\mathbf{b}=(1,\,1,\,-2,\,5)^\top$"),
        Segment("Problem 1: find the node values whose differences best "
                "reproduce the data.",
                still(layout="graph+bars", x="?", elabels="b", b=B_OK, **G),
                formula=r"$\min_{\mathbf{x}}\ \frac{1}{2}\|B^\top\mathbf{x}-\mathbf{b}\|_W^2"
                        r"=\frac{1}{2}\sum_{\{v_i,v_j\}\in E}w_{ij}\,(x_i-x_j-b_{ij})^2$"),
        Segment("For a guess of the node values, each edge shows its residual.",
                fade(layout="graph+bars", x=X0, elabels="res", b=B_OK, bars_x=X0, **G),
                formula=r"$\mathbf{r}=B^\top\mathbf{x}-\mathbf{b},\qquad "
                        r"\mathbf{x}=(-1,\,2,\,1,\,-2)^\top$"),
        Segment(r"Setting the gradient to zero gives the normal equations, "
                r"with $L=BWB^\top$.",
                still(layout="graph+M", x=X0, elabels="res", b=B_OK, matrix="L", **G),
                formula=r"$\nabla f(\mathbf{x})=L\mathbf{x}-BW\mathbf{b}=\mathbf{0}"
                        r"\quad\Longleftrightarrow\quad L\mathbf{x}=BW\mathbf{b}$"),
        Segment("The data are differences, so the solution is unique only up to "
                "a constant.",
                still(layout="graph+bars", x=xs_ok, elabels="res", b=B_OK,
                      bars_x=xs_ok, **G),
                formula=r"$\mathbf{x}^\star+\mathrm{span}(\mathbf{1}_n),\qquad "
                        r"\mathbf{x}^\star=L^\dagger BW\mathbf{b}=(2.5,\,1.5,\,0.5,\,-4.5)^\top$"),
        Segment("Here the data sum to zero around the triangle, so every "
                "residual vanishes.",
                still(layout="graph+bars", x=xs_ok, elabels="res", b=B_OK,
                      bars_x=xs_ok, cycle=True, **G),
                formula=r"$b_1+b_2+b_3=1+1-2=0$"),
        # 3
        Segment(r"Descending the cost gives the gradient flow, with "
                r"$\mathbf{s}=BW\mathbf{b}$.",
                run("ok", 0, 0, mtext=r"$t=0$"), chapter="3  A local rule",
                formula=r"$\dot{\mathbf{x}}=-L\mathbf{x}+BW\mathbf{b}$"),
        Segment(r"Node $v_i$ needs only its neighbours' values and its own "
                r"datum $s_i$.",
                run("ok", 0, 0, mtext=r"$t=0$"),
                formula=r"$\dot x_i=\sum_{j\in\mathcal{N}_i}w_{ij}\,(x_j-x_i)+s_i$"),
        Segment(r"From the guess, the flow reaches $\mathbf{x}^\star$ and every "
                r"residual goes to zero.",
                run("ok", 0, T, mtext=r"dashed: $\mathbf{x}^\star$"), hold=0.3),
        Segment(r"The sum $\mathbf{1}_n^\top\mathbf{x}$ is conserved, and the "
                r"error decays as $e^{-\lambda_2 t}$, here $\lambda_2=1$.",
                run("ok", T, T, mtext=r"dashed: $\mathbf{x}^\star$"),
                formula=r"$\|\mathbf{x}(t)-\mathbf{x}_\infty\|\leq e^{-\lambda_2 t}"
                        r"\,\|\mathbf{x}(0)-\mathbf{x}_\infty\|$"),
        Segment(r"Now set $b_3=1$: the data no longer sum to zero around the "
                r"triangle.",
                still(layout="graph+bars", x="?", elabels="b", b=B_BAD, cycle=True, **G),
                formula=r"$\mathbf{b}=(1,\,1,\,1,\,5)^\top,\qquad b_1+b_2+b_3=3\neq 0$"),
        Segment(r"The flow still converges, but $|r_h|=1$ remains on each "
                r"triangle edge.",
                run("bad", 0, T, mtext=r"dashed: $(1.25,\,1.25,\,1.25,\,-3.75)$",
                    cycle=True), hold=0.3),
        Segment("That residual is a circulation around the cycle: no node values "
                "can explain it.",
                run("bad", T, T, mtext=r"dashed: $(1.25,\,1.25,\,1.25,\,-3.75)$",
                    cycle=True),
                formula=r"$\mathbf{b}-B^\top\mathbf{x}^\star=(1,\,1,\,1,\,0)^\top\in\ker B$"),
        Segment("Theorem 2.3: the fit is exact if and only if the data sum to "
                "zero along every cycle.",
                run("bad", T, T, mtext=r"dashed: $(1.25,\,1.25,\,1.25,\,-3.75)$",
                    cycle=True),
                formula=r"$B^\top\mathbf{x}^\star=\mathbf{b}\ \Leftrightarrow\ "
                        r"\mathbf{b}\in\mathrm{Ran}(B^\top)$"),
        # 4
        Segment(r"In all four applications the cost and $L$ stay the same; only "
                r"$\mathbf{b}$ and the constraint change.",
                still(layout="table", rows=0), chapter="4  Four constraints, four problems",
                formula=r"$\min_{\mathbf{x}}\ \frac{1}{2}\|B^\top\mathbf{x}-\mathbf{b}\|_W^2$"
                        r"   subject to a constraint on $\mathbf{x}$"),
        Segment("Consensus: no data and no constraint; the flow selects the "
                "average.", fade(layout="table", rows=1)),
        Segment("Anchored drawing: no data, a few nodes fixed; a linear system "
                "in the free nodes.", fade(layout="table", rows=2)),
        Segment("Spectral layout: no data, a normalization; the solution is "
                "made of eigenvectors.", fade(layout="table", rows=3)),
        Segment("Spectral clustering: the same, after relaxing the partition "
                "to a normalization.", fade(layout="table", rows=4)),
        Segment(r"Sparse AHP: the data are log-ratios $\ln S_{ij}$, and there "
                r"is no constraint.", fade(layout="table", rows=5)),
        Segment("Affine constraints (green) give linear systems; normalizations "
                "(pink) give eigenvalue problems.",
                still(layout="table", rows=5, groups=True), hold=0.4),
        # 5
        Segment(r"One more thread: the second eigenvalue $\lambda_2$ appears in "
                r"every view.", still(layout="lambda", items=0),
                chapter=r"5  $\lambda_2$ everywhere"),
        Segment(r"In consensus, $\lambda_2$ is the rate.",
                still(layout="lambda", items=1, active=0),
                formula=r"$\|\mathbf{x}(t)-x_{\mathrm{ave}}\mathbf{1}_n\|\leq "
                        r"e^{-\lambda_2 t}\,\|\mathbf{x}(0)-x_{\mathrm{ave}}\mathbf{1}_n\|$"),
        Segment(r"In graph drawing, $\lambda_2$ is the energy of the cheapest "
                r"nontrivial layout.",
                still(layout="lambda", items=2, active=1),
                formula=r"$\lambda_2(L)=\min_{\mathbf{x}\perp\mathbf{1}_n,\ "
                        r"\mathbf{x}\neq\mathbf{0}}\ \mathbf{x}^\top L\mathbf{x}\,/\,"
                        r"\mathbf{x}^\top\mathbf{x}$"),
        Segment(r"In clustering, $\lambda_2(L_{\mathrm{norm}})$ is a certificate "
                r"on the conductance of the best cut.",
                still(layout="lambda", items=3, active=2),
                formula=r"$\lambda_2(L_{\mathrm{norm}})/2\leq h_G\leq"
                        r"\sqrt{2\lambda_2(L_{\mathrm{norm}})}$"),
        Segment(r"In sparse AHP, $\lambda_2$ sets the conditioning of the "
                r"estimate (for $W=I$).",
                still(layout="lambda", items=4, active=3),
                formula=r"$\|L^\dagger B\|_2=1/\sqrt{\lambda_2(L)}$"),
        Segment("A graph that is hard to disconnect mixes fast, resists cuts and "
                "gives stable estimates.",
                still(layout="lambda", items=4), hold=0.4),
        end_segment(fr),
    ]
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v0_one_problem.mp4")
