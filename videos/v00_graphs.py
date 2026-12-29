"""Introduction video: graphs and their matrices (Section 2.1), silent.

Chapters: the graph (nodes, edges, neighbours, degrees); adjacency and degree
matrices; the Laplacian L = D - A and its principal submatrices; orientation
and the incidence matrix, with L = B W B^T built edge by edge; the quadratic
form x^T L x; the spectrum in brief. The graph is the one of Example 2.4.

Usage: python v00_graphs.py [output.mp4]
"""
import sys

import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch

from video_common import (BLUE, ORANGE, GREEN, GREY, Frame, Segment,
                          title_segment, end_segment, render, ease)

# Example 2.4: triangle v1 v2 v3 with the pendant node v4 attached to v3
POS = np.array([[0.0, 1.6], [0.0, 0.0], [1.9, 0.8], [3.6, 0.8]])
EDGES = [(0, 1), (1, 2), (2, 0), (2, 3)]          # oriented: (tail, head)
N, M = 4, 4
A = np.zeros((N, N), int)
for i, j in EDGES:
    A[i, j] = A[j, i] = 1
DEG = A.sum(1)
D = np.diag(DEG)
L = D - A
B = np.zeros((N, M), int)
for h, (i, j) in enumerate(EDGES):
    B[i, h], B[j, h] = 1, -1
X = np.array([2, 1, 0, -5])                       # node values of Example 2.4
NODE_LAB = [f"$v_{k + 1}$" for k in range(N)]
EDGE_LAB = [f"$e_{h + 1}$" for h in range(M)]


class MatView:
    """A 4x4 matrix drawn as a grid of numbers, with highlights."""

    def __init__(self, ax):
        self.ax = ax
        ax.set_xlim(-1.3, 4.9); ax.set_ylim(4.6, -1.1); ax.axis("off")
        self.cells = [[ax.text(j + 0.5, i + 0.5, "", ha="center", va="center",
                               fontsize=21) for j in range(4)] for i in range(4)]
        self.rects = [[ax.add_patch(Rectangle((j + 0.06, i + 0.06), 0.88, 0.88,
                                              facecolor="none", edgecolor="none",
                                              zorder=0)) for j in range(4)]
                      for i in range(4)]
        self.rowlab = [ax.text(-0.25, i + 0.5, "", ha="right", va="center",
                               fontsize=14, color=GREY) for i in range(4)]
        self.collab = [ax.text(j + 0.5, -0.25, "", ha="center", va="bottom",
                               fontsize=14, color=GREY) for j in range(4)]
        self.name = ax.text(-1.25, 2.0, "", ha="left", va="center", fontsize=24)
        self.side = [ax.text(4.35, i + 0.5, "", ha="left", va="center",
                             fontsize=14, color=GREEN) for i in range(4)]
        kw = dict(color="0.2", lw=2.2)
        self.brackets = [ax.plot([0, -0.12, -0.12, 0], [0, 0, 4, 4], **kw)[0],
                         ax.plot([4, 4.12, 4.12, 4], [0, 0, 4, 4], **kw)[0]]

    def show(self, Mx, name, cols, shown=None, hi=(), grey=None, side=None,
             hicolor=ORANGE):
        shown = np.ones_like(Mx, bool) if shown is None else shown
        grey = np.zeros_like(Mx, bool) if grey is None else grey
        hi = set(hi)
        for i in range(4):
            self.rowlab[i].set_text(NODE_LAB[i])
            self.collab[i].set_text(cols[i])
            self.side[i].set_text("" if side is None else side[i])
            for j in range(4):
                v = Mx[i, j]
                c = self.cells[i][j]
                txt = ("0" if v == 0 else f"{v:+d}" if name == "B =" else f"{v:d}")
                c.set_text("" if not shown[i, j] else txt.replace("-", "\u2212"))
                c.set_color("0.85" if grey[i, j] else ("0.72" if v == 0 else "0.1"))
                c.set_fontweight("bold" if (i, j) in hi else "normal")
                r = self.rects[i][j]
                if (i, j) in hi:
                    r.set_facecolor(hicolor); r.set_alpha(0.22)
                else:
                    r.set_facecolor("none")
        self.name.set_text(name)


class GraphView:
    """The Example 2.4 graph with optional values, degrees and orientations."""

    def __init__(self, ax):
        self.ax = ax
        ax.set_xlim(-0.75, 4.25); ax.set_ylim(-0.75, 2.35)
        ax.set_aspect("equal"); ax.axis("off")
        self.lines = [ax.plot(*POS[[i, j]].T, color="0.35", lw=2.4, zorder=1)[0]
                      for i, j in EDGES]
        self.arrows = []
        for i, j in EDGES:
            a = FancyArrowPatch(POS[i], POS[j], arrowstyle="-|>", mutation_scale=22,
                                shrinkA=19, shrinkB=19, color="0.35", lw=2.4, zorder=1)
            ax.add_patch(a); self.arrows.append(a)
        self.nodes = ax.scatter(POS[:, 0], POS[:, 1], s=1300, c="white",
                                edgecolors="0.2", linewidths=2, zorder=2)
        self.inner = [ax.text(*POS[k], "", ha="center", va="center", fontsize=15,
                              zorder=3) for k in range(N)]
        off = [(-0.42, 0.18), (-0.42, -0.18), (0.1, -0.42), (0.0, -0.42)]
        self.names = [ax.text(POS[k, 0] + off[k][0], POS[k, 1] + off[k][1],
                              NODE_LAB[k], ha="center", va="center", fontsize=16,
                              color="0.25") for k in range(N)]
        doff = [(0.0, 0.42), (0.0, -0.42), (0.05, 0.42), (0.0, 0.42)]
        self.degs = [ax.text(POS[k, 0] + doff[k][0], POS[k, 1] + doff[k][1], "",
                             ha="center", va="center", fontsize=14, color=BLUE)
                     for k in range(N)]
        eoff = [(-0.38, 0.0), (0.18, -0.30), (0.18, 0.30), (0.0, 0.25)]
        self.elabs = []
        for h, (i, j) in enumerate(EDGES):
            m = POS[[i, j]].mean(0) + eoff[h]
            self.elabs.append(ax.text(*m, "", ha="center", va="center",
                                      fontsize=14, color=ORANGE))

    def show(self, k_edges=M, directed=False, hi_edges=(), hi_nodes=(),
             inner=None, degs=False, elab=None, dashed=(), node_color=None,
             flip=()):
        for h, (i, j) in enumerate(EDGES):
            self.arrows[h].set_positions(*(POS[[j, i]] if h in flip else POS[[i, j]]))
        for h in range(M):
            on = h < k_edges
            col = ORANGE if h in hi_edges else "0.35"
            ls = (0, (4, 3)) if h in dashed else "-"
            self.lines[h].set_visible(on and not directed)
            self.arrows[h].set_visible(on and directed)
            self.lines[h].set_color(col); self.lines[h].set_linestyle(ls)
            self.lines[h].set_alpha(0.35 if h in dashed else 1)
            self.arrows[h].set_color(col)
            self.elabs[h].set_text("" if (elab is None or not on) else elab[h])
        ec = ["0.2"] * N
        fc = ["white"] * N if node_color is None else node_color
        for k in hi_nodes:
            ec[k] = ORANGE
        self.nodes.set_edgecolors(ec); self.nodes.set_facecolors(fc)
        self.nodes.set_linewidths([3.5 if k in hi_nodes else 2 for k in range(N)])
        for k in range(N):
            self.inner[k].set_text("" if inner is None else inner[k])
            self.degs[k].set_text(f"$d_{k + 1}={DEG[k]}$" if degs else "")


def main(out):
    fr = Frame("Graphs and their matrices")
    fig = fr.fig
    axg = fig.add_axes([0.02, 0.15, 0.46, 0.64])
    axm = fig.add_axes([0.52, 0.15, 0.44, 0.64])
    axs = fig.add_axes([0.58, 0.24, 0.36, 0.48])
    fr.panels += [axg, axm, axs]
    g, mv = GraphView(axg), MatView(axm)
    VCOLS = NODE_LAB

    # spectrum panel
    lam = np.linalg.eigvalsh(L)
    L_cut = L.copy(); L_cut[2, 3] = L_cut[3, 2] = 0; L_cut[2, 2] -= 1; L_cut[3, 3] -= 1
    lam_cut = np.linalg.eigvalsh(L_cut)
    stems = axs.bar(np.arange(1, N + 1), lam, color=BLUE, width=0.55)
    axs.set_xlim(0.4, N + 0.6); axs.set_ylim(0, 5)
    axs.set_xticks(range(1, N + 1))
    axs.set_xticklabels([f"$\\lambda_{k}$" for k in range(1, N + 1)], fontsize=15)
    axs.set_ylabel("eigenvalue of $L$", fontsize=13)
    vals = [axs.text(k + 1, 0, "", ha="center", va="bottom", fontsize=13)
            for k in range(N)]

    def spectrum(ev, mark2=False):
        for k, b in enumerate(stems):
            b.set_height(max(ev[k], 0.03))
            b.set_color(ORANGE if (mark2 and k == 1) or (ev[k] < 1e-9) else BLUE)
            vals[k].set_position((k + 1, max(ev[k], 0.03) + 0.08))
            vals[k].set_text(f"{ev[k]:.2f}".replace("-0.00", "0.00"))

    def panels(graph=True, matrix=False, spec=False):
        axg.set_visible(graph); axm.set_visible(matrix); axs.set_visible(spec)
        axg.set_position([0.02, 0.15, 0.46, 0.64] if (matrix or spec)
                         else [0.27, 0.15, 0.46, 0.64])

    def seg_edges(s):
        panels(); g.show(k_edges=int(np.ceil(4 * s)) if s > 0 else 0)

    def seg_graph(**kw):
        def f(s):
            panels(); g.show(**kw)
        return f

    def seg_fill_A(s):
        panels(matrix=True)
        k = min(M, int(np.floor(5 * s)))           # edges entered so far
        shown = np.zeros((N, N), bool)
        for h in range(k):
            i, j = EDGES[h]; shown[i, j] = shown[j, i] = True
        hi, he = (), ()
        if 0 < k <= M:
            i, j = EDGES[k - 1]; hi = [(i, j), (j, i)]; he = (k - 1,)
        if s >= 0.999:
            shown[:] = True; hi, he = (), ()
        g.show(hi_edges=he)
        mv.show(A, "A =", VCOLS, shown=shown, hi=hi)

    def seg_matrix(Mx, name, cols=VCOLS, hi=(), grey=None, side=None, gkw=None,
                   directed=False, phase=None):
        def f(s):
            panels(matrix=True)
            if phase is not None:              # two-step segment: flip, then L
                first = s < 0.5
                g.show(directed=True, flip=(2,), hi_edges=(2,))
                if first:
                    mv.show(B_flip, "B =", EDGE_LAB, hi=[(0, 2), (2, 2)])
                else:
                    mv.show(L, "L =", VCOLS)
                return
            g.show(directed=directed, **(gkw or {}))
            mv.show(Mx, name, cols, hi=hi, grey=grey, side=side)
        return f

    def seg_fill_B(s):
        panels(matrix=True)
        k = min(M, int(np.floor(5 * s)))
        shown = np.zeros((N, M), bool); shown[:, :k] = True
        hi, he = (), ()
        if 0 < k <= M:
            i, j = EDGES[k - 1]; hi = [(i, k - 1), (j, k - 1)]; he = (k - 1,)
        if s >= 0.999:
            shown[:] = True; hi, he = (), ()
        g.show(directed=True, hi_edges=he)
        mv.show(B, "B =", EDGE_LAB, shown=shown, hi=hi)

    def seg_build_L(s):
        panels(matrix=True)
        k = min(M, int(np.floor(5 * s)))
        part = np.zeros((N, N), int)
        for h in range(k):
            b = B[:, h:h + 1]; part += b @ b.T
        hi, he = (), ()
        if 0 < k <= M:
            i, j = EDGES[k - 1]; hi = [(i, i), (i, j), (j, i), (j, j)]; he = (k - 1,)
        if s >= 0.999:
            hi, he = (), ()
        g.show(directed=True, hi_edges=he)
        mv.show(part, "L =", VCOLS, hi=hi)

    diffs = [f"${X[i] - X[j]:+d}$".replace("+", "") if X[i] - X[j] < 0
             else f"${X[i] - X[j]}$" for i, j in EDGES]
    sq = [f"$({d})^2$" for d in [X[i] - X[j] for i, j in EDGES]]
    B_flip = B.copy(); B_flip[:, 2] *= -1
    grey4 = np.zeros((N, N), bool); grey4[3, :] = grey4[:, 3] = True
    row0 = ["$\\Sigma=0$"] * N

    segs = [
        title_segment(fr, "Graphs and their matrices",
                      "the notation behind the whole paper"),
        # 1 the graph
        Segment("A graph is a set of nodes joined by edges.", seg_edges,
                chapter="1  The graph",
                formula=r"$\mathcal{G}=(\mathcal{V},\mathcal{E}),\qquad "
                        r"\mathcal{V}=\{v_1,\dots,v_n\}$"),
        Segment(r"Each edge $\{v_i,v_j\}$ carries a weight $w_{ij}>0$; "
                r"here every weight is 1.", seg_graph(),
                formula=r"$w_{ij}=w_{ji}>0\quad \mathrm{for}\ \{v_i,v_j\}\in\mathcal{E}$"),
        Segment(r"The neighbours of a node are the nodes it shares an edge with.",
                seg_graph(hi_nodes=(0, 1, 3), hi_edges=(1, 2, 3)),
                formula=r"$\mathcal{N}_3=\{v_1,v_2,v_4\}$"),
        Segment(r"The degree $d_i$ is the total weight of the edges at $v_i$.",
                seg_graph(degs=True),
                formula=r"$d_i=\sum_{j\in\mathcal{N}_i} w_{ij}$"),
        # 2 adjacency and degree
        Segment(r"The adjacency matrix $A$ has $w_{ij}$ in row $i$ and column $j$ "
                r"for every edge, and 0 elsewhere.", seg_fill_A,
                chapter="2  Adjacency and degree", hold=0.15,
                formula=r"$A_{ij}=w_{ij}\ \ \mathrm{if}\ \{v_i,v_j\}\in\mathcal{E},"
                        r"\qquad A_{ij}=0\ \ \mathrm{otherwise}$"),
        Segment(r"Each edge fills two cells, so $A$ is symmetric: $A=A^\top$.",
                seg_matrix(A, "A =", hi=[(2, 3), (3, 2)], gkw=dict(hi_edges=(3,)))),
        Segment(r"The row sums of $A$ are the degrees; the degree matrix $D$ "
                r"puts them on the diagonal.",
                seg_matrix(D, "D =", hi=[(k, k) for k in range(N)],
                           gkw=dict(degs=True)),
                formula=r"$D=\mathrm{diag}(d_1,\dots,d_n)$"),
        # 3 Laplacian
        Segment(r"The Laplacian matrix is $L=D-A$: degrees on the diagonal, "
                r"minus the weights off it.",
                seg_matrix(L, "L =", gkw=dict(degs=True)),
                chapter="3  The Laplacian", formula=r"$L=D-A$"),
        Segment(r"Every row of $L$ sums to zero, so $L\mathbf{1}_n=\mathbf{0}_n$: "
                r"constant vectors are in its kernel.",
                seg_matrix(L, "L =", side=row0),
                formula=r"$L\mathbf{1}_n=\mathbf{0}_n$"),
        Segment(r"A principal submatrix keeps the same rows and columns; "
                r"deleting those of $v_4$ gives $L_{\mathcal{FF}}$.",
                seg_matrix(L, "L =", grey=grey4,
                           gkw=dict(hi_nodes=(0, 1, 2))),
                formula=r"$\mathcal{F}=\{v_1,v_2,v_3\}:\qquad L_{\mathcal{FF}}="
                        r"[L_{ij}]_{i,j\in\mathcal{F}}$"),
        # 4 incidence
        Segment(r"Give each edge an orientation $h=(v_i,v_j)$; "
                r"any choice will do.",
                seg_graph(directed=True, elab=EDGE_LAB), chapter="4  Incidence"),
        Segment(r"The incidence matrix $B$ has one column per edge: $+1$ at the "
                r"tail, $-1$ at the head.", seg_fill_B, hold=0.15,
                formula=r"$B_{ih}=+1,\quad B_{jh}=-1\quad \mathrm{for}\ h=(v_i,v_j)$"),
        Segment(r"Each edge adds a $2\times2$ block to the Laplacian, so that "
                r"$L=BWB^\top$.", seg_build_L, hold=0.2,
                formula=r"$L=\sum_{h} w_h\,\boldsymbol{\beta}_h\boldsymbol{\beta}_h^\top"
                        r"=BWB^\top,\qquad W=\mathrm{diag}(w_1,\dots,w_m)$"),
        Segment(r"Reversing $e_3$ flips the signs of its column of $B$, "
                r"but $L=BWB^\top$ does not change.",
                seg_matrix(L, "L =", phase=True), seconds=7.0, hold=0.0),
        # 5 quadratic form
        Segment(r"Put a value $x_i$ on each node: $B^\top\mathbf{x}$ lists the "
                r"differences across the edges.",
                seg_graph(directed=True, inner=[f"{v}" for v in X], elab=diffs),
                chapter="5  The quadratic form",
                formula=r"$(B^\top\mathbf{x})_h=x_i-x_j\quad \mathrm{for}\ h=(v_i,v_j)$"),
        Segment(r"So $\mathbf{x}^\top L\mathbf{x}$ is the total squared disagreement "
                r"on the edges; here $1+1+4+25=31$.",
                seg_graph(inner=[f"{v}" for v in X], elab=sq),
                formula=r"$\mathbf{x}^\top L\mathbf{x}=\|B^\top\mathbf{x}\|_W^2"
                        r"=\sum_{\{v_i,v_j\}\in\mathcal{E}} w_{ij}(x_i-x_j)^2$"),
        Segment(r"On a connected graph it vanishes only when all the values "
                r"agree.",
                seg_graph(inner=["1"] * N, elab=["$0$"] * M),
                formula=r"$\mathbf{x}^\top L\mathbf{x}=0\ \Leftrightarrow\ "
                        r"\mathbf{x}=c\,\mathbf{1}_n$"),
        # 6 spectrum
        Segment(r"Hence $L$ is symmetric and positive semidefinite: its "
                r"eigenvalues are real and nonnegative.",
                lambda s: (panels(spec=True), g.show(), spectrum(lam)),
                chapter="6  The spectrum in brief",
                formula=r"$0=\lambda_1\leq\lambda_2\leq\dots\leq\lambda_n$"),
        Segment(r"Remove the pendant edge: two connected components, "
                r"two zero eigenvalues.",
                lambda s: (panels(spec=True), g.show(dashed=(3,)), spectrum(lam_cut)),
                formula=r"$\#\{k:\lambda_k=0\}=\#\{\mathrm{connected\ components}\}$"),
        Segment(r"$\lambda_2$, the algebraic connectivity, is positive exactly "
                r"when the graph is connected.",
                lambda s: (panels(spec=True), g.show(), spectrum(lam, mark2=True)),
                formula=r"$\lambda_2(L)>0\ \Leftrightarrow\ \mathcal{G}\ "
                        r"\mathrm{connected}$"),
        Segment(r"These are all the objects the paper needs: next, one "
                r"least-squares problem built on $B$.",
                seg_matrix(B, "B =", cols=EDGE_LAB, directed=True)),
        end_segment(fr),
    ]
    import os
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v00_graphs.mp4")
