"""Video 3: spectral clustering (Section 5), silent, with the theory.

Chapters: the problem (cut, vol and Ncut); two clusters (Ncut as a Laplacian
quadratic form, relaxation, Cheeger); k clusters (spectral embedding, row
normalization, k-means); how many clusters (eigengap); back to space.
Data and pipeline are those of Figure 4 (code/fig4_clustering.py).

Usage: python v3_clustering.py [output.mp4]
"""
import os
import sys

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from video_common import (BLUE, ORANGE, GREEN, PINK, GREY, Frame, Segment,
                          title_segment, end_segment, render, ease)
from common import SEED, graph_clustering, normalize_layout, spectra
from fig4_clustering import best_match, eigengap, kmeans, ncut, pca2

COLS = np.array([to_rgba(c) for c in (BLUE, ORANGE, GREEN, PINK)])
LIGHT = np.array(to_rgba("0.6"))
RED = "#C0392B"


def pipeline():
    """The computation of fig4_clustering.main, without writing files."""
    G, A, d, L, chain, xyz = graph_clustering()
    lam, Q, Lnorm, lam_n, Q_n = spectra(L, d)
    n = G.number_of_nodes()
    k_star, gap, runner_up = eigengap(lam_n)
    U = Q_n[:, :k_star]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, _ = kmeans(U, k_star, np.random.default_rng(SEED))
    acc, mapping = best_match(lab, chain, k_star)
    names = sorted(set(chain.tolist()))
    order = [q for c, q in sorted(mapping.items(), key=lambda it: names.index(it[0]))]
    order += [q for q in range(k_star) if q not in order]
    lab = np.array([order.index(q) for q in lab])
    chain_id = np.array([names.index(c) for c in chain])
    partner = {"B": "A", "D": "C"}
    absorbed = sum(1 for i in range(n) if chain[i] in partner
                   and lab[i] == names.index(partner[chain[i]]))
    return dict(G=G, A=A, d=d, L=L, n=n, chain=chain_id, xyz=xyz, lam_n=lam_n,
                Q_n=Q_n, U=U, k=k_star, runner_up=runner_up, lab=lab, acc=acc,
                absorbed=absorbed, ncut=ncut(lab, A, d))


def main(out):
    R = pipeline()
    n, d, A, lam_n, Q_n, k = R["n"], R["d"], R["A"], R["lam_n"], R["Q_n"], R["k"]
    edges = np.array(R["G"].edges())
    m = len(edges)
    lab, chain = R["lab"], R["chain"]
    wrong = lab != chain
    n_ok = int(n - wrong.sum())
    acc = 100 * R["acc"]
    margin = 100 * (1 - R["runner_up"])

    # layouts: space (Figure 1(c)), spectral embedding (Figure 4(b)), NJW rows
    P_space = normalize_layout(pca2(R["xyz"]), per_axis=False)
    P_emb = normalize_layout(np.column_stack([Q_n[:, 1] / np.sqrt(d),
                                              Q_n[:, 2] / np.sqrt(d)]), per_axis=True)
    P_rows = normalize_layout(R["U"][:, 1:3], per_axis=True)

    # two clusters: second generalized eigenvector, thresholded at zero
    v2 = Q_n[:, 1] / np.sqrt(d)
    side = (v2 > 0).astype(int)
    ncut2 = ncut(side, A, d)
    lam2 = lam_n[1]
    # cutting off a single residue (the one of smallest degree)
    lone = int(np.argmin(d))
    ncut1 = ncut((np.arange(n) == lone).astype(int), A, d)
    lone_nbrs = np.flatnonzero(A[lone])

    fr = Frame("Spectral clustering")
    fig = fr.fig
    POS_L, POS_C = [0.03, 0.13, 0.46, 0.68], [0.27, 0.13, 0.46, 0.68]
    axg = fig.add_axes(POS_C)
    axv = fig.add_axes([0.58, 0.21, 0.38, 0.50])
    axs = fig.add_axes([0.58, 0.21, 0.38, 0.50])
    fr.panels += [axg, axv, axs]

    # residues
    ec = LineCollection(P_space[edges], colors="0.75", lw=0.35, zorder=1)
    axg.add_collection(ec)
    sc = axg.scatter(P_space[:, 0], P_space[:, 1], s=16, c=COLS[chain],
                     edgecolors="none", zorder=2)
    lone_edges = LineCollection(P_space[np.column_stack([np.full(len(lone_nbrs), lone),
                                                         lone_nbrs])],
                                colors=ORANGE, lw=2.2, zorder=3)
    axg.add_collection(lone_edges)
    lone_ring = axg.scatter([P_space[lone, 0]], [P_space[lone, 1]], s=260,
                            facecolors="none", edgecolors="k", linewidths=2.0, zorder=4)
    wrong_mk = axg.scatter(P_space[wrong, 0], P_space[wrong, 1], s=60, marker="x",
                           c="k", linewidths=1.3, zorder=5)
    legend = [axg.text(0.0, 0.98 - 0.055 * q, "", transform=axg.transAxes,
                       fontsize=12, color=COLS[q], ha="left", va="top")
              for q in range(4)]
    glabel = axg.text(0.5, -0.05, "", transform=axg.transAxes, ha="center",
                      fontsize=12, color="0.3")
    axg.set_aspect("equal"); axg.axis("off"); axg.set_xticks([]); axg.set_yticks([])
    axg.set_xlim(-1.40, 1.08); axg.set_ylim(-1.08, 1.08)

    # sorted entries of v2
    srt = np.argsort(v2)
    axv.axhline(0, color="0.6", lw=0.8)
    vs = axv.scatter(np.arange(1, n + 1), v2[srt], s=7, c=[GREY] * n)
    axv.set_xlim(0, n + 1)
    pad = 0.1 * np.abs(v2).max()
    axv.set_ylim(v2.min() - pad, v2.max() + pad)
    axv.set_xlabel("residues, sorted", fontsize=12)
    axv.set_ylabel(r"entries of $\mathbf{v}_2$", fontsize=12)
    axv.set_yticks([0])
    vlabel = axv.text(0.03, 0.92, "", transform=axv.transAxes, fontsize=12,
                      color="0.25", va="top")

    # spectrum of L_norm, first ten eigenvalues
    idx = np.arange(1, 11)
    axs.plot(idx, lam_n[:10], "-o", color=BLUE, ms=6, lw=1.4)
    gap_lines = [axs.plot([kk, kk + 1], [lam_n[kk - 1], lam_n[kk]], color=GREY,
                          lw=4, alpha=0.0, solid_capstyle="round")[0]
                 for kk in range(2, 10)]
    axs.set_xlim(0.5, 10.5); axs.set_ylim(-0.004, 0.09)
    axs.set_xticks([2, 4, 6, 8, 10])
    axs.set_xlabel("index $i$", fontsize=12)
    axs.set_ylabel(r"$\lambda_i(L_{\mathrm{norm}})$", fontsize=12)
    slabel = axs.text(0.03, 0.92, "", transform=axs.transAxes, fontsize=13,
                      color=RED, va="top")

    chain_names = [r"chain A ($\alpha$)", r"chain B ($\beta$)",
                   r"chain C ($\alpha$)", r"chain D ($\beta$)"]
    cluster_names = [f"cluster {q + 1}" for q in range(4)]
    cmap_v2 = lambda: np.array([to_rgba(BLUE) if x > 0 else to_rgba(ORANGE) for x in v2])
    shade = np.clip(0.5 + 0.5 * v2 / np.abs(v2).max(), 0, 1)
    import matplotlib.pyplot as plt
    V2COL = plt.get_cmap("coolwarm_r")(shade)

    def show(layout=("space", "space", 0.0), colour="chain", blend=1.0,
             edges_alpha=0.0, panel=None, lone_on=False, wrong_on=False,
             legend_on=None, label="", vmode="grey", vtext="", gaps=0.0,
             best=False, runner=False, stext=""):
        place = {"space": P_space, "emb": P_emb, "rows": P_rows}
        a, b, t = layout
        t = ease(t)
        P = (1 - t) * place[a] + t * place[b]
        axg.set_position(POS_L if panel else POS_C)
        sc.set_offsets(P)
        col = {"chain": COLS[chain], "grey": np.tile(LIGHT, (n, 1)),
               "cluster": COLS[lab], "v2": V2COL, "sign": cmap_v2()}
        if isinstance(colour, tuple):
            c = (1 - blend) * col[colour[0]] + blend * col[colour[1]]
        else:
            c = col[colour]
        sc.set_facecolors(c)
        ec.set_segments(P[edges]); ec.set_alpha(edges_alpha)
        ec.set_visible(edges_alpha > 0)
        lone_edges.set_visible(lone_on); lone_ring.set_visible(lone_on)
        wrong_mk.set_visible(wrong_on)
        names = {"chain": chain_names, "cluster": cluster_names}.get(legend_on)
        for q, tx in enumerate(legend):
            tx.set_text(names[q] if names else "")
        glabel.set_text(label)
        axv.set_visible(panel == "v2")
        vs.set_facecolors({"grey": np.tile(LIGHT, (n, 1)), "v2": V2COL[srt],
                           "sign": cmap_v2()[srt]}[vmode])
        vlabel.set_text(vtext)
        axs.set_visible(panel == "spec")
        for j, ln in enumerate(gap_lines):
            kk = j + 2
            if best and kk == k:
                ln.set_color(RED); ln.set_alpha(1.0)
            elif runner and kk == 6:
                ln.set_color(ORANGE); ln.set_alpha(1.0)
            else:
                ln.set_color("0.35"); ln.set_alpha(0.6 * np.clip(gaps * 8 - j, 0, 1))
        slabel.set_text(stext)

    still = lambda **kw: (lambda s: show(**kw))

    def morph(a, b, **kw):
        return lambda s: show(layout=(a, b, s), **kw)

    def recolour(c0, c1, **kw):
        return lambda s: show(colour=(c0, c1), blend=ease(s), **kw)

    segs = [
        title_segment(fr, "Spectral clustering", "Problem 1 over a discrete set"),
        # 1  the problem
        Segment(r"Haemoglobin: 574 residues in four chains, in contact when their "
                r"C$\alpha$ atoms are 4 to 8 $\AA$ apart.",
                still(legend_on="chain", edges_alpha=0.35,
                      label=f"{m} contacts; positions projected on two principal axes"),
                chapter="1  The problem"),
        Segment("Goal: groups well connected inside, weakly connected to each "
                "other, and balanced.",
                still(legend_on="chain"),
                formula=r"$\mathrm{cut}(A,\bar A)=\sum_{v_i\in A,\,v_j\in\bar A} w_{ij},"
                        r"\qquad \mathrm{vol}(A)=\sum_{v_i\in A} d_i$"),
        Segment("The normalized cut divides by the volume, so cutting off one "
                "node is expensive.",
                still(colour="grey", lone_on=True,
                      label=r"one residue cut off: $\mathrm{Ncut}=$" + f"{ncut1:.3f}"),
                formula=r"$\mathrm{Ncut}(A_1,\dots,A_k)=\sum_{q=1}^{k}"
                        r"\frac{\mathrm{cut}(A_q,\bar A_q)}{\mathrm{vol}(A_q)}$"),
        Segment("Minimizing Ncut is NP-hard, and spectral clustering is the "
                "standard relaxation.",
                still(colour="grey")),
        # 2  two clusters
        Segment(r"For two clusters, encode the partition in a vector $\mathbf{x}$ "
                r"with two values.",
                still(colour="grey"), chapter="2  Two clusters",
                formula=r"$x_i=\sqrt{\mathrm{vol}(\bar A)/\mathrm{vol}(A)}\ \ \mathrm{if}"
                        r"\ v_i\in A,\qquad x_i=-\sqrt{\mathrm{vol}(A)/\mathrm{vol}(\bar A)}"
                        r"\ \ \mathrm{if}\ v_i\in\bar A$"),
        Segment(r"Then Ncut is exactly a ratio of Laplacian quadratic forms.",
                still(colour="grey"),
                formula=r"$\mathbf{x}^\top D\mathbf{1}_n=0,\qquad "
                        r"\mathrm{Ncut}(A,\bar A)=\frac{\mathbf{x}^\top L\mathbf{x}}"
                        r"{\mathbf{x}^\top D\mathbf{x}}$"),
        Segment("It is the disagreement energy of consensus and drawing, now over "
                "a discrete set of vectors.",
                still(colour="grey"),
                formula=r"$\mathbf{x}^\top L\mathbf{x}=\sum_{\{v_i,v_j\}\in E}"
                        r"w_{ij}\,(x_i-x_j)^2$"),
        Segment("Relaxing the discrete set gives the second generalized "
                r"eigenvector $\mathbf{v}_2$.",
                recolour("grey", "v2", panel="v2", vmode="v2",
                         label=r"colour: entries of $\mathbf{v}_2$"),
                formula=r"$\min\ \frac{\mathbf{x}^\top L\mathbf{x}}{\mathbf{x}^\top D\mathbf{x}}"
                        r"\ \ \mathrm{s.t.}\ \mathbf{x}^\top D\mathbf{1}_n=0"
                        r"\quad\Rightarrow\quad L\mathbf{v}=\mu D\mathbf{v}$"),
        Segment(r"Thresholding $\mathbf{v}_2$ at zero rounds it back to a cut.",
                still(colour="sign", panel="v2", vmode="sign",
                      label=f"{int(side.sum())} + {int(n - side.sum())} residues",
                      vtext=r"$\mathrm{Ncut}=$" + f"{ncut2:.3f}")),
        Segment(r"Cheeger: $\lambda_2(L_{\mathrm{norm}})$ brackets how well the graph "
                r"can be cut at all.",
                still(colour="sign", panel="v2", vmode="sign",
                      vtext=r"$\lambda_2(L_{\mathrm{norm}})=$" + f"{lam2:.4f}"),
                formula=r"$\frac{\lambda_2(L_{\mathrm{norm}})}{2}\leq h_G\leq"
                        r"\sqrt{2\lambda_2(L_{\mathrm{norm}})},\qquad h_G=\min_A"
                        r"\frac{\mathrm{cut}(A,\bar A)}{\min\{\mathrm{vol}(A),"
                        r"\mathrm{vol}(\bar A)\}}$"),
        # 3  k clusters
        Segment(r"For $k$ clusters, column $q$ of $H$ is the indicator of $A_q$ "
                r"divided by $\sqrt{\mathrm{vol}(A_q)}$.",
                still(colour="grey"), chapter="3  k clusters",
                formula=r"$H^\top DH=I_k,\qquad \mathrm{tr}(H^\top LH)"
                        r"=\mathrm{Ncut}(A_1,\dots,A_k)$"),
        Segment(r"Relaxing $H$ gives the first $k$ eigenvectors of "
                r"$L_{\mathrm{norm}}=D^{-1/2}LD^{-1/2}$.",
                still(colour="grey"),
                formula=r"$H=D^{-1/2}Y:\quad \min_{Y^\top Y=I_k}\ "
                        r"\mathrm{tr}(Y^\top L_{\mathrm{norm}}Y)\quad\Rightarrow\quad"
                        r"U=[\mathbf{u}_1,\dots,\mathbf{u}_k]$"),
        Segment("Each residue moves from its place in space to its spectral "
                "coordinates.",
                morph("space", "emb", colour="grey",
                      label=r"projection on $\mathbf{v}_2,\mathbf{v}_3$"),
                hold=0.3),
        Segment(r"Ng, Jordan and Weiss: normalize each row of $U$ to unit length.",
                morph("emb", "rows", colour="grey",
                      label=r"normalized rows of $U$, coordinates 2 and 3"),
                hold=0.3),
        Segment(r"$k$-means on the rows, with $k=4$, rounds the embedding into "
                r"four clusters.",
                recolour("grey", "cluster", layout=("rows", "rows", 1.0),
                         legend_on="cluster",
                         label=r"normalized rows of $U$, coordinates 2 and 3")),
        Segment(r"The same clusters in the projection on $\mathbf{v}_2,\mathbf{v}_3$, "
                r"as in Figure 4(b).",
                morph("rows", "emb", colour="cluster", legend_on="cluster",
                      label=r"projection on $\mathbf{v}_2,\mathbf{v}_3$"),
                hold=0.4),
        # 4  how many clusters
        Segment(r"With $k$ disconnected components, $L_{\mathrm{norm}}$ has $k$ "
                r"zero eigenvalues.",
                still(layout=("emb", "emb", 1.0), colour="cluster", legend_on="cluster",
                      panel="spec"),
                chapter="4  How many clusters"),
        Segment(r"So look for the largest gap after $\lambda_k$, for $k$ from 2 "
                r"to $k_{\max}=9$.",
                lambda s: show(layout=("emb", "emb", 1.0), colour="cluster",
                               legend_on="cluster", panel="spec", gaps=s),
                formula=r"$k^\star=\arg\max_{2\leq k\leq k_{\max}}\ "
                        r"\{\lambda_{k+1}(L_{\mathrm{norm}})-\lambda_k(L_{\mathrm{norm}})\}$"),
        Segment(f"The largest gap follows the fourth eigenvalue, so $k^\\star={k}$.",
                still(layout=("emb", "emb", 1.0), colour="cluster", legend_on="cluster",
                      panel="spec", gaps=1.0, best=True, stext=f"$k^\\star={k}$")),
        Segment(f"It is a heuristic: the runner-up gap, after the sixth, is only "
                f"{margin:.0f}% smaller.",
                still(layout=("emb", "emb", 1.0), colour="cluster", legend_on="cluster",
                      panel="spec", gaps=1.0, best=True, runner=True,
                      stext=f"$k^\\star={k}$")),
        # 5  back to space
        Segment("Back at their positions in space, the four clusters are the four "
                "chains.",
                morph("emb", "space", colour="cluster", legend_on="cluster"),
                chapter="5  Back to space", hold=0.4),
        Segment(f"{n_ok} of {n} residues ({acc:.1f}%) are matched to their true "
                f"chain.",
                still(colour="cluster", legend_on="cluster", wrong_on=True,
                      label=f"x: the {n - n_ok} disagreements; "
                            r"$\mathrm{Ncut}=$" + f"{R['ncut']:.3f}")),
        Segment(f"{R['absorbed']} of the {n - n_ok} disagreements are $\\beta$ residues "
                r"absorbed by the $\alpha$ cluster of the same dimer.",
                still(colour="cluster", legend_on="cluster", wrong_on=True,
                      label=f"x: the {n - n_ok} disagreements")),
        Segment("Spectral clustering is the third view of the same quadratic "
                r"form, with $\lambda_2(L_{\mathrm{norm}})$ as a certificate.",
                still(colour="cluster", legend_on="cluster"),
                chapter="6  Take-aways",
                formula=r"$\mathrm{Ncut}(A,\bar A)=\frac{\mathbf{x}^\top L\mathbf{x}}"
                        r"{\mathbf{x}^\top D\mathbf{x}},\qquad"
                        r"\frac{\lambda_2(L_{\mathrm{norm}})}{2}\leq h_G\leq"
                        r"\sqrt{2\lambda_2(L_{\mathrm{norm}})}$"),
        Segment("Nothing in the procedure knows about proteins: the input is a list "
                f"of {m} contacts.",
                still(colour="chain", legend_on="chain", edges_alpha=0.35)),
        end_segment(fr),
    ]
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v3_clustering.mp4")
