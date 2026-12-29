"""Video 4: ranking from sparse pairwise comparisons (Section 6), silent.

Chapters: the problem; logarithms turn ratios into differences; Theorem 6.1
and consistency along cycles; the distributed SLLS iteration (Algorithm 1);
quality of the ranking; take-away. Graph, data and seeds are those of
Figure 5 (code/fig5_ahp.py), on the small world of Figure 1(d).

Usage: python v4_ahp.py [output.mp4]
"""
import os
import sys

import numpy as np
import networkx as nx
from matplotlib.collections import LineCollection
from scipy.stats import kendalltau

from video_common import (BLUE, ORANGE, GREEN, GREY, Frame, Segment,
                          title_segment, end_segment, render, ease)
from common import SEED, graph_ahp, incidence, spectra
from fig5_ahp import SIGMA_SHOW, N_RUNS, log_ratios, slls

KMAX = 400                                   # iterations shown, as in Figure 5(a)


def experiment():
    """Replay code/fig5_ahp.py with the same seed and the same draws."""
    G, A, d, L = graph_ahp()
    B, edges = incidence(G)
    lam, *_ = spectra(L, d)
    n = G.number_of_nodes()
    L_pinv = np.linalg.pinv(L)
    rng = np.random.default_rng(SEED)
    w_true = np.exp(rng.uniform(np.log(1.0), np.log(9.0), n))
    w_true /= w_true.sum()
    ell = log_ratios(w_true, edges, SIGMA_SHOW, rng)
    r_star = slls(L_pinv, B, ell)
    w_hat = np.exp(r_star); w_hat /= w_hat.sum()
    theta = 1.0 / d.max()
    s = B @ ell
    M = np.eye(n) - theta * L
    rho = max(abs(1 - theta * lam[1]), abs(1 - theta * lam[-1]))
    r = rng.normal(0.0, 1.0, n)
    r_inf = r_star + r.mean()
    R = [r]
    for _ in range(KMAX):
        r = M @ r + theta * s
        R.append(r)
    R = np.array(R)
    err = np.linalg.norm(R - r_inf, axis=1)
    sigmas = np.linspace(0.0, 1.0, 11)
    tau = []
    for sg in sigmas:
        taus = []
        for _ in range(N_RUNS):
            w = np.exp(rng.uniform(np.log(1.0), np.log(9.0), n))
            taus.append(kendalltau(
                w, np.exp(slls(L_pinv, B, log_ratios(w, edges, sg, rng)))).statistic)
        tau.append([np.mean(taus), np.std(taus)])
    return dict(G=G, A=A, d=d, L=L, B=B, edges=edges, lam=lam, n=n,
                L_pinv=L_pinv, w_true=w_true, ell=ell, w_hat=w_hat, theta=theta,
                s=s, rho=rho, R=R, err=err, sigmas=sigmas, tau=np.array(tau),
                tau_shown=kendalltau(w_true, w_hat).statistic)


def triangle():
    """The triad of Remark 6.3: S12 = 2, S23 = 3, S31 = 1/2."""
    Bt = np.array([[1, 0, -1], [-1, 1, 0], [0, -1, 1]], dtype=float)
    b = np.log([2.0, 3.0, 0.5])
    r = np.linalg.pinv(Bt @ Bt.T) @ Bt @ b
    return np.exp(Bt.T @ r), b - Bt.T @ r


def main(out):
    X = experiment()
    n, G, edges, R, err = X["n"], X["G"], X["edges"], X["R"], X["err"]
    lam, theta, rho, d = X["lam"], X["theta"], X["rho"], X["d"]
    m = len(edges)
    pos = nx.circular_layout(G)                 # the layout of Figure 1(d)
    P = np.array([pos[i] for i in range(n)])
    E = np.array(edges)
    order = np.argsort(-X["w_true"])
    lw_true = np.log(X["w_true"]); lw_true -= lw_true.mean()
    vmax = np.abs(lw_true).max()
    k_1e6 = int(np.ceil(np.log(1e-6) / np.log(rho)))
    cond = np.linalg.norm(X["L_pinv"] @ X["B"], 2)
    fit, resid = triangle()
    tau = X["tau"]
    hub = int(np.argmax(d))
    nbrs = np.nonzero(X["A"][hub])[0]
    he = edges.index((0, 1))                     # the judgement shown in chapter 1
    S01 = float(np.exp(X["ell"][he]))
    ratio01 = float(X["w_true"][0] / X["w_true"][1])

    fr = Frame("Ranking from sparse pairwise comparisons")
    fig = fr.fig
    LEFT, CENTRE = [0.02, 0.14, 0.44, 0.68], [0.25, 0.15, 0.50, 0.69]
    axg = fig.add_axes(LEFT)
    axu = fig.add_axes([0.56, 0.50, 0.41, 0.27])
    axe = fig.add_axes([0.56, 0.15, 0.41, 0.25])
    axt = fig.add_axes([0.52, 0.15, 0.44, 0.62])
    axb = fig.add_axes([0.60, 0.19, 0.34, 0.56])
    fr.panels += [axg, axu, axe, axt, axb]

    # graph
    axg.add_collection(LineCollection(P[E], colors="0.80", lw=0.9, zorder=1))
    sc = axg.scatter(P[:, 0], P[:, 1], c=lw_true, cmap="viridis", vmin=-vmax,
                     vmax=vmax, s=95, edgecolors="0.25", linewidths=0.6, zorder=2)
    (hedge,) = axg.plot(P[[0, 1], 0], P[[0, 1], 1], color=ORANGE, lw=3.5, zorder=1.5)
    hlab = [axg.text(*(1.13 * P[i]), t, ha="center", va="center", fontsize=15,
                     color=ORANGE) for i, t in ((0, "$i$"), (1, "$j$"))]
    hl = axg.scatter(P[nbrs, 0], P[nbrs, 1], s=280, facecolors="none",
                     edgecolors=ORANGE, linewidths=2.0, zorder=3)
    hh = axg.scatter([P[hub, 0]], [P[hub, 1]], s=440, facecolors="none",
                     edgecolors="k", linewidths=2.2, zorder=3)
    arrows = [axg.annotate("", xy=P[hub], xytext=P[j], zorder=4,
                           arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
              for j in nbrs]
    glabel = axg.text(0.5, -0.05, "", transform=axg.transAxes, ha="center",
                      fontsize=12, color="0.3")
    axg.set_aspect("equal"); axg.axis("off")
    axg.set_xlim(-1.2, 1.2); axg.set_ylim(-1.2, 1.2)

    # utilities, sorted by the true ranking
    idx = np.arange(1, n + 1)
    axu.plot(idx, X["w_true"][order], color=BLUE, marker="o", ms=3.5, lw=1.2,
             label="true")
    (pu,) = axu.plot(idx, X["w_hat"][order], ls="none", marker="s", ms=6,
                     mfc="none", mec=ORANGE, mew=1.4, label="SLLS")
    axu.set_xlim(0, n + 1); axu.set_ylim(0, 0.105)
    axu.set_yticks([0, 0.03, 0.06, 0.09])
    axu.set_xlabel("alternatives, sorted by true utility", fontsize=11, labelpad=1)
    axu.set_ylabel(r"utility $w_i$", fontsize=12)
    axu.legend(loc="upper right", fontsize=11, frameon=False)
    ulabel = axu.text(0.40, 0.88, "", transform=axu.transAxes, ha="center",
                      fontsize=12, color="0.25")

    # error of the distributed iteration, or Kendall tau against sigma
    kk = np.arange(KMAX + 1)
    (le,) = axe.semilogy([], [], color=BLUE, lw=1.8)
    (lb,) = axe.semilogy([], [], color=ORANGE, ls="--", lw=1.3)
    elabel = axe.text(0.97, 0.85, "", transform=axe.transAxes, ha="right",
                      color=ORANGE, fontsize=12)
    (lt,) = axe.plot([], [], color=BLUE, marker="o", ms=4, lw=1.6)
    band = [None]

    def error_axes():
        axe.set_yscale("log"); axe.set_xlim(0, KMAX); axe.set_ylim(1e-8, 1e3)
        axe.set_yticks([1e-6, 1e-3, 1e0, 1e3])
        axe.set_xlabel("iteration $k$", fontsize=12, labelpad=1)
        axe.set_ylabel(r"$\|\mathbf{r}(k)-\mathbf{r}_\infty\|$", fontsize=12)

    def tau_axes():
        axe.set_yscale("linear"); axe.set_xlim(0, 1); axe.set_ylim(0.35, 1.05)
        axe.set_yticks([0.4, 0.6, 0.8, 1.0])
        axe.set_xlabel(r"perturbation level $\sigma$", fontsize=12, labelpad=1)
        axe.set_ylabel(r"Kendall $\tau$", fontsize=12)

    # edge data against the true log-differences
    lw = np.log(X["w_true"])
    diff = np.array([lw[i] - lw[j] for (i, j) in edges])
    lim = 1.05 * max(np.abs(diff).max(), np.abs(X["ell"]).max())
    axb.plot([-lim, lim], [-lim, lim], color=GREY, lw=1.0, ls="--")
    axb.scatter(diff, X["ell"], s=22, color=BLUE, zorder=2)
    axb.scatter([diff[he]], [X["ell"][he]], s=90, color=ORANGE, zorder=3)
    axb.set_xlim(-lim, lim); axb.set_ylim(-lim, lim); axb.set_aspect("equal")
    axb.set_xlabel(r"$r_i-r_j$ (true)", fontsize=12)
    axb.set_ylabel(r"$b_h=\ln S_{ij}$", fontsize=12)
    axb.text(0.03, 0.95, rf"{m} edges, $\sigma={SIGMA_SHOW}$", transform=axb.transAxes,
             ha="left", va="top", fontsize=12, color="0.25")

    # the triad of Remark 6.3
    T = np.array([[0.0, 0.62], [-0.62, -0.45], [0.62, -0.45]])
    for a, b in ((0, 1), (1, 2), (2, 0)):
        axt.annotate("", xy=T[b] + 0.13 * (T[a] - T[b]) / np.linalg.norm(T[a] - T[b]),
                     xytext=T[a] + 0.13 * (T[b] - T[a]) / np.linalg.norm(T[a] - T[b]),
                     arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.8,
                                     mutation_scale=18))
    axt.scatter(T[:, 0], T[:, 1], s=900, c="white", edgecolors="0.25",
                linewidths=1.5, zorder=3)
    for i in range(3):
        axt.text(*T[i], f"{i + 1}", ha="center", va="center", fontsize=16, zorder=4)
    mids = [(T[0] + T[1]) / 2 + [-0.22, 0.05], (T[1] + T[2]) / 2 + [0, -0.16],
            (T[2] + T[0]) / 2 + [0.24, 0.05]]
    names = ["$S_{12}$", "$S_{23}$", "$S_{31}$"]
    tlabels = [axt.text(*mids[h], "", ha="center", va="center", fontsize=16)
               for h in range(3)]
    tcap = axt.text(0.0, -0.95, "", ha="center", va="center", fontsize=14,
                    color="0.25")
    axt.set_aspect("equal"); axt.axis("off")
    axt.set_xlim(-1.1, 1.1); axt.set_ylim(-1.1, 0.9)

    def colours(r):
        sc.set_array(r - r.mean())

    def show(k=None, right=None, judgement=False, update=False, tri=None,
             tau_upto=0.0):
        """k: iterate shown on graph and utilities (None: true utilities);
        right: None, 'iterate' (utilities + error), 'quality' (utilities + tau),
        'triangle', 'edges'; tri: None, 'data', 'fit'."""
        axg.set_position(LEFT if right else CENTRE)
        if isinstance(k, tuple):                 # plain consensus, b = 0
            colours(C[int(round(k[1]))])
            glabel.set_text(r"colour: $r_i(k)$ with $\mathbf{b}=\mathbf{0}$ (centred)")
        elif k is None:
            colours(lw_true)
            glabel.set_text(r"colour: true $\ln w_i$, unknown (centred)")
        else:
            j = int(round(k))
            colours(R[j])
            w = np.exp(R[j]); w /= w.sum()
            pu.set_ydata(w[order])
            glabel.set_text(r"colour: estimate $r_i(k)$ (centred)")
            ulabel.set_text(f"k = {j}" if right == "iterate" else "")
        hedge.set_visible(judgement)
        for t in hlab:
            t.set_visible(judgement)
        if judgement:
            glabel.set_text(rf"one judgement: $S_{{ij}}={S01:.2f}$, "
                            rf"while $w_i/w_j={ratio01:.2f}$")
        for art in [hl, hh] + arrows:
            art.set_visible(update)
        axu.set_visible(right in ("iterate", "quality"))
        axe.set_visible(right in ("iterate", "quality"))
        axt.set_visible(right == "triangle")
        axb.set_visible(right == "edges")
        if right == "iterate":
            error_axes()
            j = int(round(k))
            le.set_data(kk[:j + 1], err[:j + 1])
            lb.set_data(kk[:j + 1], err[0] * rho ** kk[:j + 1])
            elabel.set_text(r"$\|\mathbf{r}(0)-\mathbf{r}_\infty\|\,\rho(\theta)^k$"
                            if j > 0 else "")
            lt.set_data([], [])
            if band[0] is not None:
                band[0].remove(); band[0] = None
        elif right == "quality":
            tau_axes()
            le.set_data([], []); lb.set_data([], []); elabel.set_text("")
            q = int(np.floor(tau_upto * (len(X["sigmas"]) - 1) + 1e-9)) + 1
            lt.set_data(X["sigmas"][:q], tau[:q, 0])
            if band[0] is not None:
                band[0].remove()
            band[0] = axe.fill_between(X["sigmas"][:q],
                                       tau[:q, 0] - tau[:q, 1],
                                       np.minimum(tau[:q, 0] + tau[:q, 1], 1),
                                       color=BLUE, alpha=0.15, lw=0)
            ulabel.set_text(rf"$\sigma={SIGMA_SHOW}$, Kendall "
                            rf"$\tau={X['tau_shown']:.2f}$")
        if right == "triangle":
            for h in range(3):
                if tri == "data":
                    v = ["2", "3", r"\frac{1}{2}"][h]
                    tlabels[h].set_text(f"{names[h][:-1]}={v}$")
                    tlabels[h].set_color("0.1")
                else:
                    tlabels[h].set_text(f"{names[h][:-1]}\\approx{fit[h]:.2f}$")
                    tlabels[h].set_color(GREEN)
            tcap.set_text("cycle product $= 3$" if tri == "data" else
                          rf"fitted: product $= 1$, each divided by "
                          rf"$3^{{1/3}}\approx{np.exp(resid[0]):.2f}$")

    C = [R[KMAX]]
    M0 = np.eye(n) - theta * X["L"]
    for _ in range(120):
        C.append(M0 @ C[-1])

    still = lambda **kw: (lambda s: show(**kw))
    run = lambda a, b, **kw: (lambda s: show(k=a + (b - a) * ease(s), **kw))
    sweep = lambda **kw: (lambda s: show(k=KMAX, right="quality",
                                         tau_upto=ease(s), **kw))

    segs = [
        title_segment(fr, "Ranking from sparse pairwise comparisons",
                      "Problem 1 with ratios on the edges"),
        Segment(rf"{n} alternatives, each with an unknown utility $w_i$: "
                r"the goal is a ranking.",
                still(), chapter="1  The problem"),
        Segment(r"A decision maker only gives relative judgements $S_{ij}$, "
                r"perturbed multiplicatively.",
                still(judgement=True),
                formula=r"$S_{ij}=\frac{w_i}{w_j}\,\epsilon_{ij},\qquad "
                        r"\epsilon_{ij}>0,\quad \epsilon_{ji}=1/\epsilon_{ij}$"),
        Segment(rf"Only the {m} pairs of a sparse small world are compared, "
                rf"about four out of {n - 1} per alternative.",
                still()),
        Segment("Logarithms turn ratios into differences.",
                still(judgement=True, right="edges"), chapter="2  Ratios become differences",
                formula=r"$r_i=\ln w_i,\qquad b_h=\ln S_{ij}"
                        r"=r_i-r_j+\ln\epsilon_{ij}$"),
        Segment(r"Stacked over the edges, the data are noisy differences "
                r"of the log-utilities.",
                still(right="edges"),
                formula=r"$\mathbf{b}=B^\top\mathbf{r}+\boldsymbol{\eta}$"),
        Segment(r"Logarithmic least squares is Problem 1 with edge data "
                r"$\mathbf{b}$ and $W=I$.",
                still(right="edges"),
                formula=r"$\widetilde{\mathbf{w}}=\exp\left(\arg\min_{\mathbf{r}}"
                        r"\ \|B^\top\mathbf{r}-\mathbf{b}\|^2\right)$"),
        Segment(r"Theorem 6.1: the optimum solves a Laplacian system, always "
                r"solvable on a connected graph.",
                still(), chapter="3  Theorem 6.1",
                formula=r"$L\,\mathbf{r}^\star=\mathbf{s},\qquad \mathbf{s}=B\mathbf{b},"
                        r"\qquad s_i=\sum_{j\in\mathcal{N}_i}\ln S_{ij}$"),
        Segment(r"$\mathbf{r}^\star$ is unique up to a constant, so "
                r"$\widetilde{\mathbf{w}}=\exp(\mathbf{r}^\star)$ is unique "
                r"up to scaling.",
                still(),
                formula=r"$\ker L=\mathrm{span}(\mathbf{1})$"),
        Segment("The residual is zero if and only if the judgements multiply "
                "to 1 around every cycle.",
                still(right="triangle", tri="data"),
                formula=r"$S_{i_1i_2}\,S_{i_2i_3}\cdots S_{i_ki_1}=1$"),
        Segment(r"This triad is inconsistent: its cycle product is 3.",
                still(right="triangle", tri="data"),
                formula=r"$2\cdot 3\cdot \frac{1}{2}=3\neq 1$"),
        Segment(r"The fit spreads the inconsistency evenly around the cycle.",
                still(right="triangle", tri="fit"),
                formula=r"$\mathbf{b}-B^\top\mathbf{r}^\star"
                        r"=\frac{\ln 3}{3}\,(1,1,1)^\top$"),
        Segment(r"With noisy data, the true utilities are recovered exactly "
                r"if and only if $B\boldsymbol{\eta}=\mathbf{0}$.",
                still(),
                formula=r"$\mathbf{b}=B^\top\mathbf{r}^{\mathrm{true}}+\boldsymbol{\eta}"
                        r",\qquad B\boldsymbol{\eta}=\mathbf{0}$"),
        Segment("Each agent talks only to the alternatives it was compared with.",
                still(k=0, update=True), chapter="4  Distributed solution",
                formula=r"$r_i(k+1)=r_i(k)+\theta\sum_{j\in\mathcal{N}_i}"
                        r"(r_j(k)-r_i(k))+\theta\,s_i$"),
        Segment(r"Stacked, it is the consensus iteration plus a constant "
                r"input $\theta\mathbf{s}$.",
                still(k=0),
                formula=r"$\mathbf{r}(k+1)=(I-\theta L)\,\mathbf{r}(k)"
                        r"+\theta\,\mathbf{s}$"),
        Segment(rf"With $\theta=1/\max_i d_i=1/{int(d.max())}$, the estimates "
                r"settle from an arbitrary start.",
                run(0, 60, right="iterate"), hold=0.15),
        Segment(rf"The error follows the envelope $\rho(\theta)^k$, "
                rf"with $\rho(\theta)={rho:.3f}$.",
                run(60, KMAX, right="iterate"),
                formula=r"$\rho(\theta)=\max\{|1-\theta\lambda_2|,"
                        r"|1-\theta\lambda_n|\}=1-\theta\lambda_2$"),
        Segment(rf"About {k_1e6} iterations shrink the error bound by a "
                r"factor $10^6$.",
                still(k=KMAX, right="iterate")),
        Segment(rf"At $\sigma={SIGMA_SHOW}$ the ranking is close to the true one: "
                rf"Kendall $\tau={X['tau_shown']:.2f}$.",
                still(k=KMAX, right="quality", tau_upto=0.0),
                chapter="5  Quality",
                formula=r"$\epsilon_{ij}=e^{\phi_{ij}},\qquad "
                        r"\phi_{ij}\sim\mathcal{N}(0,\sigma^2)$"),
        Segment(rf"Over {N_RUNS} instances per $\sigma$, recovery is exact at "
                r"$\sigma=0$ and degrades gracefully.",
                sweep(), hold=0.3),
        Segment(rf"Kendall $\tau\approx{tau[5, 0]:.2f}$ at $\sigma=0.5$ and "
                rf"$\tau\approx{tau[-1, 0]:.2f}$ at $\sigma=1$.",
                still(k=KMAX, right="quality", tau_upto=1.0)),
        Segment(rf"Noise on the edges is amplified by at most "
                rf"$1/\sqrt{{\lambda_2}}$, here with $\lambda_2={lam[1]:.3f}$.",
                still(k=KMAX, right="quality", tau_upto=1.0),
                formula=rf"$\|L^\dagger B\|_2=1/\sqrt{{\lambda_2(L)}}={cond:.2f}$"),
        Segment("On a disconnected graph the components cannot be compared: "
                "connectivity is identifiability.",
                still(k=KMAX),
                formula=r"$\dim\ker L>1\ \Rightarrow\ "
                        r"\mathrm{components\ scale\ independently}$"),
        Segment(r"Set every $S_{ij}=1$: the bias vanishes and SLLS is "
                r"plain average consensus.",
                lambda s: show(k=("c", 120 * ease(s))), chapter="6  Take-away",
                formula=r"$\mathbf{b}=\mathbf{0}\ \Rightarrow\ "
                        r"\mathbf{r}(k+1)=(I-\theta L)\,\mathbf{r}(k)$"),
        Segment("The extremes of the paper meet: consensus is sparse AHP "
                "with no data on the edges.",
                lambda s: show(k=("c", 120)),
                formula=r"$\dot{\mathbf{x}}=-L\mathbf{x}+B\mathbf{b},\qquad "
                        r"b_h=0\ \mathrm{(consensus)},\quad "
                        r"b_h=\ln S_{ij}\ \mathrm{(sparse\ AHP)}$"),
        end_segment(fr),
    ]
    render(fr, segs, out, snapshot_dir=os.path.splitext(out)[0] + "_frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v4_ahp.mp4")
