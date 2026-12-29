# The Graph Laplacian at Work

Companion repository of the tutorial paper

> G. Oliva, *The Graph Laplacian at Work: One Least-Squares Problem Behind
> Consensus, Graph Drawing, Clustering and Decision Making*, SICE Journal of
> Control, Measurement, and System Integration, accepted, to appear.

by [Gabriele Oliva](https://coseritylab.it) (Università Campus Bio-Medico di
Roma, [coseritylab.it](https://coseritylab.it)).

It contains the code that generates every number and every figure of the
paper, one Jupyter notebook per section, a set of exercises, and six short
silent videos that walk through the theory. It is self-contained: nothing
outside this folder is needed.

> **If this repository is useful to you** — in a course, a thesis or a paper —
> please cite the paper (see [How to cite](#how-to-cite)). It is the simplest
> way to say thanks, and it keeps the material alive.

## The idea in one line

Four applications of the graph Laplacian that are usually presented in
isolation — distributed average consensus, Laplacian graph drawing, spectral
clustering, and ranking from sparse pairwise comparisons — are governed by a
single least-squares problem

```
minimize  || Bᵀ x − b ||²_W       over x ∈ Rⁿ,      normal equations  L x = B W b
```

where `B` is the incidence matrix of the graph, the unknown `x` is associated
with the nodes, and the data `b` with the edges. With an affine constraint (none,
or anchored nodes), consensus, Tutte's drawing and sparse AHP share the whole
problem and the same distributed iteration; with a normalization, Hall's
layout and spectral clustering share its quadratic form and become eigenvalue
problems.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-notebooks.txt
jupyter lab notebooks/
```

Open `00_one_problem.ipynb` and run the cells from top to bottom
(Shift+Enter). In VS Code, open this folder, open a notebook, and select the
`.venv` interpreter as the kernel.

## Notebooks

One per section of the paper, to be read alongside it. They import the
functions in `code/`, so they must be run from inside this repository.

| notebook | paper | what it does |
|---|---|---|
| `00_one_problem` | Sec. 2 | Example 2.4 by hand; one solver for consensus, Tutte, sparse AHP and formation control |
| `01_consensus` | Sec. 3 | continuous and discrete consensus on a sensor network; step size and spectral ratio |
| `02_drawing` | Sec. 4 | Hall, degree-normalized and Tutte layouts of a Delaunay mesh; how many leaders |
| `03_clustering` | Sec. 5 | spectral clustering of the haemoglobin contact network; eigengap |
| `04_sparse_ahp` | Sec. 6 | sparse logarithmic least squares, centralized and distributed |

## Exercises

`exercises/exercises.pdf`: ten exercises, from proofs to small numerical
experiments, keyed to the sections of the paper. Exercises marked **[code]**
build on the notebooks. Solutions are available to instructors from the
author.

## Videos

Six silent explainers (1280×720, 2–4 minutes each, captions and formulas on
screen): an introduction to the notation, one for the common problem and one
per application. Each follows
the paper step by step, with the same graphs and the same numbers.

| video | paper | what it shows |
|---|---|---|
| `v00_graphs.mp4` | Sec. 2.1 | graphs, adjacency, degree, Laplacian, principal submatrices, incidence, the quadratic form, the spectrum in brief |
| `v0_one_problem.mp4` | Sec. 2, 7 | edge differences, the master problem, the local flow, Table 2 filling up, λ₂ everywhere |
| `v1_consensus.mp4` | Sec. 3 | conservation of the sum, eigenmodes dying out, the rate e^(−λ₂t) |
| `v2_drawing.mp4` | Sec. 4 | collapse without constraints, Tutte's anchored layout, Hall's eigenvector layout |
| `v3_clustering.mp4` | Sec. 5 | normalized cut, its relaxation, spectral embedding, eigengap, haemoglobin chains |
| `v4_ahp.mp4` | Sec. 6 | ratios to differences, Theorem 6.1, the distributed iteration, Kendall τ |

They are generated from the scripts in `videos/` with `make videos` (needs
`matplotlib` and `ffmpeg`).

## The four examples

| Section | graph | n | m | λ₂(L) | why this one |
|---|---|---|---|---|---|
| 3 · consensus | random geometric | 50 | 160 | 0.181 | the standard sensor-network model |
| 4 · graph drawing | Delaunay triangulation | 30 | 77 | 0.651 | planar **and** 3-connected: Tutte's hypotheses hold |
| 5 · clustering | haemoglobin contacts (PDB 2HHB) | 574 | 2251 | 0.098 | an external four-chain reference partition is available |
| 6 · sparse AHP | Watts–Strogatz small world | 40 | 80 | 0.522 | a sparse elicitation pattern |

* On the **Delaunay** mesh the anchored (Tutte) embedding is provably
  crossing-free, and the code asserts that it is — while Hall's layout of the
  *same planar graph* has four crossings: minimizing an energy promises
  nothing about planarity.
* On **haemoglobin** the eigengap heuristic returns k\* = 4 within the
  prespecified coarse-partition range 2 ≤ k ≤ 9 (with a narrow margin: see
  Section 5.4 of the paper), and the resulting clusters agree with the four
  chains on 546 of 574 residues (95.1 %). The algorithm is given a list of 2251
  contacts and recovers the four-chain partition.

## What is in here

```
.
├── code/                    one Python script per figure of the paper
│   ├── common.py            the four graphs, Laplacian, incidence, IO helpers
│   ├── fetch_hemoglobin.py  rebuilds the contact network from RCSB (rarely needed)
│   ├── fig1_examples.py     the four examples and their spectra
│   ├── fig2_consensus.py    continuous-time average consensus
│   ├── fig3_drawing.py      Hall, degree-normalized Hall, anchored (Tutte)
│   ├── fig4_clustering.py   normalized cut, eigengap, k-means
│   ├── fig5_ahp.py          sparse AHP via Sparse Logarithmic Least Squares
│   └── run_all.py           regenerates every CSV and results.json
├── assets/                  the haemoglobin contact network (derived from PDB 2HHB)
├── data/                    generated CSV files + results.json
├── figures/                 TikZ/pgfplots sources of the paper's figures
│   ├── pgfstyles.tex        shared styles and colour palette
│   └── figures.tex          standalone driver: draws all five figures from data/
├── notebooks/               one notebook per section
├── videos/                  the six explainer videos and the scripts that render them
└── exercises/               exercises.tex and exercises.pdf
```

No figure of the paper is a bitmap and none is produced by Python: the
scripts only write CSV files, and every figure is drawn by pgfplots from
those files when the paper is compiled. `data/results.json` collects every
number quoted in the paper — algebraic connectivities, step sizes,
normalized cuts, chain agreements, Kendall correlations — so the manuscript
can be checked against the code.

Three of the four graphs are generated from a fixed seed. The fourth, the
haemoglobin contact network, is committed under `assets/` as a derived edge
list; `code/fetch_hemoglobin.py` rebuilds it from the deposited structure, so
nothing here needs a network connection.

## Make targets

```bash
make data        # regenerate data/*.csv and data/results.json
make figures     # draw the five figures of the paper from data/ (needs LaTeX)
make exercises   # rebuild exercises/exercises.pdf (needs LaTeX)
make notebooks   # run every notebook headless, as a test (needs Jupyter)
make videos      # render the six explainer videos (needs matplotlib and ffmpeg)
```

The only dependencies of `code/` are `numpy`, `scipy` and `networkx`
(`requirements.txt`); the notebooks also need `matplotlib` and Jupyter
(`requirements-notebooks.txt`). The committed `data/` was generated and
reproduced byte for byte with Python 3.14.2, NumPy 2.4.1, SciPy 1.18.0 and
NetworkX 3.6.1; other BLAS/LAPACK builds may change the last digits of some
floating-point values (about 1e-15 relative), never the figures.

## How to cite

If you use the code, the notebooks, the exercises or the videos, please cite:

```bibtex
@article{oliva_laplacian_at_work,
  author  = {Gabriele Oliva},
  title   = {The Graph Laplacian at Work: One Least-Squares Problem Behind
             Consensus, Graph Drawing, Clustering and Decision Making},
  journal = {SICE Journal of Control, Measurement, and System Integration},
  note    = {Accepted, to appear},
  year    = {2027}
}
```

GitHub's **Cite this repository** button (from `CITATION.cff`) gives the same
reference in APA and BibTeX.

## License

Code, notebooks, figure sources and exercises are released under the MIT
license (see `LICENSE`). The structure 2HHB (Fermi, Perutz, Shaanan and Fourme,
J. Mol. Biol. 175, 159-174, 1984) is from the RCSB Protein Data Bank.
