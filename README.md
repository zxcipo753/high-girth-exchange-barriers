# Exchange barriers for independent sets in high-girth regular graphs

**Qian Peng and Peiwei Wu** · Version 1.0.0 · December 10, 2026

[Read the paper](paper.pdf) · [LaTeX source](paper.tex) · [Citation](CITATION.cff)

## Results

Starting from an independent set of size $m$, a direct exchange measures how many of its vertices are absent from a larger independent set. A path measures the largest temporary loss of total size along single-vertex additions and deletions. The paper constructs regular graphs of any prescribed girth in which the two costs can be calculated.

| Graph outside the planted set | Independence number | Direct improving exchange, divided by $m$ | Minimum path depth, divided by $m$ |
| --- | --- | --- | --- |
| Bipartite regular | At least $(n-m)/2$ | $1/e+o(1)$ | $1/e+o(1)$ |
| Random regular | $(2+o(1))n\log(d)/d$ | $p_*+o(1)$ | $1/e+o(1)$ |

Here $m/n=r/(d+r)$ with $r=\lceil\log d\rceil$, and $p_*=0.4639219059\ldots$ satisfies $1+\log p_*=p_*/2$. In the second construction the maximum independent replacement at a fixed deletion fraction $p$ has size $[2\max(1+\log p,0)+o(1)]m$. The order grows at fixed degree and prescribed girth before the degree grows.

For a maximum independent set in a triangle-free graph, random deletion bounds the number of outside vertices with few neighbors in the set. The paper also gives a conditional independence bound under uniform complex zero-freeness and computes the leading pressure at three fugacity regimes for random regular graphs. Unconditional improvements of the leading constant in Shearer's independence bound and in the Johansson–Molloy coloring bound remain open.

## Reproduce the finite checks

The recorded run used Python 3.13.5, NetworkX 3.6.1, and NumPy 2.4.6. In a Python 3.13 environment, run

```sh
python -m pip install networkx==3.6.1 numpy==2.4.6
python verify_exchange_barriers.py
```

The standalone program prints its results and writes [the numerical summary](verification_summary.json) beside the script after all assertions pass. Use `--output FILE` for a different destination. The program fixes the random seeds for its finite samples. Integer enumeration covers exchange witnesses, paths, deletion subsets, partial matchings, independence polynomials, and replica identities. Polynomial-root locations, activity evaluations, and asymptotic constants use floating-point arithmetic. The asymptotic theorems and the conditional criterion are proved in the manuscript.

## Build and release files

Build the self-contained TeX source with

```sh
tectonic paper.tex
```

The release PDF was built with Tectonic 0.17.0 and the environment variable
`SOURCE_DATE_EPOCH` set to `1796860800` (midnight UTC on December 10, 2026).

The release archive contains the PDF, source, verifier, JSON summary, README, citation metadata, publication metadata, and license. The separate checksum file covers each of these eight files and the archive. To check a complete release directory, run

```sh
shasum -a 256 -c SHA256SUMS.txt
```

The manuscript and its figure are licensed under CC BY 4.0. The Python code is licensed under MIT. [License terms](LICENSE)

**Corresponding author** · Qian Peng · qianpeng@student.unimelb.edu.au

**ORCID** · [Qian Peng](https://orcid.org/0009-0009-2486-2485) · [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)

**MSC 2020** · Primary 05C69. Secondary 05C80, 05C15, 05C31.
