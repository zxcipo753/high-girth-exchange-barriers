#!/usr/bin/env python3
"""Finite checks for the exchange and path-depth theorems on high-girth graphs.

Run without Python's optimization flag so that all checks are enabled.
The JSON records the computed finite examples and the numerical constants.
"""

import argparse
import collections
import itertools
import json
import math
import platform
import random
from fractions import Fraction
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def indexed(G):
    return nx.convert_node_labels_to_integers(G, ordering="sorted")


def masks(G):
    return [sum(1 << u for u in G[v]) for v in range(len(G))]


def polynomial(G):
    """Compute integer coefficients by vertex deletion on bitmasks."""
    N = masks(G)

    @cache
    def rec(s):
        if not s:
            return (1,)
        v = max(bits(s), key=lambda i: (N[i] & s).bit_count())
        t = s ^ (1 << v)
        a, b = rec(t), (0,) + rec(t & ~N[v])
        return tuple(x + y for x, y in itertools.zip_longest(a, b, fillvalue=0))

    answer = rec((1 << len(G)) - 1)
    rec.cache_clear()
    return answer


def shear(x):
    if x == 0:
        return 1.0
    if abs(x - 1) < 0.0001:
        y = x - 1
        return 0.5 - y / 6 + y * y / 12 - y**3 / 20
    return (x * math.log(x) - x + 1) / (x - 1) ** 2


def bethe(d, activity):
    lo, hi = 0.0, 1.0
    for _ in range(90):
        z = (lo + hi) / 2
        if z > activity * (1 - z) ** d:
            hi = z
        else:
            lo = z
    z = (lo + hi) / 2
    return z / (1 + z), -d / 2 * math.log1p(-z) + (1 - d / 2) * math.log1p(z)


def planted(d, r, prime, seed):
    # r rows of a finite affine plane. Distinct slopes meet at most once.
    m, b = r * prime, d * prime
    G = nx.Graph()
    for s in range(d):
        for j in range(prime):
            v = m + s * prime + j
            G.add_edges_from((v, i * prime + (s * i + j) % prime) for i in range(r))
    rng = random.Random(seed)
    B = list(range(m, m + b))
    rng.shuffle(B)
    left, right = B[: b // 2], B[b // 2 :]
    for _ in range(d - r):
        # Each matching is built edge by edge. Distance at least 4 preserves girth 5.
        done = False
        for _attempt in range(300):
            order = left[:]
            rng.shuffle(order)
            available = set(right)
            used = []
            for x in order:
                forbidden = nx.single_source_shortest_path_length(G, x, cutoff=3)
                choices = sorted(available.difference(forbidden))
                if not choices:
                    break
                y = rng.choice(choices)
                G.add_edge(x, y)
                used.append((x, y))
                available.remove(y)
            if not available:
                done = True
                break
            G.remove_edges_from(used)
        if not done:
            raise RuntimeError("matching construction failed")
    assert {v for _, v in G.degree()} == {d} and nx.girth(G) >= 5
    assert G.subgraph(left).number_of_edges() == 0
    return G, m, left


def swap_witness(G, m, limit):
    """Search deletion layers in order, returning the first strict improvement."""
    N = masks(G)
    H = (1 << m) - 1
    classes = {}
    for v in range(m, len(G)):
        classes.setdefault(N[v] & H, 0)
        classes[N[v] & H] |= 1 << v
    (r,) = {mask.bit_count() for mask in classes}
    checked = 0
    for u in range(limit + 1):
        for U in itertools.combinations(range(m), u):
            checked += 1
            elig = 0
            for R in itertools.combinations(U, r):
                elig |= classes.get(sum(1 << i for i in R), 0)
            if elig.bit_count() <= u:
                continue
            for A in itertools.combinations(bits(elig), u + 1):
                M = sum(1 << v for v in A)
                if all(not (M & N[v]) for v in A):
                    return u, U, A, checked
    return None, (), (), checked


def sample_graphs():
    return [
        ("Petersen", nx.petersen_graph()),
        ("Heawood", nx.heawood_graph()),
        ("McGee", nx.LCF_graph(24, [-12, 7, -7], 8)),
        ("R3-30", nx.random_regular_graph(3, 30, seed=35)),
        ("R3-36", nx.random_regular_graph(3, 36, seed=40)),
        ("R4-30", nx.random_regular_graph(4, 30, seed=7)),
        ("Hoffman-Singleton", nx.hoffman_singleton_graph()),
    ]


def inspect_graph(name, original):
    G = indexed(original)
    n, d = len(G), G.degree(0)
    a = polynomial(G)
    alp = len(a) - 1
    # One deterministic maximum, found independently by maximum clique.
    C = nx.complement(G)
    maximum_set = sorted(nx.max_weight_clique(C, weight=None)[0])
    assert len(maximum_set) == alp
    B = sorted(set(G) - set(maximum_set))
    blockers = {v: set(G[v]) & set(maximum_set) for v in B}
    single = collections.Counter(
        next(iter(t)) for t in blockers.values() if len(t) == 1
    )
    gap = [-h for h in range(1, 4)]
    for h in range(1, 4):
        for U in itertools.combinations(maximum_set, h):
            E = [v for v in B if blockers[v].issubset(U)]
            new = nx.max_weight_clique(C.subgraph(E), weight=None)[1] if E else 0
            gap[h - 1] = max(gap[h - 1], new - h)
    vals = []
    for activity in [1, d, d * d]:
        Z = sum(c * activity**k for k, c in enumerate(a))
        mu = sum(k * c * activity**k for k, c in enumerate(a)) / (n * Z)
        vals.append((round(math.log(Z) / n, 6), round(mu, 6)))
    tf = nx.girth(G) >= 4
    largest_ratio = 0.0
    if tf:
        assert max(single.values(), default=0) <= 1
        for t in range(1, d + 1):
            T = [v for v in B if len(blockers[v]) <= t]
            if not T:
                continue
            D = 2 * G.subgraph(T).number_of_edges() / len(T)
            for p in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
                ratio = len(T) * p ** (t - 1) * shear(D * p**t) / alp
                largest_ratio = max(largest_ratio, ratio)
                assert ratio <= 1 + 1e-10
    assert max(gap) <= 0
    print(
        name,
        n,
        d,
        nx.girth(G),
        alp,
        a[-1],
        sum(a),
        vals,
        "unique-neighbor classes",
        sum(single.values()),
        max(single.values(), default=0),
        "swap",
        gap,
        "tail ratio",
        round(largest_ratio, 4),
    )
    return dict(
        coefficients=a,
        activities=[1, d, d * d],
        pressure=[point[0] for point in vals],
        occupation=[point[1] for point in vals],
        maximum_exchange_gains=gap,
        largest_deletion_ratio=round(largest_ratio, 6) if tf else None,
    )


def cover_check(name, G):
    G = indexed(G)
    c = polynomial(indexed(nx.tensor_product(G, nx.path_graph(2))))
    a = polynomial(G)
    square = [0] * (2 * len(a) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(a):
            square[i + j] += x * y
    delta = [x - y for x, y in itertools.zip_longest(c, square, fillvalue=0)]
    first = next(((i, v) for i, v in enumerate(delta) if v), None)
    assert min(delta) >= 0
    assert (first is None) == nx.is_bipartite(G)
    if first:
        h, v = first
        assert h % 2 == 1
        cycles = sum(1 for C in nx.simple_cycles(G, length_bound=h) if len(C) == h)
        assert v == 2 * cycles
    print("double", name, "alphas", 2 * len(a) - 2, len(c) - 1, "first", first)
    return dict(
        disjoint_alpha=2 * (len(a) - 1),
        cover_alpha=len(c) - 1,
        first_coefficient_difference=first,
    )


def colored_obstruction(q, length):
    G = nx.Graph()
    G.add_edges_from((q, i) for i in range(q))
    color = dict(enumerate(range(q)))
    for i, j in itertools.combinations(range(q), 2):
        path = [i]
        for t in range(1, length):
            v = len(G)
            G.add_edge(path[-1], v)
            path.append(v)
            color[v] = j if t % 2 else i
        G.add_edge(path[-1], j)
    H = G.subgraph(color)
    for i, j in itertools.combinations(range(q), 2):
        C = H.subgraph([v for v in color if color[v] in (i, j)])
        assert nx.shortest_path_length(C, i, j) == length
    # Terminals all receive 0, center 1, path interiors alternate 1 and 2.
    other = {q: 1, **{i: 0 for i in range(q)}}
    for i, j in itertools.combinations(range(q), 2):
        C = H.subgraph([v for v in color if color[v] in (i, j)])
        P = nx.shortest_path(C, i, j)
        for t, v in enumerate(P[1:-1]):
            other[v] = 1 + t % 2
    assert all(color[x] != color[y] for x, y in H.edges)
    assert nx.girth(G) == length + 2
    assert H.number_of_edges() == math.comb(q, 2) * length
    assert all(other[x] != other[y] for x, y in G.edges)
    print(
        "Kempe",
        q,
        length,
        len(G),
        G.number_of_edges(),
        nx.girth(G),
        len(set(other.values())),
    )
    return dict(
        terminals=q,
        path_length=length,
        order=len(G),
        girth=nx.girth(G),
        full_coloring_size=len(set(other.values())),
    )


def residual_sample(d, m, seed):
    # r=2. Subdivide a random d-regular simple graph, then add an independent
    # (d-2)-regular random graph on its edge-vertices. Reject short cycles.
    rng = random.Random(seed)
    for tries in range(1, 20000):
        H = nx.random_regular_graph(d, m, seed=rng)
        B = list(range(m, m + d * m // 2))
        G = nx.Graph()
        for v, (x, y) in zip(B, sorted(tuple(sorted(e)) for e in H.edges)):
            G.add_edges_from([(v, x), (v, y)])
        K = nx.random_regular_graph(d - 2, len(B), seed=rng)
        G.add_edges_from((B[x], B[y]) for x, y in K.edges)
        if nx.girth(G) >= 5:
            assert {k for _, k in G.degree} == {d}
            return indexed(G), tries
    raise RuntimeError("no accepted sample")


def high_degree_cover(d, r, P):
    # Vertex = (side, base index, x, y). Positions 0,...,r-1 are planted.
    def neighbor(v, t):
        side, k, x, y = v
        if k < r:
            h = r + (k + t) % d
        else:
            j = (k - r - t) % d
            h = j if j < r else k
        sign = 1 - 2 * side
        return (1 - side, h, (x + sign * t) % P, (y + sign * t * t) % P)

    for side in [0, 1]:
        for k in range(d + r):
            root = (side, k, 0, 0)
            layer = [neighbor(root, t) for t in range(d)]
            assert len(set(layer)) == d
            assert all(neighbor(v, t) == root for t, v in enumerate(layer))
            assert sum(v[1] < r for v in layer) == (0 if k < r else r)
            layer2 = {
                neighbor(v, j) for i, v in enumerate(layer) for j in range(d) if i != j
            }
            assert len(layer2) == d * (d - 1) and root not in layer2
    n = 2 * (d + r) * P * P
    print(
        "field cover",
        d,
        r,
        n,
        2 * r * P * P,
        "ratio",
        round(r * d / ((d + r) * math.log(d)), 6),
        "swap lower",
        r * (r - 1) + 2,
    )
    return dict(
        degree=d,
        blockers=r,
        order=n,
        plant=2 * r * P * P,
        girth_lower_bound=6,
        direct_radius_lower_bound=r * (r - 1) + 2,
    )


def replica_and_cut(name, G):
    G = indexed(G)
    n, d = len(G), G.degree(0)
    a = polynomial(G)
    alpha = len(a) - 1
    family = [
        sum(1 << v for v in S)
        for S in nx.find_cliques(nx.complement(G))
        if len(S) == alpha
    ]
    assert len(family) == a[-1]
    hist = collections.Counter((i & j).bit_count() for i in family for j in family)
    roots = np.polynomial.polynomial.polyroots(a)
    nearest = min(abs(z - min(d * d, max(0.0, z.real))) for z in roots)
    # Greedy cut, sufficient for testing the implication from a witnessed cut.
    U, V = map(set, nx.algorithms.approximation.one_exchange(G, seed=29)[1])
    beta = nx.cut_size(G, U, V) / G.number_of_edges()
    cut_lb = 0.5 * n * shear(d * (1 - beta))
    if nx.girth(G) > 3:
        assert cut_lb <= alpha + 1e-8
    print(
        "replicas",
        name,
        "overlaps",
        dict(sorted(hist.items())),
        "zero distance",
        round(nearest, 6),
        "cut",
        round(beta, 6),
        "bound",
        round(cut_lb, 6),
    )
    return dict(
        ordered_maximum_set_overlaps=dict(sorted(hist.items())),
        numerical_zero_distance=round(float(nearest), 6),
        fraction_of_edges_crossing=round(beta, 6),
        cut_lower_bound=round(cut_lb, 6) if nx.girth(G) > 3 else None,
    )


def coloring(G, q):
    neighbors = {v: set(G[v]) for v in G}
    assigned = {}

    def search():
        if len(assigned) == len(G):
            return dict(assigned)
        open_v = [v for v in neighbors if v not in assigned]
        blocked = {
            v: {assigned[w] for w in neighbors[v] if w in assigned} for v in open_v
        }
        v = max(open_v, key=lambda w: (len(blocked[w]), len(neighbors[w]), -w))
        for c in range(min(q, max(assigned.values(), default=-1) + 2)):
            if c not in blocked[v]:
                assigned[v] = c
                out = search()
                if out is not None:
                    return out
                del assigned[v]
        return None

    return search()


def critical():
    G = indexed(nx.hoffman_singleton_graph())
    for v in sorted(G):
        H = G.copy()
        H.remove_node(v)
        if coloring(H, 3) is None:
            G = H
    assert coloring(G, 3) is None
    lengths = []
    for v in G:
        H = G.subgraph(set(G) - {v})
        col = coloring(H, 3)
        assert col is not None and set(col[w] for w in G[v]) == {0, 1, 2}
        for i, j in itertools.combinations(range(3), 2):
            K = H.subgraph([w for w in H if col[w] in (i, j)])
            sources = [w for w in G[v] if col[w] == i]
            targets = [w for w in G[v] if col[w] == j]
            ds = nx.multi_source_dijkstra_path_length(K, sources, weight=None)
            lengths.append(min(ds[w] for w in targets if w in ds))
    h = nx.girth(G)
    assert min(lengths) >= h - 2
    print(
        "critical",
        len(G),
        G.number_of_edges(),
        h,
        max(dict(G.degree()).values()),
        collections.Counter(lengths),
    )
    return dict(
        order=len(G),
        edges=G.number_of_edges(),
        girth=h,
        maximum_degree=max(dict(G.degree()).values()),
        kempe_lengths=dict(sorted(collections.Counter(lengths).items())),
    )


def tree_and_rates():
    for d in [3, 7]:
        for lam in [1, d, d * d]:
            rho, phi = bethe(d, lam)
            print("tree", d, lam, round(rho, 6), round(phi, 6))
    for d in [1000, 10**6, 10**12, 10**30]:
        r = math.ceil(math.log(d))
        values = [
            d / r * p ** (r - 1) * shear((d - r) * p**r)
            for p in [0.25, 0.4, 0.5, 0.75, 0.9, 1.0]
        ]
        print("deletion", d, [round(v, 4) for v in values])


def reconfiguration(G, m, upper):
    """Find the least loss allowing a larger set, by breadth-first search."""
    N = masks(G)
    full, initial = (1 << len(G)) - 1, (1 << m) - 1
    for loss in range(upper + 1):
        seen, queue = {initial}, collections.deque([initial])
        while queue:
            s = queue.popleft()
            if s.bit_count() > m:
                return loss
            free = full ^ s
            for v in bits(s):
                free &= ~N[v]
            flips = free | (s if s.bit_count() > m - loss else 0)
            for v in bits(flips):
                new = s ^ (1 << v)
                if new not in seen:
                    seen.add(new)
                    queue.append(new)
    return None


def components(G):
    G = indexed(G)
    n = len(G)
    N = masks(G)
    family = [0]
    for i in range(n):
        family += [s | (1 << i) for s in family if not s & N[i]]
    z = len(family)
    one = two = single = 0
    for a in family:
        for b in family:
            rest = a ^ b
            while rest:
                c = front = rest & -rest
                while front:
                    nxt = 0
                    for v in bits(front):
                        nxt |= N[v]
                    front = nxt & rest & ~c
                    c |= front
                rest &= ~c
                diff = abs((c & a).bit_count() - (c & b).bit_count())
                one += diff
                two += diff * diff
                single += c.bit_count() == 1
    sizes = [a.bit_count() for a in family]
    frequencies = [sum((a >> i) & 1 for a in family) for i in range(n)]
    assert two == 2 * (z * sum(k * k for k in sizes) - sum(sizes) ** 2)
    assert single == 2 * sum(v * v for v in frequencies)
    assert 2 * z * sum(sizes) + one <= 2 * z * z * max(sizes)
    print(
        "component sums",
        n,
        z,
        one,
        two,
        single,
        "rounded mean",
        (2 * z * sum(sizes) + one) / (2 * z * z),
    )
    return dict(
        ordered_pairs=z * z,
        imbalance_sum=one,
        squared_imbalance_sum=two,
        singleton_sum=single,
    )


def atlas():
    """Check every maximum set in the nonempty triangle-free graph atlas."""
    graphs = maxima = subsets = 0
    for original in nx.graph_atlas_g():
        if not len(original) or any(nx.triangles(original).values()):
            continue
        G = indexed(original)
        graphs += 1
        n = len(G)
        N = masks(G)
        alpha = [0] * (1 << n)
        for s in range(1, 1 << n):
            v = (s & -s).bit_length() - 1
            t = s ^ (1 << v)
            alpha[s] = max(alpha[t], 1 + alpha[t & ~N[v]])
        for maximum_mask in range(1 << n):
            m = maximum_mask.bit_count()
            if m != alpha[-1] or alpha[maximum_mask] != m:
                continue
            maxima += 1
            B = ((1 << n) - 1) ^ maximum_mask
            R = {v: N[v] & maximum_mask for v in bits(B)}
            edges = [(v, w) for v, w in G.edges if v in R and w in R]
            assert all(not R[v] & R[w] for v, w in edges)
            tot_v = tot_e = 0
            U = maximum_mask
            while True:
                subsets += 1
                S = sum(1 << v for v in R if not R[v] & ~U)
                assert alpha[S] <= U.bit_count()
                tot_v += S.bit_count()
                tot_e += sum(
                    bool(S & (1 << v)) and bool(S & (1 << w)) for v, w in edges
                )
                if not U:
                    break
                U = (U - 1) & maximum_mask
            assert tot_v == sum(1 << (m - R[v].bit_count()) for v in R)
            assert tot_e == sum(
                1 << (m - R[v].bit_count() - R[w].bit_count()) for v, w in edges
            )
    print("small triangle-free graphs, maxima, deletion sets", graphs, maxima, subsets)
    assert (graphs, maxima, subsets) == (172, 382, 6046)
    return dict(graphs=graphs, maximum_sets=maxima, deletion_sets=subsets)


def pairings(stubs):
    """Enumerate perfect matchings of distinct labeled stubs exactly once."""
    if not stubs:
        yield ()
        return
    for i in range(1, len(stubs)):
        for rest in pairings(stubs[1:i] + stubs[i + 1 :]):
            yield ((stubs[0], stubs[i]),) + rest


def pairing_check():
    d, n = 2, 6
    counts = [0] * (n // 2 + 1)
    trials = 0
    for P in pairings(tuple(range(n * d))):
        trials += 1
        E = [(1 << (s // d)) | (1 << (t // d)) for s, t in P]
        for S in range(1 << n):
            if not any((S & e) == e for e in E):
                counts[S.bit_count()] += 1
    f = math.factorial
    for k, c in enumerate(counts):
        formula = Fraction(
            math.comb(n, k) * f(d * (n - k)) * f(d * n // 2) * 2 ** (d * k),
            f(d * (n - 2 * k) // 2) * f(d * n),
        )
        assert formula == Fraction(c, trials)
    print("pairing first moment", trials, counts)
    assert trials == 10395
    return dict(pairings=trials, totals_by_size=counts)


def finite_layers():
    results = {}
    for m in [12, 16]:
        G, _ = residual_sample(3, m, 73)
        C = nx.complement(G)
        plant = set(range(m))
        blockers = {v: frozenset(G[v]) & plant for v in set(G) - plant}
        profile = {}
        for u in [4, 5, 6, 8] if m == 12 else [6, 7, 8, 10]:
            maximum = 0
            for U in itertools.combinations(plant, u):
                S = [v for v, R in blockers.items() if R.issubset(U)]
                alpha = nx.max_weight_clique(C.subgraph(S), weight=None)[1] if S else 0
                maximum = max(maximum, alpha)
            print("deletion layer", m, u, maximum)
            profile[u] = maximum
        loss = reconfiguration(G, m, 3)
        assert loss == 2
        print("random matching path loss", m, loss)
        expected = {4: 4, 5: 5, 6: 7, 8: 9} if m == 12 else {6: 6, 7: 8, 8: 9, 10: 11}
        assert profile == expected
        results[m] = dict(replacement_profile=profile, path_depth=loss)
    return results


def partial_matchings():
    hist = collections.defaultdict(collections.Counter)
    for pairs in pairings(tuple(range(12))):
        internal = tuple((s, t) for s, t in pairs if s < 6 and t < 6)
        hist[len(internal)][internal] += 1
    for k, counts in sorted(hist.items()):
        assert len(set(counts.values())) == 1
        print(
            "internal pairs, distinct patterns, completions",
            k,
            len(counts),
            next(iter(counts.values())),
        )
    return {
        k: dict(
            patterns=len(counts), completions_per_pattern=next(iter(counts.values()))
        )
        for k, counts in sorted(hist.items())
    }


def configuration_layers():
    # Unconditioned pairing control. Build the actual stub pairings, then
    # materialize only the candidate subgraphs needed for the three cuts.
    d, r, m = 127, 5, 1000
    b, D = d * m // r, d - r
    rng = np.random.default_rng(281)
    incidence = np.repeat(np.arange(m, dtype=np.int32), d)
    rng.shuffle(incidence)
    last = incidence.reshape(b, r).max(axis=1)
    paired = np.repeat(np.arange(b, dtype=np.int32), D)
    rng.shuffle(paired)
    x, y = paired[::2], paired[1::2]
    observations = []
    for p in [0.40, 0.465, 0.55]:
        ok = last < math.floor(p * m)
        Q = nx.Graph()
        Q.add_nodes_from(np.flatnonzero(ok).tolist())
        edges = ok[x] & ok[y]
        Q.add_edges_from(zip(x[edges].tolist(), y[edges].tolist()))
        loops = {a for a, _ in nx.selfloop_edges(Q)}
        H = Q.subgraph(set(Q) - loops)
        # Repeated greedy sets provide only lower bounds on alpha here.
        best = set()
        rng_order = random.Random(281)
        for _ in range(20):
            order = sorted(H)
            rng_order.shuffle(order)
            selected = set()
            for v in order:
                if selected.isdisjoint(H[v]):
                    selected.add(v)
            assert all(v not in loops and selected.isdisjoint(Q[v]) for v in selected)
            if len(selected) > len(best):
                best = selected
        print(
            "unconditioned profile", p, len(Q), int(edges.sum()), len(loops), len(best)
        )
        observations.append(
            dict(
                fraction=p,
                eligible=len(Q),
                internal_pairs=int(edges.sum()),
                loop_vertices=len(loops),
                greedy_lower_bound=len(best),
            )
        )
    return dict(degree=d, blockers=r, plant=m, outside=b, seed=281, layers=observations)


def cycle_product_counts():
    expected = [(81, 200), (3561, 16260), (113541, 746850)]
    for m in [1, 2, 3]:
        G = indexed(
            nx.cartesian_product(nx.cycle_graph(5), nx.complete_bipartite_graph(m, m))
        )
        a = polynomial(G)
        total = sum(a)
        size_sum = sum(k * c for k, c in enumerate(a))
        assert (total, size_sum) == expected[m - 1]
        print("C5 product", m, len(a) - 1, total, size_sum)


def parameters():
    lo, hi = 0.25, 0.75
    for _ in range(80):
        p = (lo + hi) / 2
        if 1 + math.log(p) > p / 2:
            hi = p
        else:
            lo = p
    threshold = (lo + hi) / 2
    assert abs(1 + math.log(threshold) - threshold / 2) < 1e-14
    print("exchange threshold", threshold)
    margins = []
    for eps in [0.1, 0.03, 0.01]:
        start = math.exp(-1) + eps / 2
        margin = 1 + math.log(start)
        eta = min(0.02, margin / 8)
        steps = math.ceil((1 - start) / (margin / 4))
        h = (1 - start) / steps
        rates = [
            2 * ((1 + math.log(start + j * h)) / (1 + eta) - j * h)
            for j in range(steps)
        ]
        final = 2 / (1 + eta) - (1 - start)
        assert min(rates) > h and final > 1
        print(
            "path tolerance, steps, step, least available, final upper target",
            eps,
            steps,
            h,
            min(rates),
            final,
        )
        margins.append(
            dict(
                tolerance=eps,
                steps=steps,
                step_size=h,
                minimum_capacity=min(rates),
                final_capacity=final,
            )
        )
    return dict(
        direct_threshold=threshold,
        path_threshold=math.exp(-1),
        quarter_log_tail_bound=4 * math.exp(-3),
        path_parameters=margins,
    )


def finite_colors():
    for name, G in sample_graphs():
        G = indexed(G)
        d = G.degree(0)
        q = math.floor(0.9 * d / math.log(d))
        c = coloring(G, q)
        if c is not None:
            assert all(c[x] != c[y] for x, y in G.edges)
        print("target colors", name, q, c is not None)
    G, m, left = planted(8, 3, 31, 17)
    L = set(left)
    c = {v: 0 if v < m else 1 if v in L else 2 for v in G}
    assert all(c[x] != c[y] for x, y in G.edges)
    print("target colors", len(G), 3, True)


def restriction_counts():
    cases = [(nx.petersen_graph(), 4, 7), (nx.heawood_graph(), 6, 9)]
    results = []
    for graph, k, t in cases:
        neighbors = masks(graph)
        n = len(graph)
        family = []
        for vertices in itertools.combinations(range(n), k):
            chosen = sum(1 << v for v in vertices)
            if all(not (neighbors[v] & chosen) for v in vertices):
                family.append(chosen)
        successes = total = 0
        for vertices in itertools.combinations(range(n), t):
            chosen = sum(1 << v for v in vertices)
            count = sum(not (independent & ~chosen) for independent in family)
            successes += count > 0
            total += count
        assert total == len(family) * math.comb(n - k, t - k)
        print("uniform restriction", n, k, t, successes, math.comb(n, t), total)
        results.append(
            dict(
                order=n,
                independent_size=k,
                restriction_size=t,
                successful_subsets=successes,
                subsets=math.comb(n, t),
                inclusions=total,
            )
        )
    return results


def run_checks():
    result = {
        "environment": {
            "python": platform.python_version(),
            "networkx": nx.__version__,
            "numpy": np.__version__,
        }
    }
    bipartite_examples = []
    for args in [(4, 2, 7, 17), (6, 2, 17, 17), (8, 3, 31, 17)]:
        G, m, left = planted(*args)
        limit = 6 if m <= 34 else 3
        witness = swap_witness(G, m, limit)
        radius, removed, added, examined = witness
        assert radius == {4: 5, 6: 5, 8: None}[args[0]]
        print("plant", args, len(G), m, len(left), nx.girth(G), witness, flush=True)
        bipartite_examples.append(
            dict(
                degree=args[0],
                blockers=args[1],
                order=len(G),
                plant=m,
                independent_side=len(left),
                girth=nx.girth(G),
                direct_radius=radius,
                search_limit=limit,
                examined=examined,
                removed=removed,
                added=added,
            )
        )
    result["bipartite_residual"] = bipartite_examples
    samples = sample_graphs()
    result["sample_graphs"] = {name: inspect_graph(name, G) for name, G in samples}
    result["double_covers"] = {name: cover_check(name, G) for name, G in samples[:3]}
    result["locked_colorings"] = [
        colored_obstruction(q, length) for q, length in [(3, 3), (4, 5), (6, 7)]
    ]
    residual_examples = {}
    for d, m in [(3, 12), (3, 16)]:
        G, tries = residual_sample(d, m, 73)
        sol = nx.max_weight_clique(nx.complement(G), weight=None)[0]
        witness = swap_witness(G, m, 8)
        assert (len(sol), witness[0]) == {12: (13, 6), 16: (17, 7)}[m]
        residual_examples[m] = dict(
            degree=d,
            order=len(G),
            plant=m,
            girth=nx.girth(G),
            alpha=len(sol),
            direct_radius=witness[0],
            removed=witness[1],
            added=witness[2],
            examined=witness[3],
            sampling_attempt=tries,
        )
        print(
            "random residual",
            d,
            m,
            len(G),
            tries,
            nx.girth(G),
            len(sol),
            witness,
            flush=True,
        )
    result["regular_residual"] = residual_examples
    result["field_covers"] = [
        high_degree_cover(d, math.ceil(math.log(d)), d) for d in (31, 127)
    ]
    result["overlaps_roots_and_cuts"] = {
        name: replica_and_cut(name, G) for name, G in samples
    }
    result["critical_graph"] = critical()
    tree_and_rates()
    result["replica_components"] = {name: components(G) for name, G in samples[:2]}
    for row, args in zip(bipartite_examples, [(4, 2, 7, 17), (6, 2, 17, 17)]):
        G, m, _ = planted(*args)
        loss = reconfiguration(G, m, 2)
        assert loss == 2
        row["path_depth"] = loss
        print("path loss", args, loss)
    for name, G in samples:
        G = indexed(G)
        n, d = len(G), G.degree(0)
        k = math.ceil(1.05 * n * math.log(d) / d)
        a = result["sample_graphs"][name]["coefficients"]
        print("fixed size", name, k, a[k] if k < len(a) else 0)
    for n in [7, 15, 31, 63]:
        lam = 4
        z = math.sqrt(1 + 4 * lam)
        a, b = (1 + z) / 2, (1 - z) / 2
        rho = lam / z * (a ** (n - 1) - b ** (n - 1)) / (a**n + b**n)
        print("cycle", n, rho, bethe(2, lam)[0])
    result["triangle_free_atlas"] = atlas()
    result["configuration_first_moment"] = pairing_check()
    for m, values in finite_layers().items():
        residual_examples[m].update(values)
    result["internal_pairings"] = partial_matchings()
    result["unconditioned_pairing"] = configuration_layers()
    cycle_product_counts()
    result["numerical_constants"] = parameters()
    finite_colors()
    result["uniform_restrictions"] = restriction_counts()
    result["status"] = "passed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("verification_summary.json"),
        help="destination for the JSON summary",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O or -OO to enable the verification assertions")
    summary = run_checks()
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "summary.json"
        staged.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staged.replace(args.output)
    print("All finite checks passed.")
