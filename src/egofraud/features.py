"""Local network indices and the 12 classifier features from Kodate et al. (2020).

The graph is a directed multigraph collapsed to a weighted DiGraph: an edge u -> v
with weight w means u sent w interactions to v (in the paper, u sold to v w times).

Every index only needs the focal node's edges and the edges among its neighbours,
which is what the paper calls "local".
"""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

FEATURES_12 = [
    "k_is_1", "s_is_1", "s_per_k",
    "sp_is_1", "kout_is_1", "sp",
    "wsp_is_1", "sout_is_1", "wsp",
    "clustering", "tri_congregation", "cycle_prob",
]
TRIANGLE_FEATURES = ["clustering", "tri_congregation", "cycle_prob"]
FEATURES_9 = [f for f in FEATURES_12 if f not in TRIANGLE_FEATURES]
DEGREE_ONE_FEATURES = ["k_is_1", "s_is_1"]


def build_graph(edges: pd.DataFrame, src: str = "src", dst: str = "dst") -> nx.DiGraph:
    """Collapse repeated (src, dst) pairs into one edge whose weight is the count."""
    counts = edges.groupby([src, dst]).size()
    g = nx.DiGraph()
    g.add_weighted_edges_from((u, v, int(w)) for (u, v), w in counts.items())
    return g


def _orientation_counts(g: nx.DiGraph, a, b, c) -> tuple[int, int]:
    """Feed-forward and cyclic triangles formed by the directed edges among a, b, c.

    Each undirected side may carry one or two directions. We count every way of
    picking one direction per side; picks that form a cycle are cyclic, the rest
    are feed-forward (paper Fig. 2: one reciprocal side gives up to 2 picks, three
    reciprocal sides give 8 picks = 6 feed-forward + 2 cyclic).
    """
    sides = [(a, b), (b, c), (c, a)]
    options = []
    for x, y in sides:
        dirs = []
        if g.has_edge(x, y):
            dirs.append((x, y))
        if g.has_edge(y, x):
            dirs.append((y, x))
        options.append(dirs)
    ff = cy = 0
    for e1 in options[0]:
        for e2 in options[1]:
            for e3 in options[2]:
                outdeg = {a: 0, b: 0, c: 0}
                for x, _ in (e1, e2, e3):
                    outdeg[x] += 1
                if all(v == 1 for v in outdeg.values()):
                    cy += 1
                else:
                    ff += 1
    return ff, cy


def node_indices(g: nx.DiGraph, u, und: nx.Graph | None = None) -> dict:
    """The eight local indices for node u (plus the raw counts they come from)."""
    und = und if und is not None else g.to_undirected(as_view=True)
    nbrs = set(und.neighbors(u)) - {u}
    k = len(nbrs)
    k_out = sum(1 for v in g.successors(u) if v != u)
    k_in = sum(1 for v in g.predecessors(u) if v != u)
    s_out = sum(d["weight"] for v, d in g[u].items() if v != u)
    s_in = sum(d["weight"] for v, _, d in g.in_edges(u, data=True) if v != u)
    s = s_in + s_out

    # Triangles: pairs of neighbours that are themselves connected (either direction).
    tris = [(a, b) for a, b in combinations(sorted(nbrs, key=str), 2) if und.has_edge(a, b)]
    n_tri = len(tris)
    clustering = n_tri / (k * (k - 1) / 2) if k >= 2 else np.nan

    if n_tri >= 2:
        shared = sum(1 for t1, t2 in combinations(tris, 2) if set(t1) & set(t2))
        congregation = shared / (n_tri * (n_tri - 1) / 2)
    else:
        congregation = np.nan

    ff = cy = 0
    for a, b in tris:
        f, c = _orientation_counts(g, u, a, b)
        ff += f
        cy += c
    cycle_prob = cy / (ff + cy) if ff + cy else np.nan

    return dict(
        k=k, k_in=k_in, k_out=k_out, s=s, s_in=s_in, s_out=s_out,
        s_per_k=s / k if k else np.nan,
        sp=k_out / (k_in + k_out) if k_in + k_out else np.nan,
        wsp=s_out / s if s else np.nan,
        clustering=clustering, n_tri=n_tri, tri_congregation=congregation,
        ff=ff, cy=cy, cycle_prob=cycle_prob,
    )


def indices_table(g: nx.DiGraph, nodes) -> pd.DataFrame:
    und = g.to_undirected(as_view=True)
    rows = [{"user": u, **node_indices(g, u, und)} for u in nodes]
    return pd.DataFrame(rows).set_index("user")


EXTRA_FEATURES = [
    "nbr_deg_mean", "nbr_deg_median", "nbr_deg1_frac",
    "age_days", "active_days", "busiest_week_frac",
]


def extra_features(g: nx.DiGraph, edges: pd.DataFrame, nodes, now=None) -> pd.DataFrame:
    """Features the paper did not use, still computable from the ego network.

    Neighbour degrees look one hop further (who you trade with: one-off accounts or
    established ones). The timing features use the paper's suggested future work:
    when the account appeared and how bursty its activity is.
    """
    und = g.to_undirected(as_view=True)
    deg = dict(und.degree())
    long = pd.concat([edges[["src", "t"]].rename(columns={"src": "u"}),
                      edges[["dst", "t"]].rename(columns={"dst": "u"})])
    now = now if now is not None else long["t"].max()
    first = long.groupby("u")["t"].min()
    last = long.groupby("u")["t"].max()
    week = long.assign(w=long["t"].dt.to_period("W"))
    busiest = week.groupby(["u", "w"]).size().groupby("u").max() / long.groupby("u").size()
    rows = []
    for u in nodes:
        nd = [deg[v] for v in und.neighbors(u) if v != u]
        rows.append(dict(
            user=u,
            nbr_deg_mean=float(np.mean(nd)) if nd else -1.0,
            nbr_deg_median=float(np.median(nd)) if nd else -1.0,
            nbr_deg1_frac=float(np.mean([d == 1 for d in nd])) if nd else -1.0,
            age_days=(now - first[u]).total_seconds() / 86400,
            active_days=(last[u] - first[u]).total_seconds() / 86400,
            busiest_week_frac=float(busiest[u]),
        ))
    return pd.DataFrame(rows).set_index("user")[EXTRA_FEATURES]


def to_features(ix: pd.DataFrame) -> pd.DataFrame:
    """The paper's 12 features. Undefined values (no triangle, k = 1, ...) become -1."""
    f = pd.DataFrame(index=ix.index)
    f["k_is_1"] = (ix.k == 1).astype(int)
    f["s_is_1"] = (ix.s == 1).astype(int)
    f["s_per_k"] = ix.s_per_k
    f["sp_is_1"] = (ix.sp == 1).astype(int)
    f["kout_is_1"] = (ix.k_out == 1).astype(int)
    f["sp"] = ix.sp
    f["wsp_is_1"] = (ix.wsp == 1).astype(int)
    f["sout_is_1"] = (ix.s_out == 1).astype(int)
    f["wsp"] = ix.wsp
    f["clustering"] = ix.clustering
    f["tri_congregation"] = ix.tri_congregation
    f["cycle_prob"] = ix.cycle_prob
    return f.fillna(-1.0)[FEATURES_12]
