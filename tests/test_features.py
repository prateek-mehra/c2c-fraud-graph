import math
import unittest

import networkx as nx
import pandas as pd

from egofraud.features import _orientation_counts, build_graph, node_indices, to_features, indices_table


def g_from(edges):
    return build_graph(pd.DataFrame(edges, columns=["src", "dst"]))


class TestDirectedTriangles(unittest.TestCase):
    def test_feedforward(self):
        g = g_from([(0, 1), (0, 2), (1, 2)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (1, 0))

    def test_cyclic(self):
        g = g_from([(0, 1), (1, 2), (2, 0)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (0, 1))

    def test_one_reciprocal_side_on_cycle(self):
        # paper Fig. 2c: 1 feed-forward + 1 cyclic
        g = g_from([(0, 1), (1, 2), (2, 0), (0, 2)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (1, 1))

    def test_one_reciprocal_side_no_cycle(self):
        # paper Fig. 2e-like: 2 feed-forward + 0 cyclic
        g = g_from([(0, 1), (1, 0), (0, 2), (1, 2)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (2, 0))

    def test_two_reciprocal_sides(self):
        g = g_from([(0, 1), (1, 0), (1, 2), (2, 1), (2, 0)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (3, 1))

    def test_fully_reciprocal(self):
        # paper Fig. 2g: 6 feed-forward + 2 cyclic
        g = g_from([(0, 1), (1, 0), (1, 2), (2, 1), (2, 0), (0, 2)])
        self.assertEqual(_orientation_counts(g, 0, 1, 2), (6, 2))


class TestNodeIndices(unittest.TestCase):
    def test_degree_strength_and_sell_probability(self):
        # 0 sells to 1 twice and to 2 once, buys from 3 once
        g = g_from([(0, 1), (0, 1), (0, 2), (3, 0)])
        ix = node_indices(g, 0)
        self.assertEqual((ix["k"], ix["s"], ix["k_out"], ix["k_in"]), (3, 4, 2, 1))
        self.assertAlmostEqual(ix["s_per_k"], 4 / 3)
        self.assertAlmostEqual(ix["sp"], 2 / 3)
        self.assertAlmostEqual(ix["wsp"], 3 / 4)

    def test_reciprocal_neighbour_counts_in_both_degrees(self):
        # paper: k_in + k_out != k when a neighbour is both buyer and seller
        g = g_from([(0, 1), (1, 0)])
        ix = node_indices(g, 0)
        self.assertEqual((ix["k"], ix["k_in"], ix["k_out"]), (1, 1, 1))
        self.assertAlmostEqual(ix["sp"], 0.5)

    def test_clustering_and_congregation(self):
        # two triangles around 0 that share node 1 -> congregation 1
        g = g_from([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)])
        ix = node_indices(g, 0)
        self.assertEqual(ix["n_tri"], 2)
        self.assertAlmostEqual(ix["clustering"], 2 / 3)
        self.assertAlmostEqual(ix["tri_congregation"], 1.0)

    def test_disjoint_triangles_have_zero_congregation(self):
        g = g_from([(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)])
        self.assertAlmostEqual(node_indices(g, 0)["tri_congregation"], 0.0)

    def test_undefined_values_become_minus_one(self):
        g = g_from([(0, 1)])
        f = to_features(indices_table(g, [0])).iloc[0]
        self.assertEqual(f["k_is_1"], 1)
        self.assertEqual(f["s_is_1"], 1)
        for col in ("clustering", "tri_congregation", "cycle_prob"):
            self.assertEqual(f[col], -1.0)
        self.assertFalse(any(math.isnan(v) for v in f.values))


if __name__ == "__main__":
    unittest.main()
