"""Verify Step 4 alignment, independent overlays and neighborhood diagnostics."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.manifold import trustworthiness

from quote_preclustering import fit_and_evaluate, validate_corpus
from quote_preclustering_metrics import (BASELINE, density_table, edge_metadata, fit_umap, knn_adjacency,
                                        original_rank_data, projected_neighbors, projection_quality, rank_order)


class QuotePreclusteringTest(unittest.TestCase):
    def test_alignment_preserves_step3_order_and_exclusions(self):
        index = pd.DataFrame(dict(representation_row=[0, 1, 2, 3], quote_id=[2, 4, 6, 8],
                                  canonical_quote_id=[2, 4, 6, 8]))
        valid = index.iloc[[0, 3]].reset_index(drop=True)
        excluded = index.iloc[[1, 2]].reset_index(drop=True)
        excluded["reason"] = ["Zero vector", "Low-energy LSA projection"]
        excluded["zero_representations"] = ["R04", ""]
        excluded["low_energy_representations"] = ["", "R13"]
        zeros = pd.DataFrame(dict(representation_row=[1], representation_id=["R04"]))
        low = pd.DataFrame(dict(representation_row=[2], representation_id=["R13"]))
        np.testing.assert_array_equal(validate_corpus(index, valid, excluded, zeros, low), [0, 3])
        for bad in (valid.iloc[::-1].reset_index(drop=True), index.iloc[[0, 1]].reset_index(drop=True)):
            with self.assertRaises(ValueError):
                validate_corpus(index, bad, excluded, zeros, low)

    def test_metadata_changes_leave_fit_input_and_projection_coordinates_identical(self):
        matrix = sparse.csr_matrix(np.eye(45))
        ids = np.arange(45)
        points = np.column_stack((ids, np.sin(ids)))
        ranks = rank_order(cdist(points, points), ids)
        inverse = np.zeros((45, 45), dtype=int)
        inverse[ids[:, None], ranks] = np.arange(1, 45)
        meta = SimpleNamespace(quotes=pd.DataFrame(dict(word_tokens=ids + 1)))
        linear = dict(linear_method="Truncated SVD", centered=False, solver="randomized"), None, points
        omitted = {k: np.zeros(45) for k in (5, 10, 20)}
        calls = []

        class FakeUMAP:
            def __init__(self, **options):
                self.options = options

            def fit_transform(self, features):
                calls.append((features, self.options))
                return points

        with patch.dict(sys.modules, {"umap": SimpleNamespace(UMAP=FakeUMAP)}):
            np.testing.assert_array_equal(fit_umap(matrix, BASELINE), points)
            with patch("quote_preclustering.overlay_diagnostics", side_effect=lambda _, labels, __: [labels]):
                argument = (matrix, "R03", ids, inverse, ranks[:, :20], omitted, linear, meta)
                a = fit_and_evaluate(*argument, {"testing_label": "One"})
                b = fit_and_evaluate(*argument, {"testing_label": "Two"})
        self.assertTrue(all(features is matrix for features, _ in calls))
        self.assertEqual(calls[1][1], calls[2][1])
        self.assertNotEqual(a[-1], b[-1])
        pd.testing.assert_frame_equal(a[0][-1], b[0][-1])

    def test_projected_ranks_exclude_self_with_identical_coordinates(self):
        points = np.zeros((3, 2))
        ids = np.array([4, 6, 2])
        np.testing.assert_array_equal(projected_neighbors(points, ids, k=2), [[2, 1], [2, 0], [0, 1]])

    def test_distance_conversion_includes_k15_quantiles_and_boundary_ties(self):
        similarities = (1 - np.arange(20) / 10)[None, :]
        omitted = {k: np.array([3 if k == 15 else 0]) for k in (5, 10, 15, 20)}
        row = density_table(np.array([42]), similarities, omitted).set_index("k").loc[15]
        self.assertAlmostEqual(row.kth_distance, 1.4)
        self.assertAlmostEqual(row.mean_distance, .7)
        self.assertAlmostEqual(row.distance_p90, 1.26)
        self.assertEqual(row.positive_neighbors, 10)
        self.assertEqual(row.zero_neighbors, 1)
        self.assertTrue(row.boundary_tied)

    def test_padded_dense_layout_ranks_only_valid_rows_and_omits_self_from_ties(self):
        ids = np.arange(31, 54)
        matrix = np.ones((len(ids), 1), dtype=np.float32)
        order = rank_order(-np.ones((len(ids), len(ids))), ids)
        neighbors = order[:, :20]
        rows = np.delete(np.arange(25), [3, 18])
        inverse, omitted = original_rank_data(matrix, ids, neighbors, np.ones((len(ids), 20)), (25, rows))
        np.testing.assert_array_equal(inverse.diagonal(), np.zeros(len(ids)))
        np.testing.assert_array_equal(inverse[np.arange(len(ids)), neighbors[:, -1]], 20)
        np.testing.assert_array_equal(omitted, len(ids) - 1 - 15)

    def test_mutual_edges_require_both_directions_and_positive_filter(self):
        neighbors = np.array([[1, 2], [0, 2], [1, 3], [0, 1]])
        scores = np.array([[.9, .8], [.9, 0], [0, .1], [.4, .3]])
        directed = knn_adjacency(neighbors, scores, positive_only=False)
        filtered = knn_adjacency(neighbors, scores, positive_only=True)
        mutual = directed.multiply(directed.T)
        positive_mutual = filtered.multiply(filtered.T)
        self.assertEqual(mutual.nnz, 4)
        self.assertEqual(positive_mutual.nnz, 2)
        self.assertTrue(positive_mutual[0, 1])
        self.assertFalse(mutual[0, 2])

    def test_metadata_rates_exclude_unknown_authors_and_empty_tags(self):
        meta = SimpleNamespace(authors=np.array([0, 0, -1, 1]),
                               jaccard=np.array([[1, .5, np.nan, 0], [.5, 1, np.nan, np.nan],
                                                 [np.nan] * 4, [0, np.nan, np.nan, 1]]))
        row = edge_metadata(meta, np.array([0, 0, 0, 1]), np.array([1, 2, 3, 3]))
        self.assertEqual(row["tag_evaluable_edges"], 2)
        self.assertEqual(row["author_evaluable_edges"], 3)
        self.assertAlmostEqual(row["shared_tag_rate"], .5)
        self.assertAlmostEqual(row["same_author_rate"], 1 / 3)
        self.assertAlmostEqual(row["cross_author_rate"], 2 / 3)

    def test_projection_quality_matches_sklearn_and_manual_overlap(self):
        rng = np.random.default_rng(42)
        original = rng.normal(size=(28, 4))
        points = original[:, :2]
        ids = np.arange(len(points))
        order = rank_order(cdist(original, original, metric="cosine"), ids)
        inverse = np.zeros((len(ids), len(ids)), dtype=int)
        inverse[ids[:, None], order] = np.arange(1, len(ids))
        projected = projected_neighbors(points, ids, k=5)
        result = projection_quality(order[:, :5], inverse, projected, {5: np.zeros(len(ids), dtype=bool)}, ks=(5,))[0]
        overlap = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(order[:, :5], projected)])
        self.assertAlmostEqual(result["trustworthiness"], trustworthiness(original, points, n_neighbors=5, metric="cosine"))
        self.assertAlmostEqual(result["neighbor_overlap"], overlap)


if __name__ == "__main__":
    unittest.main()
