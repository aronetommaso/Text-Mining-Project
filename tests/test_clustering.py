"""Test canonical IDs, geometry, fitting, profiles and resumable experiment outputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import jensenshannon

from author_representations import make_authors, pool_vectors, thematic_profiles
from clustering_comparison import agreement, draw_author_quotes
from clustering_experiments import Sweep, assignment, specification
from clustering_interpretation import shuffled_partition
from clustering_models import distance_spaces, evaluate, hierarchy, hierarchy_cuts, spherical_kmeans


class ClusteringTest(unittest.TestCase):
    def test_cohorts_are_nested_and_exclude_missing_author(self):
        keys = ["b"] * 10 + ["a"] * 5 + [None]
        metadata = SimpleNamespace(quotes=pd.DataFrame(dict(screened_author_key=keys, screened_author=keys)))
        ids = np.arange(100, 116)
        authors = make_authors(metadata, ids)
        np.testing.assert_array_equal(authors.ids, ["a", "b"])
        np.testing.assert_array_equal(authors.supports(5), [True, True])
        np.testing.assert_array_equal(authors.supports(10), [False, True])
        np.testing.assert_array_equal(authors.supports(20), [False, False])
        self.assertEqual(authors.index.canonical_quote_ids.iloc[0], "110 111 112 113 114")
        ids[11] = ids[10]
        with self.assertRaises(ValueError):
            make_authors(metadata, ids)

    def test_sparse_mean_pooling_weights_quotes_equally_and_normalizes(self):
        x = sparse.csr_matrix(np.array([[1., 0.], [0., 1.], [0., 1.], [0., 1.]]))
        pooled, norms = pool_vectors(x, [np.array([0, 1, 2]), np.array([3])])
        self.assertTrue(sparse.issparse(pooled))
        np.testing.assert_allclose(pooled.toarray(), [[1/np.sqrt(5), 2/np.sqrt(5)], [0, 1]])
        np.testing.assert_allclose(norms, [np.sqrt(5)/3, 1])
        dense, _ = pool_vectors(x.toarray(), [np.array([0, 1, 2]), np.array([3])])
        np.testing.assert_allclose(dense, pooled.toarray())

    def test_thematic_counts_and_noise_are_distinct(self):
        labels = np.array([0, 0, 1, 1, 1, -1, -1, -1])
        groups = [np.arange(6), np.arange(4, 8), np.arange(6, 8)]
        counts, profiles, columns, valid, assigned, coverage = thematic_profiles(labels, groups)
        np.testing.assert_array_equal(valid, [True, False, False])
        np.testing.assert_array_equal(assigned, [5, 1, 0])
        np.testing.assert_allclose(profiles[0], [.4, .6])
        np.testing.assert_allclose(coverage, [5/6, .25, 0])
        np.testing.assert_array_equal(counts[0], [2, 3])
        _, inclusive, columns, valid, _, _ = thematic_profiles(labels, groups, include_noise=True)
        np.testing.assert_array_equal(columns, [0, 1, -1])
        np.testing.assert_array_equal(valid, [True, True, True])
        np.testing.assert_allclose(inclusive.sum(axis=1), 1)
        np.testing.assert_allclose(inclusive[-1], [0, 0, 1])

    def test_distribution_distances_match_definitions(self):
        x = np.array([[1, 0], [0, 1], [.25, .75]])
        _, distances = distance_spaces(x, thematic=True)
        self.assertAlmostEqual(distances["hellinger"][0, 1], 1)
        self.assertAlmostEqual(distances["hellinger"][0, 2], np.sqrt(.5))
        self.assertAlmostEqual(distances["jensen_shannon"][0, 2], jensenshannon(x[0], x[2], base=2))
        np.testing.assert_array_equal(distances["hellinger"].diagonal(), [0, 0, 0])

    def test_density_noise_excluded_and_degenerate_silhouette_is_missing(self):
        x = np.array([[1, 0], [.98, .02], [0, 1], [.02, .98], [.6, .4]])
        _, distances = distance_spaces(x)
        record, scores = evaluate(np.array([0, 0, 1, 1, -1]), distances, "cosine")
        self.assertEqual(record["assigned"], 4)
        self.assertEqual(record["coverage"], .8)
        self.assertTrue(np.isnan(scores[-1]))
        filtered, _ = evaluate(np.array([0, 0, -1, -1, -1]), distances, "cosine")
        self.assertIsNone(filtered["primary_silhouette"])

    def test_hierarchy_cut_counts_are_exact_for_tied_merges(self):
        x = np.ones((5, 2))
        _, d = distance_spaces(x)
        tree, _ = hierarchy(d["euclidean"], "ward")
        cuts = hierarchy_cuts(tree, [2, 3, 4])
        self.assertEqual([len(np.unique(cuts[k])) for k in (2, 3, 4)], [2, 3, 4])

    def test_spherical_determinism_assignments_and_centroid_norms(self):
        x = sparse.csr_matrix([[1., .01, 0], [.9, .1, 0], [0, .03, 1], [0, .02, .9]])
        a = spherical_kmeans(x, 2, seed=3, starts=4)
        b = spherical_kmeans(x, 2, seed=3, starts=4)
        centers = a.artifacts["centroids"]
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1)
        np.testing.assert_array_equal(a.labels, (x @ centers.T).argmax(axis=1))
        self.assertTrue(np.all(np.diff(a.artifacts["objective_trace"]) <= 1e-10))

    def test_spherical_recovers_empty_clusters_at_tied_cosines(self):
        x = sparse.csr_matrix([[1., 0], [1., 0], [1., 0], [1., 0]])
        fit = spherical_kmeans(x, 3, starts=2)
        self.assertEqual(len(np.unique(fit.labels)), 3)
        np.testing.assert_allclose(np.linalg.norm(fit.artifacts["centroids"], axis=1), 1)
        self.assertAlmostEqual(fit.objective, 0)

    def test_partition_alignment_ignores_label_permutations_and_separates_noise(self):
        result, ids, *_ = agreement(np.array(["a", "b", "c", "d"]), np.array([0, 0, 1, -1]),
                                    np.array(["c", "a", "d", "b"]), np.array([4, 7, -1, 7]))
        self.assertEqual(result["ari"], 1.)
        self.assertEqual(result["ami"], 1.)
        self.assertEqual(result["assigned_coverage"], .75)
        np.testing.assert_array_equal(ids, ["a", "b", "c", "d"])

    def test_permutation_and_bootstrap_preserve_counts_and_seed(self):
        labels = np.array([1, 1, 2, 2, 2, -1])
        rng = np.random.default_rng(42)
        randomized = shuffled_partition(labels, rng)
        np.testing.assert_array_equal(np.unique(randomized, return_counts=True)[1], [1, 2, 3])
        self.assertEqual(randomized[-1], -1)
        groups = [np.arange(5), np.arange(8, 20)]
        a = draw_author_quotes(groups, np.random.default_rng(42))
        b = draw_author_quotes(groups, np.random.default_rng(42))
        for original, computed, other in zip(groups, a, b):
            self.assertEqual(len(original), len(computed))
            self.assertTrue(set(computed).issubset(original))
            np.testing.assert_array_equal(computed, other)

    def test_reuse_detects_corrupt_assignment_and_changes_input_identity(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            x = np.array([[1., 0], [.9, .1], [.01, .99], [0, 1]])
            ids = np.arange(20, 24)
            spec = specification("HAC", "cosine", linkage="average", k=2)
            sweep = Sweep(path, "A", "Synthetic", 0, ids, x, "one", True)
            result = sweep.experiment(spec)
            (path / result["assignment_path"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                assignment(path, result)
            repaired = sweep.experiment(spec)
            np.testing.assert_array_equal(assignment(path, repaired)["ids"], ids)
            alternate = Sweep(path, "A", "Synthetic", 0, ids, x, "two", True).experiment(spec)
            self.assertNotEqual(alternate["experiment_id"], result["experiment_id"])


if __name__ == "__main__":
    unittest.main()
