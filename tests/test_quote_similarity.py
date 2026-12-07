"""Validate the common-corpus, ranking, and metadata rules used in Step 3."""

import unittest

import numpy as np
import pandas as pd

from quote_similarity import checked_row_alignment, common_nonzero_rows, overlap_at_k, rank_neighbors
from quote_similarity_metadata import cross_author_candidates, ordinary_candidates, random_neighbors, tag_jaccard


class QuoteSimilarityTest(unittest.TestCase):
    def test_canonical_alignment_requires_original_order_and_unique_ids(self):
        rows = pd.DataFrame(dict(representation_row=[0, 1], quote_id=[2, 5], canonical_quote_id=[2, 5]))
        checked_row_alignment(rows, rows.copy())
        with self.assertRaises(ValueError):
            checked_row_alignment(rows.iloc[::-1].reset_index(drop=True), rows)
        with self.assertRaises(ValueError):
            checked_row_alignment(rows.assign(canonical_quote_id=[2, 2]), rows)

    def test_intersection_excludes_zero_and_flags_low_energy_separately(self):
        zeros = {"R01": np.array([False, True, False, False]), "R02": np.array([False, False, True, False])}
        main, sensitivity = common_nonzero_rows(zeros, np.array([False, False, False, True]))
        np.testing.assert_array_equal(main, [0])
        np.testing.assert_array_equal(sensitivity, [0, 3])

    def test_self_never_appears_even_with_highest_score(self):
        selected, _, _ = rank_neighbors(np.array([1., .3, .7, .2]), np.array([4, 12, 8, 1]), 0, ks=(1, 2))
        np.testing.assert_array_equal(selected, [2, 1])

    def test_canonical_id_resolves_positive_and_zero_boundary_ties(self):
        selected, values, omitted = rank_neighbors(np.array([1., .5, .5, 0., 0.]), np.array([9, 8, 2, 7, 4]), 0, ks=(1, 3))
        np.testing.assert_array_equal(selected, [2, 1, 4])
        np.testing.assert_array_equal(omitted, [1, 1])
        np.testing.assert_array_equal(values, [.5, .5, 0])

    def test_tag_jaccard_checks_missing_and_intersection(self):
        self.assertAlmostEqual(tag_jaccard({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertEqual(tag_jaccard({"a"}, {"b"}), 0)
        self.assertTrue(np.isnan(tag_jaccard(set(), {"b"})))

    def test_overlap_uses_only_members_of_the_requested_top_k(self):
        a = np.array([[1, 3, 5], [0, 2, 5]])
        b = np.array([[5, 3, 1], [1, 0, 4]])
        np.testing.assert_allclose(overlap_at_k(a, b, 2), [.5, .5])
        np.testing.assert_allclose(overlap_at_k(a, b, 3), [1, 1 / 3])

    def test_cross_author_candidates_exclude_self_same_author_and_missing_metadata(self):
        authors = np.array([0, 0, 1, 1, 2, -1])
        tagged = np.array([True, True, True, False, True, True])
        queries, pools = cross_author_candidates(authors, tagged, k=2)
        np.testing.assert_array_equal(queries, [0, 1, 2, 4])
        self.assertEqual([pool.tolist() for pool in pools], [[2, 4], [2, 4], [0, 1, 4], [0, 1, 2]])
        chosen, _, _ = rank_neighbors(np.array([1., .97, .4, .9, .8, .91]), np.arange(6), 0, pools[0], (2,))
        np.testing.assert_array_equal(chosen, [4, 2])

    def test_random_draws_are_reproducible_unique_and_within_matched_pools(self):
        authors = np.array([0, 0, 1, 1, 2, 3])
        tagged = np.array([True, True, True, True, False, True])
        cross_queries, pools = cross_author_candidates(authors, tagged, k=2)
        for queries, candidates in [(np.arange(len(authors)), ordinary_candidates(len(authors))), (cross_queries, pools)]:
            results = random_neighbors(candidates, np.random.default_rng(42), 2)
            np.testing.assert_array_equal(results, random_neighbors(candidates, np.random.default_rng(42), 2))
            for q, pool, draw in zip(queries, candidates, results):
                self.assertNotIn(q, draw)
                self.assertEqual(len(set(draw)), 2)
                self.assertTrue(set(draw).issubset(pool))
        for q, draw in zip(cross_queries, random_neighbors(pools, np.random.default_rng(42), 2)):
            self.assertTrue(np.all(authors[draw] != authors[q]) and np.all(tagged[draw]))
