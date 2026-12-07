"""Verify alignment, multi-label interpretation and final reporting helpers."""

import unittest

import numpy as np
import pandas as pd

from clustering_final import aligned
from clustering_final_analysis import annotated_counts, average_profiles, jaccard_members, label_table, restricted_neighbors
from clustering_storytelling import theme_display


class FinalClusteringTest(unittest.TestCase):
    def test_alignment_requires_unique_ids_in_original_order(self):
        aligned(np.array([2, 1, 3]), np.array([2, 1, 3]), "misaligned")
        for observed, expected in (([2, 1, 3], [1, 2, 3]), ([1, 1], [1, 1])):
            with self.assertRaisesRegex(ValueError, "misaligned"):
                aligned(np.array(observed), np.array(expected), "misaligned")

    def test_multilabel_enrichment_uses_quotes_as_denominator(self):
        rows = annotated_counts({0: [0, 1]}, [{"love", "life"}, {"life"}, set(), set()], "Tag")
        by_name = {r["annotation"]: r for r in rows}
        self.assertEqual(by_name["life"]["share"], 1.)
        self.assertEqual(by_name["love"]["share"], .5)
        self.assertEqual(by_name["love"]["enrichment"], 2.)
        self.assertEqual(by_name["love"]["global_count"], 1)

    def test_author_profiles_are_weighted_equally(self):
        summary = average_profiles([{"book": 1.}, {"poem": 1.}, {"book": .5, "poem": .5}], [0, 1, 2])
        self.assertEqual(summary, {"book": .5, "poem": .5})

    def test_theme_display_retains_probability_mass(self):
        theme = pd.DataFrame(dict(cluster=[0, 0, 0, 1, 1, 1], theme=["A", "B", "C"] * 2,
                                  share=[.7, .2, .1, .2, .3, .5], lift=[.3, -.05, -.25, -.2, .05, .15]))
        displayed = theme_display(theme, 1)
        self.assertEqual(list(displayed.columns), ["A", "Other themes"])
        np.testing.assert_allclose(displayed.sum(axis=1), 1)

    def test_neighbors_omit_self_and_break_distance_ties_by_canonical_id(self):
        d = np.ones((3, 3)) - np.eye(3)
        ids = np.array(["c", "a", "b"])
        result = restricted_neighbors(d, np.arange(3), ids)
        self.assertEqual(ids[result[0]].tolist(), ["a", "b"])
        self.assertEqual(ids[result[1]].tolist(), ["b", "c"])

    def test_membership_overlap_is_invariant_to_label_permutation(self):
        np.testing.assert_allclose(jaccard_members(np.array([0, 0, 1, 1]), np.array([7, 7, 4, 4])), 1)
        result = jaccard_members(np.array([0, 0, 1]), np.array([0, 1, 1]))
        np.testing.assert_allclose(result, 0)

    def test_all_thirty_quote_labels_are_distinct(self):
        labels = label_table()
        self.assertEqual(labels.cluster.tolist(), list(range(30)))
        self.assertTrue(labels.label.is_unique)
        self.assertIn("Mixed", labels.category.tolist())


if __name__ == "__main__":
    unittest.main()
