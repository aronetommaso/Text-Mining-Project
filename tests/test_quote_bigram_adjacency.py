"""Check that Step 2 bigrams respect Step 1 sentence and token positions."""

import unittest

from quote_representations import adjacent_bigrams


class BigramAdjacencyTest(unittest.TestCase):
    def test_p4_bigrams_stay_within_sentences(self):
        words = ["not", "again", "keep", "going"]
        self.assertEqual(list(adjacent_bigrams(words, [2, 2])), ["not again", "keep going"])

    def test_p5_bigrams_preserve_adjacency_and_boundaries(self):
        words = ["never", "in", "life", "forget", "that", "love", "matters"]
        self.assertEqual(list(adjacent_bigrams(words, [3, 4], [0, 2, 3, 5, 6])), ["love matters"])

    def test_p5_empty_retained_positions(self):
        self.assertEqual(list(adjacent_bigrams(["it", "is"], [2], [])), [])

    def test_reject_invalid_alignment(self):
        for sentences, positions in [([1], [0]), ([2], [0, 0]), ([2], [0, 2]), ([2], [1, 0]), ([0, 2], [0])]:
            with self.subTest(sentences=sentences, positions=positions), self.assertRaises(ValueError):
                list(adjacent_bigrams(["one", "two"], sentences, positions))
