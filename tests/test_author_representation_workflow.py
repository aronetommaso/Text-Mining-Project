"""Verify that the exported predictive vectors and overlays handle missing metadata."""

import unittest
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt

from author_representation_workflow import MAPS, plot_maps, train_doc2vec


class AuthorRepresentationWorkflowTest(unittest.TestCase):
    def test_doc2vec_preserves_document_order_and_empty_rows(self):
        documents = [["book", "read", "book"], [], ["life", "read"]]
        options = dict(dimensions=4, epochs=3, negatives=2, batch_size=3, seed=7)
        first, loss, vocabulary = train_doc2vec(documents, **options)
        second, _, _ = train_doc2vec(documents, **options)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[1], np.zeros(4))
        np.testing.assert_allclose(np.linalg.norm(first[[0, 2]], axis=1), 1, atol=1e-6)
        self.assertEqual(loss.epoch.tolist(), [1, 2, 3])
        self.assertEqual(vocabulary.token.tolist(), ["book", "life", "read"])

    def test_the_author_legend_treats_empty_labels_as_unscreened(self):
        points = {rid: np.array([[0., 0.], [1., 1.], [0., 1.], [1., 0.]]) for rid in MAPS}
        shown = {}

        def capture(fig, output, name):
            shown[name] = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
            plt.close(fig)

        with patch("author_representation_workflow.save_figure", side_effect=capture):
            plot_maps(None, points, np.array(["", "", "Jane Austen", ""]), [["books"], [], ["books"], []])
        self.assertEqual(shown["umap_by_author"], ["Jane Austen", "Other or unscreened"])
        self.assertEqual(set(shown), {"umap_by_author", "umap_theme_books"})


if __name__ == "__main__":
    unittest.main()
