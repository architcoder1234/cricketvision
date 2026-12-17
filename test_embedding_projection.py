"""Tests for PCA projection behavior with empty and partial identity galleries."""

import unittest

import numpy as np

from embedding_projection import project_embeddings_3d, projection_notice


class EmbeddingProjectionTests(unittest.TestCase):
    def test_zero_identities_returns_empty_coordinates(self):
        names, known, query, rank = project_embeddings_3d({})

        self.assertEqual(names, [])
        self.assertEqual(known.shape, (0, 3))
        self.assertEqual(query.shape, (0, 3))
        self.assertEqual(rank, 0)
        self.assertIn("No player embeddings", projection_notice(len(names), rank))

    def test_one_identity_has_no_meaningful_pca_projection(self):
        names, known, query, rank = project_embeddings_3d(
            {"virat_kohli": np.array([1.0, 0.0, 0.0])},
            [("query", np.array([0.0, 1.0, 0.0]))],
        )

        self.assertEqual(names, ["virat_kohli"])
        self.assertEqual(known.shape, (1, 3))
        self.assertEqual(query.shape, (1, 3))
        np.testing.assert_array_equal(known, np.zeros((1, 3)))
        np.testing.assert_array_equal(query, np.zeros((1, 3)))
        self.assertEqual(rank, 0)
        self.assertIn("at least two distinct", projection_notice(len(names), rank))

    def test_two_identities_are_padded_to_three_dimensions(self):
        names, known, query, rank = project_embeddings_3d(
            {
                "virat_kohli": np.array([1.0, 0.0, 0.0]),
                "rohit_sharma": np.array([0.0, 1.0, 0.0]),
            },
            [("query", np.array([0.2, 0.8, 0.0]))],
        )

        self.assertEqual(names, ["rohit_sharma", "virat_kohli"])
        self.assertEqual(known.shape, (2, 3))
        self.assertEqual(query.shape, (1, 3))
        self.assertEqual(rank, 1)
        np.testing.assert_array_equal(known[:, 1:], np.zeros((2, 2)))
        np.testing.assert_array_equal(query[:, 1:], np.zeros((1, 2)))
        self.assertNotEqual(float(known[0, 0]), float(known[1, 0]))
        self.assertIn("Only 1 distinct PCA dimension", projection_notice(len(names), rank))

    def test_multiple_independent_identities_use_three_dimensions(self):
        names, known, query, rank = project_embeddings_3d(
            {
                "a": np.array([1.0, 0.0, 0.0, 0.0]),
                "b": np.array([0.0, 1.0, 0.0, 0.0]),
                "c": np.array([0.0, 0.0, 1.0, 0.0]),
                "d": np.array([0.0, 0.0, 0.0, 1.0]),
            },
            [("query", np.array([0.25, 0.25, 0.25, 0.25]))],
        )

        self.assertEqual(len(names), 4)
        self.assertEqual(known.shape, (4, 3))
        self.assertEqual(query.shape, (1, 3))
        self.assertEqual(rank, 3)
        self.assertTrue(np.isfinite(known).all())
        self.assertTrue(np.isfinite(query).all())
        self.assertIsNone(projection_notice(len(names), rank))


if __name__ == "__main__":
    unittest.main(verbosity=2)
