import unittest

import numpy as np

from tool_router.knn import QueryKNN


class QueryKNNTests(unittest.TestCase):
    def test_nearest_outcomes_and_prior(self):
        matcher = QueryKNN(["rain", "rain", "snow"], [[1, 0], [0, 1], [0, 1]])

        probabilities = matcher.predict(["rain", "❄", "snow"], [1, 2, 5])

        np.testing.assert_allclose(probabilities[1], [[1, 0], [1 / 3, 2 / 3], [0, 1]])
        np.testing.assert_allclose(probabilities[2], [[.5, .5], [1 / 3, 2 / 3], [0, 1]])
        np.testing.assert_allclose(probabilities[5], probabilities[2])

    def test_training_requests_with_no_ngrams(self):
        matcher = QueryKNN(["", "x"], [[0, 1], [1, 1]])

        np.testing.assert_allclose(matcher.predict(["rain"], [5])[5], [[.5, 1]])
