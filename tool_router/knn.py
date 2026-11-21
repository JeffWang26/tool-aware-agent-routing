import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


NEIGHBOR_COUNTS = (5, 15, 30, 60)
NGRAM_RANGE = (2, 4)


class QueryKNN:
    """Estimate each model's success from similar labeled training requests."""

    def __init__(self, queries, successes):
        self.successes = np.asarray(successes)
        self.prior = self.successes.mean(axis=0)
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=NGRAM_RANGE)
        analyzer = self.vectorizer.build_analyzer()
        self.train_vectors = (
            self.vectorizer.fit_transform(queries) if any(analyzer(q) for q in queries) else None
        )

    def predict(self, queries, counts):
        if self.train_vectors is None:
            return {k: np.tile(self.prior, (len(queries), 1)) for k in counts}

        similarities = cosine_similarity(self.vectorizer.transform(queries), self.train_vectors)
        ranked = np.argsort(-similarities, axis=1, kind="stable")[:, :max(counts)]
        positive = np.take_along_axis(similarities, ranked, axis=1) > 0
        predictions = {}
        for k in counts:
            matched = positive[:, :k]
            vote_count = matched.sum(axis=1, keepdims=True)
            votes = (self.successes[ranked[:, :k]] * matched[:, :, None]).sum(axis=1)
            probabilities = np.tile(self.prior, (len(queries), 1))
            np.divide(votes, vote_count, out=probabilities, where=vote_count > 0)
            predictions[k] = probabilities
        return predictions
