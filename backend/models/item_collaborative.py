"""Item-to-item cosine similarity on raw ratings; weighted rating predictions."""
import numpy as np
from scipy.sparse import diags


class ItemCollaborative:
    """Predict ratings from similar products the customer has already rated."""

    def __init__(self, matrix, fallback, neighbors=20):
        self.matrix = matrix
        self.fallback = fallback
        self.neighbors = neighbors
        item_matrix = matrix.T.tocsr()
        norm = np.sqrt(np.asarray(item_matrix.multiply(item_matrix).sum(axis=1)).ravel())
        self.normalized = diags(np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)) @ item_matrix
        binary = item_matrix.copy()
        if binary.nnz:
            binary.data[:] = 1.0
        self.overlap = (binary @ binary.T).toarray()
        self.sim_matrix = (self.normalized @ self.normalized.T).toarray()
        np.fill_diagonal(self.sim_matrix, 0.0)
        # Require at least two shared raters to avoid single-user coincidences.
        self.sim_matrix[self.overlap < 2] = 0.0

    def predict(self, index):
        if index is None:
            return self.fallback.copy(), {}
        user_row = self.matrix.getrow(index)
        rated_items = user_row.indices
        rated_scores = user_row.data
        if not len(rated_items):
            return self.fallback.copy(), {}

        predictions = self.fallback.copy()
        sources = {}
        for j in range(self.matrix.shape[1]):
            sims = self.sim_matrix[j, rated_items]
            pos = sims > 0
            if not np.any(pos):
                continue
            pos_items = rated_items[pos]
            pos_sims = sims[pos]
            pos_ratings = rated_scores[pos]
            if len(pos_sims) > self.neighbors:
                top_idx = np.argsort(-pos_sims)[:self.neighbors]
                pos_items = pos_items[top_idx]
                pos_sims = pos_sims[top_idx]
                pos_ratings = pos_ratings[top_idx]
            denom = float(pos_sims.sum())
            if denom > 0:
                predictions[j] = float(np.dot(pos_sims, pos_ratings) / denom)
                best = int(np.argmax(pos_sims))
                sources[j] = {
                    'source_index': int(pos_items[best]),
                    'similarity': round(float(pos_sims[best]), 4),
                    'overlap': int(self.overlap[j, pos_items[best]]),
                    'supporting_items': int(len(pos_sims)),
                }
        return np.clip(predictions, 1, 5), sources
