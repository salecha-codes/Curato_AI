"""Offline holdout evaluation for Precision@K and Hit Rate@K."""
import numpy as np
import pandas as pd
from .engine import RecommendationEngine


def evaluate_models(ratings, catalog=None, k=10, holdout_fraction=0.2, min_relevant_rating=4.0, seed=42):
    """Split each eligible user's ratings into train/test and compute Precision@K and Hit Rate@K."""
    if ratings.empty:
        return {'k': k, 'evaluated_users': 0, 'models': []}

    rng = np.random.default_rng(seed)
    train_parts = []
    test_relevant = {}

    for uid, group in ratings.groupby('user_id', sort=True):
        if len(group) < 5:
            train_parts.append(group)
            continue
        n_test = max(1, int(round(len(group) * holdout_fraction)))
        n_test = min(n_test, len(group) - 3)
        perm = rng.permutation(len(group))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]
        train_parts.append(group.iloc[train_idx])
        rel = set(group.iloc[test_idx][group.iloc[test_idx]['rating'] >= min_relevant_rating]['product_id'])
        if rel:
            test_relevant[uid] = rel

    if not test_relevant:
        return {'k': k, 'evaluated_users': 0, 'models': []}

    train_df = pd.concat(train_parts, ignore_index=True)
    engine = RecommendationEngine(train_df, catalog)
    results = []
    for method, label in [
        ('popularity', 'Popularity ranking (baseline)'),
        ('collaborative', 'User-based collaborative filtering'),
    ]:
        precisions = []
        hits = []
        for uid, rel_items in test_relevant.items():
            recs, _, _ = engine.recommend(uid, method, n=k)
            rec_ids = [r['product_id'] for r in recs]
            n_hits = len(set(rec_ids) & rel_items)
            precisions.append(n_hits / k)
            hits.append(1.0 if n_hits > 0 else 0.0)
        results.append({
            'method': method,
            'label': label,
            'precision_at_k': round(float(np.mean(precisions)), 4),
            'hit_rate_at_k': round(float(np.mean(hits)), 4),
        })

    return {
        'k': k,
        'evaluated_users': len(test_relevant),
        'min_relevant_rating': min_relevant_rating,
        'holdout_fraction': holdout_fraction,
        'models': results,
    }
