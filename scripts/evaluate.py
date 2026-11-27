"""Run offline Precision@10 and Hit Rate@10 evaluation on the active dataset."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.data import read_ratings, read_catalog
from backend.models.evaluation import evaluate_models


def main():
    ratings, _ = read_ratings(ROOT / 'data' / 'ratings.csv')
    catalog = read_catalog(ROOT / 'data' / 'products.csv', ratings.product_id)
    report = evaluate_models(ratings, catalog, k=10)
    print(f"Holdout Evaluation (K={report['k']}, evaluated_users={report['evaluated_users']}, min_relevant_rating={report['min_relevant_rating']})")
    print("-" * 72)
    for row in report['models']:
        print(f"{row['label']:40s} | Precision@10: {row['precision_at_k']:.4f} | Hit Rate@10: {row['hit_rate_at_k']:.4f}")


if __name__ == '__main__':
    main()
