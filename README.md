# Curato AI — Customer Recommendation System

Flask serves the website and API. Three Python recommendation methods are available:

- **Popularity ranking:** community ratings stabilized by a review-count prior (cached bestseller list).
- **User-based collaborative filtering:** similar customers' ratings predict preference.
- **Cart & wishlist matching:** content-based recommendations from products a customer saves. This replaces SVD.

## Run locally

Use Python 3.12 (see `.python-version`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Open `http://127.0.0.1:8000`. No external AI service or API key is needed.
Node dependencies are only for optional Vercel analytics; no frontend build is required.

## Try the shopping model

1. Select a customer, or **New customer (no history)**.
2. Open **Cart & wishlist** from the side navigation. Browse products and add headphones, cameras, or other items to either list.
3. Click **Find similar products** to generate recommendations, or return to Recommendations and choose the Cart & wishlist model.
4. Open **Why recommended?** to see the saved item responsible for a suggestion.
5. Remove or change saved products and generate again to see the results change.

Names and categories become sparse TF-IDF features. Cosine similarity compares candidates with saved products. Known categories must agree to prevent unrelated matches on words such as “Travel”. Cart weight is 2; wishlist weight is 1. A product in both lists counts once at cart weight. The output is a similarity percentage, not a predicted star rating or a purchase probability. Popularity and collaborative models retain 1–5 rating scores.

All models exclude already-rated, cart, and wishlist products. The shopping model returns only positive matches, so it can return fewer products than requested. Without usable saved-product metadata, it explicitly falls back to popularity. To include products without ratings, keep the minimum rating count at 0.

## Sample and persistence

The bundled dataset is curated from the [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (~541,909 raw transactions, 397,884 clean purchase rows), bundling **40 active customers, 100 products, and 2,384 purchase-derived preference scores** so the web app and Vercel deployment remain fast while keeping the large raw Excel file out of Git (`data/raw/` is gitignored).

To download the full UCI Online Retail dataset, run the **time-based train/test split** (earlier months vs last month) for **Precision@10 & Hit Rate@10**, and regenerate the bundled sample:

```bash
python scripts/prepare_uci_retail.py
```

Synthetic cart/wishlist examples are included and can be edited. Ratings and shopping changes are stored in SQLite under ignored `runtime/`, separately for each dataset. Sample restoration preserves saved sample changes. Existing custom imported datasets are not silently overwritten or truncated to 20 customers. Import a ratings CSV and optional product names/categories from **Dataset & analysis**. Names or categories are needed for shopping similarity; ratings-only imports still support the other two methods.

Serverless fallbacks mirror the CSV files. On Vercel, runtime state uses `/tmp/curato-ai` and is temporary per instance; shared durable multi-instance storage would be needed for production shopping accounts. Customer IDs in this demo are selectable profiles, not authenticated accounts.

To reproduce the bundled data and embedded fallback after intentional changes:

```bash
python scripts/generate_sample.py
```

To run the offline Precision@10 and Hit Rate@10 evaluation:

```bash
python scripts/evaluate.py
```

Copy `.env.example` to `.env` if you want to customize local environment variables (no external API keys are required).

## Validate

```bash
.venv/bin/python -m unittest discover -s tests -v
node --check public/app.js
.venv/bin/python -m pip check
```

Tests use isolated temporary datasets and cover distinct history lengths, model relevance, cart weights, exclusions, persistence, new customers, imports, and fallback behavior.

## Source tour

- `backend/models/activity.py`: product features, weighted shopping signals, cosine scores, explanation sources.
- `backend/models/popularity.py`: Bayesian weighted popularity ranking.
- `backend/models/item_collaborative.py`: item-to-item collaborative filtering.
- `backend/models/collaborative.py`: user-based collaborative filtering.
- `backend/models/evaluation.py`: offline Precision@10 and Hit Rate@10 evaluation.
- `backend/models/engine.py`: candidate filtering, popular list caching, and model selection.
- `backend/store.py`: dataset-scoped SQLite state.
- `backend/app.py`: API and website routes.
- [Low-Level Design (LLD)](docs/LLD.md): architecture, sequence diagram, schemas, validation rules, unit tests, and references.
- [Model design and research](docs/recommendation-design.md): formulas, choices, references, and limitations.

Create a feature branch before source changes; do not commit directly to `main`.
