# Low-Level Design (LLD) — Curato AI: E-Commerce Customer Recommendation System

**University:** B.M.S. College of Engineering (BMSCE)  
**Project Title:** Curato AI — E-Commerce Customer Recommendation System  
**Team Members:**
- Mahendra Kumar Salecha (`1BM25CS170`) — Team Leader
- Lakshmi S Masali (`1BM25CS168`)
- M Madiha Nishat (`1BM25CS169`)
- Malla Venkata Sai Karthik (`1BM25CS171`)
- Manan Goyal (`1BM25CS172`)

**Repository:** <https://github.com/salecha-codes/Curato_AI>

---

## Table of Contents

1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [System Architecture & Sequence Diagram](#2-system-architecture--sequence-diagram)
3. [Data Model, Tables & Dataset Schemas](#3-data-model-tables--dataset-schemas)
4. [Recommendation Algorithms & Caching](#4-recommendation-algorithms--caching)
5. [Input Validation Rules & Defaults](#5-input-validation-rules--defaults)
6. [Unit Tests (Input & Expected Result)](#6-unit-tests-input--expected-result)
7. [References & Repository Checklist](#7-references--repository-checklist)

---

## 1. Problem Statement & Objectives

Large e-commerce catalogs make product discovery time-consuming. Customers with sparse rating histories or brand-new accounts (cold-start) receive poor or unexplainable suggestions from single-model systems.

**Objectives:**
- Provide a **Popularity (Bestseller) baseline** with cached sorted rankings for cold-start customers.
- Implement **Item-to-Item Collaborative Filtering** ("customers who rated X also rated Y") and **User-based Collaborative Filtering** on customer–product ratings.
- Implement **Cart & Wishlist Content Matching** (TF-IDF + cosine similarity) so shoppers without ratings still get personalized results.
- Measure offline ranking quality using **Precision@10** and **Hit Rate@10** on holdout splits.
- Explain every recommendation and exclude already-rated, cart, and wishlist items.

---

## 2. System Architecture & Sequence Diagram

The system uses a Flask REST API (`backend/app.py`), SQLite persistence (`backend/store.py`), sparse matrix recommendation engine (`backend/models/engine.py`), and a vanilla HTML/CSS/JS frontend (`public/`).

```mermaid
sequenceDiagram
    actor User
    participant UI as Frontend (public/app.js)
    participant API as Flask API (backend/app.py)
    participant Store as Store & SQLite (backend/store.py)
    participant Engine as RecommendationEngine

    User->>UI: Select customer, model, top_n, min_ratings
    UI->>API: GET /api/recommendations?user_id=U001&method=item_collaborative&top_n=8
    API->>API: Validate parameters & defaults
    API->>Store: Load active signals(user_id)
    Store-->>API: Cart (weight 2) & Wishlist (weight 1) signals
    API->>Engine: recommend(user_id, method, n, min_ratings, signals)
    alt method == "popularity" or cold-start fallback
        Engine->>Engine: Read cached popular_order list
    else method == "item_collaborative"
        Engine->>Engine: ItemCollaborative.predict(user_index)
    else method == "collaborative"
        Engine->>Engine: UserCollaborative.predict(user_index)
    else method == "activity"
        Engine->>Engine: ActivityModel.predict(signals)
    end
    Engine-->>API: Ranked unseen products + explanation metadata
    API-->>UI: JSON response (products, score_type, explanation)
    UI-->>User: Render shortlist & "Why recommended?" modal
```

---

## 3. Data Model, Tables & Dataset Schemas

### 3.1 CSV Dataset Files (`data/`)

| File | Column | Type | Description |
| :--- | :--- | :--- | :--- |
| `ratings.csv` | `user_id` | `TEXT` (1–160 chars) | Unique customer identifier (e.g., `U001`) |
| `ratings.csv` | `product_id` | `TEXT` (1–160 chars) | Unique product identifier (e.g., `P001`) |
| `ratings.csv` | `rating` | `REAL` (1.0–5.0) | Observed star rating |
| `products.csv` | `product_id` | `TEXT` (1–160 chars) | Primary product identifier |
| `products.csv` | `name` | `TEXT` | Human-readable product title |
| `products.csv` | `category` | `TEXT` | Product category (e.g., `Audio`, `Photography`) |
| `activity.csv` | `user_id` | `TEXT` | Customer identifier |
| `activity.csv` | `product_id` | `TEXT` | Saved product identifier |
| `activity.csv` | `kind` | `TEXT` (`cart` \| `wishlist`) | Shopping list type |

### 3.2 SQLite Runtime Tables (`runtime/ratings.sqlite3`)

| Table | Column | Type | Constraints / Key |
| :--- | :--- | :--- | :--- |
| `ratings` | `dataset_id` | `TEXT` | Composite `PRIMARY KEY(dataset_id, user_id, product_id)` |
| `ratings` | `user_id` | `TEXT` | Composite PK |
| `ratings` | `product_id` | `TEXT` | Composite PK |
| `ratings` | `rating` | `REAL` | Finite value in `[1.0, 5.0]` |
| `activity` | `dataset_id` | `TEXT` | Composite `PRIMARY KEY(dataset_id, user_id, product_id, kind)` |
| `activity` | `user_id` | `TEXT` | Composite PK |
| `activity` | `product_id` | `TEXT` | Composite PK |
| `activity` | `kind` | `TEXT` | `'cart'` or `'wishlist'` |
| `activity` | `active` | `INTEGER` | `1` (saved) or `0` (removed) |

---

## 4. Recommendation Algorithms & Caching

1. **Popularity Ranking (Cached Bestseller Baseline):**
   - Formula: `score = (sum_ratings + 10 * global_mean) / (rating_count + 10)`
   - **Caching:** `RecommendationEngine.__init__` pre-computes and caches `self.popular_order` sorted by `(-popularity, product_id)` so popularity and cold-start fallback requests filter without re-sorting.
2. **Item-to-Item Collaborative Filtering (`item_collaborative`):**
   - Computes item–item cosine similarity on columns of the sparse rating matrix, requiring at least 2 shared raters (`overlap >= 2`).
   - Predicts rating as similarity-weighted average of the customer's rated items (up to 20 most similar rated items).
3. **User-Based Collaborative Filtering (`collaborative`):**
   - Computes user–user cosine similarity requiring at least 2 shared rated items, using up to 20 nearest neighbors.
4. **Cart & Wishlist Matching (`activity`):**
   - Sparse TF-IDF features on product names and categories (category term frequency = 2).
   - Cart weight = `2.0`, Wishlist weight = `1.0` (max weight used if in both).
5. **Evaluation (`Precision@10` & `Hit Rate@10`):**
   - `backend/models/evaluation.py` splits each customer's history (80% train / 20% holdout) and measures `Precision@10` and `Hit Rate@10` at relevance threshold `rating >= 4.0`.

---

## 5. Input Validation Rules & Defaults

| Endpoint / Field | Type | Validation Rule | Default |
| :--- | :--- | :--- | :--- |
| `GET /api/recommendations` `user_id` | `str` | Any string; unknown IDs trigger cold-start fallback | `'U001'` |
| `GET /api/recommendations` `method` | `str` | Must be in `{'popularity', 'collaborative', 'item_collaborative', 'activity'}` | `'activity'` |
| `GET /api/recommendations` `top_n` | `int` | Integer in `[1, 30]` | `8` |
| `GET /api/recommendations` `min_ratings` | `int` | Integer in `[0, 10000]` | `0` |
| `GET /api/evaluation` `k` | `int` | Integer in `[1, 30]` | `10` |
| `POST /api/activity` `user_id` | `str` | Non-empty string, 1–160 chars | Required (no default) |
| `POST /api/activity` `product_id` | `str` | Must exist in active `store.by_id` catalog | Required (no default) |
| `POST /api/activity` `kind` | `str` | Must be `'cart'` or `'wishlist'` | Required (no default) |
| `POST /api/activity` `active` | `bool` | Strict JSON boolean (`true` or `false`) | Required (no default) |
| `POST /api/ratings` `rating` | `float` | Finite number in `[1.0, 5.0]` | Required (no default) |
| `POST /api/dataset` `ratings` | `CSV` | Max 3 MB, max 200,000 rows, max 20k users / 10k products | Required file |
| `POST /api/dataset` `catalog` | `CSV` | Optional; unique `product_id` (1–160 chars) | `None` (defaults to `Product <ID>`, `Uncategorized`) |

---

## 6. Unit Tests (Input & Expected Result)

| Test Case | Input | Expected Result |
| :--- | :--- | :--- |
| `test_cart_and_wishlist_each_match_related_products` | `signals={'A': {'cart'}}` on 5-item catalog | Audio item `B` scores higher than camera `C`; source is `A` |
| `test_shared_generic_word_does_not_cross_known_categories` | `signals={'B': {'cart'}}` (`Travel Headphones`) | Score for `Travel Camera` (`D`) is `0.0` |
| `test_item_collaborative_recommends_similar_items` | User `U1` rates `P1=5`, `U2` rates `P1=5, P2=5` | `item_collaborative` recommends `P2` with `item_source='P1'` |
| `test_evaluation_returns_precision_and_hit_rate` | Sample 390-rating dataset, `k=10` | Returns `precision_at_k` and `hit_rate_at_k` in `[0, 1]` for all 3 rating models |
| `test_validation_rejects_bad_actions_and_obsolete_model` | `method=svd`, `top_n=0`, `kind='view'`, `active='false'` | HTTP `400` JSON error for each invalid input |
| `test_empty_activity_has_explicit_popularity_fallback` | `user_id='unknown'`, `method='activity'` | `fallback='popularity'`, `score_type='rating'` |
| `test_seed_removal_addition_idempotency_and_restart` | Remove cart item twice, add wishlist, reload `Store` | Idempotent version; state persists in SQLite across restart |

---

## 7. References & Repository Checklist

- **Project GitHub Repository:** <https://github.com/salecha-codes/Curato_AI>
- **UCI Online Retail Dataset Reference:** Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/352/online+retail>
- **Scikit-learn TF-IDF & Cosine Similarity:** <https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting> and <https://scikit-learn.org/stable/modules/metrics.html#cosine-similarity>
- **Item-Based Collaborative Filtering:** Sarwar et al. (2001), *Item-based collaborative filtering recommendation algorithms*, WWW '01.
