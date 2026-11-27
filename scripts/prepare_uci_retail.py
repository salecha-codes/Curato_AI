"""Download UCI Online Retail (~540k rows), run time-split evaluation, and build bundled sample."""
from pathlib import Path
from urllib.request import urlretrieve
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
UCI_URL = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'


def infer_category(name: str) -> str:
    n = name.upper()
    if any(k in n for k in ('LIGHT', 'LANTERN', 'CANDLE', 'LAMP', 'T-LIGHT')):
        return 'Lighting & Candles'
    if any(k in n for k in ('BAG', 'POUCH', 'PURSE', 'TOTE', 'BACKPACK')):
        return 'Bags & Pouches'
    if any(k in n for k in ('MUG', 'CUP', 'BOWL', 'PLATE', 'CAKE', 'TEAPOT', 'KITCHEN', 'BOTTLE', 'LUNCH')):
        return 'Kitchen & Dining'
    if any(k in n for k in ('CHRISTMAS', 'XMAS', 'ADVENT', 'SANTA', 'TREE', 'GARLAND')):
        return 'Seasonal & Festive'
    if any(k in n for k in ('CARD', 'NOTEBOOK', 'PEN', 'PENCIL', 'WRAP', 'TAPE', 'STICKER')):
        return 'Stationery & Gifts'
    return 'Home & Decor'


def download_uci() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / 'online_retail.zip'
    xlsx_path = RAW_DIR / 'Online Retail.xlsx'
    if not xlsx_path.exists():
        if not zip_path.exists():
            print(f'Downloading UCI Online Retail from {UCI_URL} ...')
            urlretrieve(UCI_URL, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(RAW_DIR)
    return xlsx_path


def evaluate_time_split(clean: pd.DataFrame, k: int = 10) -> dict:
    """Train on earlier months, test on the last month (Precision@10 and Hit Rate@10)."""
    clean = clean.copy()
    clean['InvoiceDate'] = pd.to_datetime(clean['InvoiceDate'])
    max_date = clean['InvoiceDate'].max()
    cutoff = (max_date - pd.DateOffset(months=1)).normalize()
    train = clean[clean['InvoiceDate'] < cutoff]
    test = clean[clean['InvoiceDate'] >= cutoff]

    # Build train user-item purchase counts
    train_pairs = train.groupby(['user_id', 'product_id'], as_index=False)['Quantity'].sum()
    test_pairs = test.groupby(['user_id', 'product_id'], as_index=False)['Quantity'].sum()

    train_users = set(train_pairs['user_id'].unique())
    train_items = sorted(train_pairs['product_id'].unique())
    item_idx = {p: i for i, p in enumerate(train_items)}
    user_list = sorted(train_users)
    user_idx = {u: i for i, u in enumerate(user_list)}

    # Filter test to users & items seen in train (or evaluate cold-start separately)
    test_by_user = {}
    for row in test_pairs.itertuples(index=False):
        if row.user_id in train_users:
            test_by_user.setdefault(row.user_id, set()).add(row.product_id)

    # Popularity (Bestseller baseline) on train
    pop_counts = train_pairs.groupby('product_id')['user_id'].nunique().reindex(train_items, fill_value=0).to_numpy(float)
    pop_order = np.argsort(-pop_counts)

    # Item-to-Item Collaborative Filtering on sparse binary/log-qty purchase matrix
    from scipy.sparse import csr_matrix, diags
    rows = [user_idx[u] for u in train_pairs['user_id']]
    cols = [item_idx[p] for p in train_pairs['product_id']]
    vals = np.log1p(train_pairs['Quantity'].to_numpy(float))
    mat = csr_matrix((vals, (rows, cols)), shape=(len(user_list), len(train_items)))

    item_mat = mat.T.tocsr()
    norms = np.sqrt(np.asarray(item_mat.multiply(item_mat).sum(axis=1)).ravel())
    norm_item_mat = diags(np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)) @ item_mat
    # Compute item-item similarity matrix (approx 3600x3600 -> fast in scipy)
    sim_mat = (norm_item_mat @ norm_item_mat.T).tocsr()
    sim_mat.setdiag(0.0)
    sim_mat.eliminate_zeros()

    pop_prec, pop_hit = [], []
    icf_prec, icf_hit = [], []

    for uid, rel_items in test_by_user.items():
        u = user_idx[uid]
        seen = set(mat.getrow(u).indices)

        # Bestseller baseline excluding already purchased in train
        bestseller_recs = []
        for idx in pop_order:
            if idx not in seen:
                bestseller_recs.append(train_items[idx])
                if len(bestseller_recs) == k:
                    break
        hits_pop = len(set(bestseller_recs) & rel_items)
        pop_prec.append(hits_pop / k)
        pop_hit.append(1.0 if hits_pop > 0 else 0.0)

        # Item-to-item CF scores: user_vec @ sim_mat
        u_vec = mat.getrow(u)
        scores = np.asarray((u_vec @ sim_mat).toarray()).ravel()
        if seen:
            scores[list(seen)] = -1.0
        top_idx = np.argpartition(-scores, k)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        icf_recs = [train_items[idx] for idx in top_idx if scores[idx] > 0]
        if len(icf_recs) < k:
            used = set(icf_recs)
            for idx in pop_order:
                pid = train_items[idx]
                if idx not in seen and pid not in used:
                    icf_recs.append(pid)
                    used.add(pid)
                    if len(icf_recs) == k:
                        break
        hits_icf = len(set(icf_recs) & rel_items)
        icf_prec.append(hits_icf / k)
        icf_hit.append(1.0 if hits_icf > 0 else 0.0)

    return {
        'dataset': 'UCI Online Retail',
        'total_raw_rows': int(len(clean)),
        'train_rows': int(len(train)),
        'test_rows': int(len(test)),
        'cutoff_date': str(cutoff.date()),
        'evaluated_users': len(test_by_user),
        'k': k,
        'models': [
            {
                'method': 'popularity',
                'label': 'Bestseller baseline (Popularity)',
                'precision_at_k': round(float(np.mean(pop_prec)), 4),
                'hit_rate_at_k': round(float(np.mean(pop_hit)), 4),
            },
            {
                'method': 'item_collaborative',
                'label': 'Item-to-item collaborative filtering',
                'precision_at_k': round(float(np.mean(icf_prec)), 4),
                'hit_rate_at_k': round(float(np.mean(icf_hit)), 4),
            },
        ],
    }


def main():
    xlsx_path = download_uci()
    print('Reading Online Retail.xlsx ...')
    df = pd.read_excel(xlsx_path, dtype={'InvoiceNo': str, 'StockCode': str, 'CustomerID': str})
    raw_rows = len(df)
    df = df.dropna(subset=['CustomerID', 'Description', 'StockCode']).copy()
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['user_id'] = 'C' + df['CustomerID'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    df['product_id'] = df['StockCode'].astype(str).str.strip()
    df['Description'] = df['Description'].astype(str).str.strip().str.title()

    print(f'Raw rows: {raw_rows:,} | Clean purchase rows: {len(df):,}')
    eval_report = evaluate_time_split(df, k=10)
    eval_report['original_raw_rows'] = raw_rows
    (ROOT / 'data' / 'uci_evaluation.json').write_text(json.dumps(eval_report, indent=2), encoding='utf-8')
    print('Time-split Evaluation:', json.dumps(eval_report, indent=2))

    # Build compact bundled sample from top 40 customers & top 100 products for GitHub/Vercel
    top_users = df.groupby('user_id')['product_id'].nunique().sort_values(ascending=False).head(40).index
    sub = df[df['user_id'].isin(top_users)]
    top_items = sub.groupby('product_id')['user_id'].nunique().sort_values(ascending=False).head(100).index
    sub = sub[sub['product_id'].isin(top_items)]

    agg = sub.groupby(['user_id', 'product_id'], as_index=False)['Quantity'].sum()
    # Map purchase quantity to 1.0 - 5.0 implicit preference score
    agg['rating'] = np.round(np.clip(1.0 + np.log1p(agg['Quantity']), 1.0, 5.0), 1)
    ratings_out = agg[['user_id', 'product_id', 'rating']].sort_values(['user_id', 'product_id'])

    prod_names = sub.groupby('product_id')['Description'].first().reindex(sorted(ratings_out['product_id'].unique()))
    products_out = pd.DataFrame({
        'product_id': prod_names.index,
        'name': prod_names.values,
        'category': [infer_category(n) for n in prod_names.values],
    })

    # Seed realistic cart & wishlist examples from the first 10 customers' top products
    act_rows = []
    for i, uid in enumerate(sorted(ratings_out['user_id'].unique())[:12]):
        u_items = ratings_out[ratings_out['user_id'] == uid]['product_id'].tolist()
        if len(u_items) >= 2:
            act_rows.append({'user_id': uid, 'product_id': u_items[0], 'kind': 'cart'})
            act_rows.append({'user_id': uid, 'product_id': u_items[1], 'kind': 'wishlist'})
    activity_out = pd.DataFrame(act_rows)

    ratings_csv = ratings_out.to_csv(index=False)
    products_csv = products_out.to_csv(index=False)
    activity_csv = activity_out.to_csv(index=False)
    info_obj = {
        'name': 'UCI Online Retail (curated sample)',
        'source': 'UCI Machine Learning Repository — Online Retail (~541,909 raw transactions; top 40 customers & 100 products bundled).',
        'synthetic': False,
        'total_raw_transactions': raw_rows,
        'customers': int(ratings_out['user_id'].nunique()),
        'products': int(products_out['product_id'].nunique()),
        'ratings': int(len(ratings_out)),
        'sample_activity': 'Sample cart and wishlist entries derived from customer baskets; editable in the app.',
    }
    info_json = json.dumps(info_obj, indent=2)

    (ROOT / 'data' / 'ratings.csv').write_text(ratings_csv, encoding='utf-8')
    (ROOT / 'data' / 'products.csv').write_text(products_csv, encoding='utf-8')
    (ROOT / 'data' / 'activity.csv').write_text(activity_csv, encoding='utf-8')
    (ROOT / 'data' / 'dataset_info.json').write_text(info_json, encoding='utf-8')

    embedded = (
        '"""Bundled UCI Online Retail sample strings for serverless deployment without filesystem data/."""\n\n'
        f'DEFAULT_RATINGS_CSV = {ratings_csv!r}\n\n'
        f'DEFAULT_PRODUCTS_CSV = {products_csv!r}\n\n'
        f'DEFAULT_ACTIVITY_CSV = {activity_csv!r}\n\n'
        f'DEFAULT_INFO_JSON = {info_json!r}\n'
    )
    (ROOT / 'backend' / 'embedded_data.py').write_text(embedded, encoding='utf-8')
    print(f"Updated bundled UCI sample: {info_obj['customers']} customers, {info_obj['products']} products, {info_obj['ratings']} ratings.")


if __name__ == '__main__':
    main()
