"""
data_prep.py
------------
Usage:
    python data_prep.py --events events.csv --items items.csv --outdir artifacts/

What it does:
 - Reads event-level interactions (click/cart/purchase) and item metadata.
 - Maps user_id and item_id to integer indices.
 - Aggregates event weights into an implicit user-item sparse matrix.
 - Builds TF-IDF text for items and saves item text CSV (for later TF-IDF fit).
 - Saves artifacts:
     artifacts/user_item.npz          -> CSR matrix (users x items)
     artifacts/items_clean.csv       -> items dataframe with index mapping
     artifacts/user_encoder.joblib    -> LabelEncoder for user_id
     artifacts/item_encoder.joblib    -> LabelEncoder for item_id
     artifacts/agg_events.csv         -> aggregated interactions (u_idx,i_idx,weight)
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sps
import joblib

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--events', required=True, help='Path to events CSV (user_id,item_id,event_type,timestamp)')
    p.add_argument('--items', required=True, help='Path to items CSV (item_id,title,description,category, seller_id?)')
    p.add_argument('--outdir', default='artifacts', help='Output directory for artifacts')
    return p.parse_args()

# event weighting: adjust to your business logic
EVENT_WEIGHTS = {
    'purchase': 3.0,
    'cart': 1.5,
    'add_to_cart': 1.5,
    'click': 1.0,
    'view': 0.8,
    'like': 1.0,
    'rating': 2.0  # if ratings present and you want to treat differently
}

def load_events(path):
    df = pd.read_csv(path)
    required = {'user_id','item_id','event_type','timestamp'}
    if not required.issubset(set(df.columns)):
        raise ValueError(f'Events CSV must contain columns: {required}')
    return df

def load_items(path):
    df = pd.read_csv(path)
    if 'item_id' not in df.columns:
        raise ValueError('Items CSV must contain item_id column')
    return df

def build_weights(events_df):
    # ensure consistent event_type
    events_df['event_type'] = events_df['event_type'].astype(str).str.lower()
    events_df['weight'] = events_df['event_type'].map(EVENT_WEIGHTS).fillna(1.0)
    return events_df

def encode_ids(events_df, items_df):
    # fit encoders on union of item ids in items_df and events_df to avoid missing items
    user_enc = LabelEncoder()
    item_enc = LabelEncoder()

    users = events_df['user_id'].unique()
    items = np.union1d(events_df['item_id'].unique(), items_df['item_id'].unique())

    user_enc.fit(users)
    item_enc.fit(items)

    events_df['u_idx'] = user_enc.transform(events_df['user_id'])
    events_df['i_idx'] = item_enc.transform(events_df['item_id'])

    # map items_df to i_idx; items not in encoder will be filtered
    items_df = items_df.copy()
    items_df = items_df[items_df['item_id'].isin(item_enc.classes_)]
    items_df['i_idx'] = item_enc.transform(items_df['item_id'])
    items_df = items_df.sort_values('i_idx').reset_index(drop=True)
    return events_df, items_df, user_enc, item_enc

def aggregate_interactions(events_df):
    agg = events_df.groupby(['u_idx','i_idx'], as_index=False)['weight'].sum()
    return agg

def build_sparse_matrix(agg_df, n_users, n_items):
    rows = agg_df['u_idx'].to_numpy().astype(np.int32)
    cols = agg_df['i_idx'].to_numpy().astype(np.int32)
    data = agg_df['weight'].to_numpy().astype(np.float32)
    mat = sps.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
    return mat

def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)

def save_artifacts(outdir, user_item_mat, items_df, user_enc, item_enc, agg_df):
    # user_item_mat: csr_matrix (n_users x n_items)
    sps.save_npz(os.path.join(outdir, 'user_item.npz'), user_item_mat)
    items_df.to_csv(os.path.join(outdir, 'items_clean.csv'), index=False)
    joblib.dump(user_enc, os.path.join(outdir, 'user_encoder.joblib'))
    joblib.dump(item_enc, os.path.join(outdir, 'item_encoder.joblib'))
    agg_df.to_csv(os.path.join(outdir, 'agg_events.csv'), index=False)
    print(f"[+] Saved artifacts to {outdir}")

def main():
    args = parse_args()
    ensure_outdir(args.outdir)
    print('[*] Loading data...')
    events = load_events(args.events)
    items = load_items(args.items)

    print('[*] Applying event weights...')
    events = build_weights(events)

    print('[*] Encoding IDs...')
    events, items_clean, user_enc, item_enc = encode_ids(events, items)

    n_users = events['u_idx'].nunique()
    n_items = len(item_enc.classes_)
    print(f'    Users: {n_users}, Items (encoder classes): {n_items}')

    print('[*] Aggregating interactions...')
    agg = aggregate_interactions(events)

    print('[*] Building sparse user-item matrix...')
    user_item = build_sparse_matrix(agg, n_users, n_items)

    print('[*] Saving artifacts...')
    save_artifacts(args.outdir, user_item, items_clean, user_enc, item_enc, agg)

if __name__ == '__main__':
    main()
