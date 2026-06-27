import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import pickle

# --- 1. LOAD & CLEAN ---
print("1. Loading Data...")
# Update path if needed
df = pd.read_csv(r"C:\Users\Hp\Downloads\preprocessed_data_week2.csv")

# Date Fixes
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'], dayfirst=True)
df = df[df['delivery_time_days'] > 0] # Remove impossible deliveries
df = df[df['delivery_time_days'] < 100] # Remove extreme outliers

# --- 2. REVIEW EXTRACTION ENGINE ---
print("2. Extracting Top Reviews (this may take a minute)...")

# Fill NaNs to avoid errors
df['review_comment_title'] = df['review_comment_title'].fillna('')
df['review_comment_message'] = df['review_comment_message'].fillna('')

def get_top_reviews(sub_df):
    """Returns list of dicts with Title and Message for longest reviews"""
    # Calculate length to prioritize descriptive reviews over "Good" or "Ok"
    sub_df['text_len'] = sub_df['review_comment_message'].str.len()
    # Sort by length desc, take top 3
    top = sub_df.sort_values('text_len', ascending=False).head(3)
    
    reviews = []
    for _, row in top.iterrows():
        reviews.append({
            'title': row['review_comment_title'],
            'msg': row['review_comment_message']
        })
    return reviews

# Group by Product to find Positive (4-5 stars) and Negative (1-2 stars) examples
# This creates a database of actual user quotes
review_db = df.groupby('product_id').apply(
    lambda x: pd.Series({
        'positive_reviews': get_top_reviews(x[x['review_score'] >= 4]),
        'negative_reviews': get_top_reviews(x[x['review_score'] <= 2])
    })
)

# --- 3. STATS AGGREGATION ---
print("3. Calculating Scores...")

product_stats = df.groupby('product_id').agg({
    'review_score': 'mean',
    'order_id': 'count',
    'product_category_name_english': 'first',
    'seller_id': 'first',
    'price': 'mean'
}).rename(columns={'order_id': 'sales_count', 'review_score': 'real_rating'})

# Combine Stats with the Review Text Database
product_engine = product_stats.join(review_db)

# Keep top 2000 products to keep app fast
product_engine = product_engine.sort_values('sales_count', ascending=False).head(2000)

# Seller Trust
df['is_late'] = df['is_late'].astype(str).map({'True': 1, 'False': 0, 'TRUE': 1, 'FALSE': 0}).fillna(0)
seller_stats = df.groupby('seller_id').agg({'review_score': 'mean', 'delivery_time_days': 'mean', 'is_late': 'mean'})
seller_stats['trust_score'] = (seller_stats['review_score'] * 0.6) + ((1 - seller_stats['is_late']) * 5 * 0.4)

# --- 4. STATE FORECASTS ---
print("4. Forecasting...")
state_forecasts = {}
for state in df['customer_state'].unique():
    state_data = df[df['customer_state'] == state].set_index('order_purchase_timestamp')['delivery_time_days']
    ts = state_data.resample('W').mean().interpolate().fillna(method='bfill')
    
    if len(ts) > 4:
        try:
            model = ExponentialSmoothing(ts, trend=None, seasonal=None).fit()
            pred = model.forecast(12).clip(lower=1.0)
            state_forecasts[state] = pred
        except:
            state_forecasts[state] = pd.Series([ts.mean()] * 12)
    else:
        state_forecasts[state] = pd.Series([state_data.mean()] * 12)

# --- 5. SAVE ---
product_engine.to_pickle('product_engine_v2.pkl') # Note new name
seller_stats.to_pickle('seller_trust.pkl')
with open('state_forecasts.pkl', 'wb') as f:
    pickle.dump(state_forecasts, f)

print("\n✅ DONE. Review database created.")