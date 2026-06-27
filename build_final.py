import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from collections import Counter
import re
import pickle

# --- 1. LOAD & CLEAN ---
print("1. Loading Data...")
# Use your specific path
df = pd.read_csv(r"C:\Users\Hp\Downloads\preprocessed_data_week2.csv")

# Fix Dates
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'], dayfirst=True)

# Filter out negative or zero delivery times (Data Cleaning)
original_count = len(df)
df = df[df['delivery_time_days'] > 0]
print(f"   Cleaned: Removed {original_count - len(df)} invalid rows.")

# --- 2. SENTIMENT ENGINE ---
print("2. Mining Sentiment Keywords...")
STOPWORDS = set(['de', 'a', 'o', 'que', 'e', 'do', 'da', 'em', 'um', 'para', 'com', 'nao', 'uma', 'os', 'no', 'se', 'na', 'por', 'mais', 'as', 'dos', 'como', 'mas', 'ao', 'ele', 'das', 'tem', 'seu', 'sua', 'ou', 'ser', 'quando', 'muito', 'nos', 'ja', 'eu', 'tambem', 'savan', 'produto', 'entregue', 'loja', 'compra', 'recomendo', 'vendedor', 'bom', 'bem', 'chegou', 'antes', 'prazo', 'dia', 'dias', 'comprei', 'recebi', 'duas', 'dois', 'veio'])

def extract_keywords(text_series):
    text = ' '.join(text_series.dropna().astype(str).tolist()).lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 3]
    most_common = Counter(words).most_common(3)
    return [w[0] for w in most_common]

product_sentiment = df.groupby('product_id').apply(
    lambda x: pd.Series({
        'positive_keywords': extract_keywords(x[x['review_score'] >= 4]['review_comment_message']),
        'negative_keywords': extract_keywords(x[x['review_score'] <= 2]['review_comment_message'])
    })
)

# --- 3. PRODUCT & SELLER STATS (REAL DATA AGGREGATION) ---
print("3. Aggregating Product/Seller Stats...")

product_stats = df.groupby('product_id').agg({
    'review_score': 'mean',
    'order_id': 'count',
    'product_category_name_english': 'first',
    'seller_id': 'first',
    'price': 'mean',
    'product_weight_g': 'mean' # Added weight for logistics context
}).rename(columns={'order_id': 'sales_count', 'review_score': 'real_rating'})

product_stats = product_stats.join(product_sentiment)
# Keep top 2000 products for the app
product_stats = product_stats.sort_values('sales_count', ascending=False).head(2000)

# Seller Trust Calculation
df['is_late'] = df['is_late'].astype(str).map({'True': 1, 'False': 0, 'TRUE': 1, 'FALSE': 0}).fillna(0)
seller_stats = df.groupby('seller_id').agg({
    'review_score': 'mean',
    'delivery_time_days': 'mean',
    'is_late': 'mean'
})
seller_stats['trust_score'] = (seller_stats['review_score'] * 0.6) + ((1 - seller_stats['is_late']) * 5 * 0.4)

# --- 4. STATE-BY-STATE FORECASTING ENGINE ---
print("4. Training Location-Based Models...")
state_forecasts = {}
states = df['customer_state'].unique()

for state in states:
    # Filter data for this state
    state_data = df[df['customer_state'] == state].set_index('order_purchase_timestamp')['delivery_time_days']
    
    # Resample to Weekly averages
    ts = state_data.resample('W').mean().interpolate()
    
    # Only train if we have enough data points
    if len(ts) > 10:
        try:
            # Train Holt-Winters Model for this specific state
            model = ExponentialSmoothing(ts, trend='add', seasonal=None).fit()
            # Forecast next 8 weeks
            pred = model.forecast(8)
            state_forecasts[state] = pred
        except:
            # Fallback to simple mean if model fails
            state_forecasts[state] = pd.Series([ts.mean()] * 8)
    else:
         state_forecasts[state] = pd.Series([state_data.mean()] * 8)

# Save the dictionary of forecasts
with open('state_forecasts.pkl', 'wb') as f:
    pickle.dump(state_forecasts, f)

# --- 5. SAVE OTHER ARTIFACTS ---
product_stats.to_pickle('product_engine.pkl')
seller_stats.to_pickle('seller_trust.pkl')

print("\n✅ BUILD COMPLETE. Real-time state models generated.")