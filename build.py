import pandas as pd
import numpy as np
import pickle
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ==========================================
# 1. LOAD AND CLEAN DATA
# ==========================================
print("🔄 Loading Data...")
file_path = r"C:\Users\Hp\Documents\VII SEM CSDS\olist-analytics\notebooks\cleaned_dataset_week3.csv"
df = pd.read_csv(file_path)

# --- FIX: Robust Date Parsing ---
print("   Parsing dates...")
# 'coerce' turns unparseable dates into NaT (Not a Time) so it doesn't crash
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'], errors='coerce')

# Drop any rows where the date failed to parse (usually 0-1 rows)
df = df.dropna(subset=['order_purchase_timestamp'])

# Deduplicate
df_clean = df.drop_duplicates(subset=['order_id', 'product_id', 'customer_unique_id'])
print(f"   Data cleaned: {len(df_clean)} unique transactions loaded.")

# ==========================================
# 2. BUILD SELLER TRUST SCORE
# ==========================================
print("🏆 Building Seller Trust Scores...")

# Normalize 'is_late'
if df_clean['is_late'].dtype == 'O': 
    df_clean['is_late'] = df_clean['is_late'].map({'TRUE': 1, 'FALSE': 0, 'True': 1, 'False': 0})

seller_stats = df_clean.groupby('seller_id').agg({
    'review_score': 'mean',
    'delivery_time_days': 'mean',
    'is_late': 'mean',
    'order_id': 'count'
}).rename(columns={'order_id': 'total_orders'})

# Trust Formula
seller_stats['trust_score'] = (
    (seller_stats['review_score'] / 5.0 * 0.5) + 
    ((1 - seller_stats['is_late']) * 0.2) +
    (1 / (1 + seller_stats['delivery_time_days'] * 0.1) * 0.3) 
) * 5.0

seller_stats.to_pickle('seller_trust_data.pkl')
print("   ✅ Seller Trust Data Saved.")

# ==========================================
# 3. BUILD PANDAS RECOMMENDER
# ==========================================
print("📊 Building Product Analytics Engine...")

product_stats = df_clean.groupby('product_id').agg({
    'review_score': 'mean',
    'order_id': 'count',
    'product_category_name_english': 'first',
    'seller_id': 'first'
}).rename(columns={'order_id': 'sales_count', 'review_score': 'avg_rating'})

product_stats = product_stats[product_stats['sales_count'] > 0]
product_stats.to_pickle('product_engine.pkl')
print("   ✅ Product Analytics Engine Saved.")

# ==========================================
# 4. TRAIN TIME SERIES FORECAST
# ==========================================
print("⏳ Training Delivery Forecast...")

ts_data = df_clean.set_index('order_purchase_timestamp')['delivery_time_days'].resample('W').mean().interpolate()

try:
    model = ExponentialSmoothing(ts_data, seasonal='add', seasonal_periods=52, trend='add').fit()
except:
    model = ExponentialSmoothing(ts_data, trend='add').fit()

forecast_values = model.forecast(12)
forecast_df = pd.DataFrame({'forecast_days': forecast_values})
forecast_df.to_csv('delivery_forecast.csv')

print("   ✅ Forecast Saved.")
print("\n🚀 SUCCESS! Run 'streamlit run app.py' now.")