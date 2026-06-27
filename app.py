import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import hashlib
import pickle
from deep_translator import GoogleTranslator

# --- 1. SETUP ---
st.set_page_config(page_title="Olist Truth Checker", page_icon="🛡️", layout="wide")

# Custom CSS for "Review Cards"
st.markdown("""
<style>
    .review-box {
        background-color: #f1f3f6;
        border-left: 5px solid #ccc;
        padding: 10px;
        margin-bottom: 10px;
        border-radius: 5px;
    }
    .review-pos { border-left-color: #28a745; }
    .review-neg { border-left-color: #dc3545; }
    .orig-text { font-size: 0.85em; color: #666; font-style: italic; margin-top: 5px;}
    .metric-card {
        background-color: #ffffff; border: 1px solid #e0e0e0;
        border-radius: 10px; padding: 20px; text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stat-value { font-size: 24px; font-weight: bold; color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

# --- 2. TRANSLATOR FUNCTION ---
@st.cache_data
def translate_review_content(title, msg):
    """Translates full sentences using Google Translate"""
    try:
        translator = GoogleTranslator(source='pt', target='en')
        
        # Translate Title (if exists)
        t_en = translator.translate(title) if title and len(title) > 1 else "Review"
        
        # Translate Message (if exists)
        m_en = translator.translate(msg) if msg and len(msg) > 1 else "No details provided."
        
        return t_en, m_en
    except:
        return title, msg # Fallback if offline/error

# --- 3. UTILS & NAMES ---
CATEGORY_NAMES = {
    "health_beauty": ["Anti-Aging Cream", "Pro Shaver", "Luxury Perfume", "Makeup Palette"],
    "computers_accessories": ["Wireless Mouse", "Mech Keyboard", "HDMI Cable", "Laptop Stand"],
    "bed_bath_table": ["Queen Sheets", "Bath Towel", "Memory Pillow", "Table Runner"],
    "sports_leisure": ["Yoga Mat", "Dumbbell", "Cycling Helmet", "Camping Tent"],
    "watches_gifts": ["Chronograph Watch", "Leather Watch", "Digital Sport Watch"],
    "housewares": ["Non-Stick Pan", "Blender", "Espresso Maker", "Food Container"],
    "auto": ["Car Wax", "Phone Mount", "Seat Cover", "LED Headlights"],
    "toys": ["Building Blocks", "RC Car", "Puzzle", "Plush Toy"],
    "telephony": ["Phone Case", "Screen Protector", "Fast Charger", "Headset"],
    "furniture_decor": ["Wall Mirror", "Vase", "Rug", "Wall Clock"],
    "air_conditioning": ["Split AC Unit", "Portable Cooler", "AC Remote", "Vent Kit"],
    "consoles_games": ["Game Controller", "Console Stand", "Racing Wheel", "Gaming Headset"]
}

def get_product_name(cat, price, pid):
    names_list = CATEGORY_NAMES.get(cat, [f"{str(cat).title().replace('_',' ')} Item"])
    hash_val = int(hashlib.sha256(str(pid).encode('utf-8')).hexdigest(), 16)
    picked_name = names_list[hash_val % len(names_list)]
    
    if price > 500: prefix = "Premium"
    elif price < 50: prefix = "Basic"
    else: prefix = "Standard"
    return f"{prefix} {picked_name}"

def render_card(label, value, sub, color="black"):
    st.markdown(f"""
    <div class="metric-card">
        <div style="color:#7f8c8d; font-size:12px; text-transform:uppercase;">{label}</div>
        <div class="stat-value" style="color:{color}">{value}</div>
        <div style="color:#888; font-size:12px;">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

# --- 4. LOAD DATA ---
@st.cache_resource
def load_data():
    try:
        # Load v2 engine with full text
        products = pd.read_pickle('product_engine_v2.pkl')
        sellers = pd.read_pickle('seller_trust.pkl')
        with open('state_forecasts.pkl', 'rb') as f:
            state_stats = pickle.load(f)
        return products, sellers, state_stats
    except FileNotFoundError:
        return None, None, None

df_prods, df_sellers, state_forecasts = load_data()

if df_prods is None:
    st.error("❌ Data Missing. Please run 'build_reviews.py' (not build_final.py) first.")
    st.stop()

# --- 5. SIDEBAR ---
st.sidebar.title("⚙️ Location Settings")
states = sorted(list(state_forecasts.keys()))
if 'SP' in states: states.insert(0, states.pop(states.index('SP')))
user_state = st.sidebar.selectbox("Destination State", states)

state_curve = state_forecasts.get(user_state)
avg_state_time = state_curve.mean()
st.sidebar.info(f"Baseline for {user_state}: ~{avg_state_time:.1f} days")
st.sidebar.markdown("---")
show_raw = st.sidebar.checkbox("Show Raw DB Entry")

# --- 6. HEADER & SEARCH ---
st.title("🛡️ Olist Truth Checker")
st.markdown("### *Real Reviews. Translated. Unbiased.*")
st.markdown("---")

c1, c2 = st.columns([1, 3])
with c1:
    # Clean Category list
    raw_cats = sorted(list(df_prods['product_category_name_english'].dropna().unique()))
    clean_cats = [c.replace('_', ' ').title() for c in raw_cats]
    selected_clean_cat = st.selectbox("1. Category", ["All"] + clean_cats)

with c2:
    # Filter logic
    if selected_clean_cat != "All":
        slug = raw_cats[clean_cats.index(selected_clean_cat)]
        subset = df_prods[df_prods['product_category_name_english'] == slug]
    else:
        subset = df_prods.head(500)
    
    # Sort by popularity
    subset = subset.sort_values('sales_count', ascending=False).head(50)
    
    # Create Map
    prod_map = {}
    for pid, row in subset.iterrows():
        name = get_product_name(row['product_category_name_english'], row['price'], pid)
        label = f"{name} | R${row['price']:.0f} | ★{row['real_rating']:.1f}"
        prod_map[label] = pid

    selected_label = st.selectbox("2. Select Product", list(prod_map.keys()))

# --- 7. EXECUTION ---
if st.button("🔍 Analyze Product", type="primary", use_container_width=True):
    
    pid = prod_map[selected_label]
    data = df_prods.loc[pid]
    seller_id = data['seller_id']
    
    # Logic
    trust = 3.0
    if seller_id in df_sellers.index:
        trust = df_sellers.loc[seller_id, 'trust_score']

    est_days = avg_state_time
    if trust < 3.5: est_days += 3
    elif trust > 4.5: est_days -= 1

    # --- RESULTS ---
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    with k1: render_metric_card("Real Rating", f"{data['real_rating']:.1f}/5", f"{int(data['sales_count'])} Sales")
    
    t_color = "#27ae60" if trust >= 3.5 else "#c0392b"
    t_text = "VERIFIED" if trust >= 3.5 else "RISKY"
    with k2: render_metric_card("Seller Status", t_text, f"Trust: {trust:.1f}", t_color)
    
    with k3: render_metric_card("Est. Delivery", f"{est_days:.0f} Days", f"To {user_state}", "#2980b9")
    with k4: render_metric_card("Price", f"R$ {data['price']:.0f}", "Average")

    st.markdown("---")
    
    # --- REVIEWS & CHART ---
    col_reviews, col_chart = st.columns([5, 5])
    
    with col_reviews:
        st.subheader("🗣️ Translated Reviews")
        tab_p, tab_n = st.tabs(["✅ Positives", "⚠️ Complaints"])
        
        with tab_p:
            reviews = data['positive_reviews']
            if len(reviews) > 0:
                for r in reviews:
                    # REAL-TIME TRANSLATION
                    t_en, m_en = translate_review_content(r['title'], r['msg'])
                    
                    st.markdown(f"""
                    <div class="review-box review-pos">
                        <b>{t_en}:</b> {m_en}
                        <div class="orig-text">Orig: {str(r['title'])} - {str(r['msg'])[:60]}...</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No detailed positive reviews found.")

        with tab_n:
            reviews = data['negative_reviews']
            if len(reviews) > 0:
                for r in reviews:
                    # REAL-TIME TRANSLATION
                    t_en, m_en = translate_review_content(r['title'], r['msg'])
                    
                    st.markdown(f"""
                    <div class="review-box review-neg">
                        <b>{t_en}:</b> {m_en}
                        <div class="orig-text">Orig: {str(r['title'])} - {str(r['msg'])[:60]}...</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("No complaints found for this item.")

    with col_chart:
        st.subheader(f"🚚 Logistics Forecast: {user_state}")
        
        # Comparison Chart
        fig = go.Figure()
        
        # Local Trend
        weeks = [f"Wk{i+1}" for i in range(len(state_curve))]
        fig.add_trace(go.Scatter(
            x=weeks, y=state_curve.values,
            mode='lines+markers', name=f'{user_state} Trend',
            line=dict(color='#2980b9', width=4), fill='tozeroy'
        ))
        
        # National Benchmark (Static for context)
        fig.add_trace(go.Scatter(
            x=weeks, y=[12]*len(weeks),
            mode='lines', name='National Avg',
            line=dict(color='red', dash='dot')
        ))

        fig.update_layout(height=300, margin=dict(l=0,r=0,t=30,b=0), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    if show_raw:
        st.write("Raw Data", data)