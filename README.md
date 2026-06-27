# **Professional Problem Statement: E-Commerce Analytics Platform for Olist**

## **Problem Statement**  
Olist, a Brazilian e-commerce platform, needs an **end-to-end analytics solution** to improve business performance by leveraging data science techniques. The platform seeks to:  
1. **Understand customer behavior** through exploratory data analysis (EDA) and statistical testing.  
2. **Optimize logistics** by forecasting order demand using time series models.  
3. **Enhance product recommendations** using collaborative filtering and network analysis.  
4. **Extract insights from customer reviews** using NLP techniques.  
5. **Identify key sellers and bottlenecks** in the supply chain using graph-based centrality measures.  

This project will cover all **Course Learning Objectives (CLOs)** and **Course Outcomes (COs)** by implementing:  
✔ **Time Series Forecasting (CLO1, CO2, PAO7)**  
✔ **Network Analysis & Recommender Systems (CLO2, CO3, PAO5, PAO6)**  
✔ **Text Analytics (CLO3, CO4, PAO4)**  
✔ **Statistical Testing (CLO4, CO5, PAO3)**  
✔ **EDA & Sampling (CLO5, CO6, PAO1, PAO2, PAO8)**  

---

# **Solution Outline & Project Structure**  

## **1. Data Collection & Cleaning**  
✅ **Objective:** Ensure high-quality data for analysis (PAO1)  
✅ **Tasks:**  
- Handle missing values in `orders`, `customers`, and `reviews`.  
- Standardize geolocation data for sellers and customers.  
- Merge datasets into a unified structure (already done in previous steps).  

📌 **Covered CLOs:** 5, 6  
📌 **Covered COs:** CO6  

---

## **2. Exploratory Data Analysis (EDA)**  
✅ **Objective:** Identify trends, anomalies, and relationships (PAO2, PAO8)  
✅ **Tasks:**  
- **Univariate Analysis:** Distribution of order prices, freight costs, review scores.  
- **Bivariate Analysis:**  
  - Correlation between `price` and `freight_value`.  
  - Impact of `seller_state` on delivery time.  
- **Visualizations:**  
  - Heatmaps of order volume by state.  
  - Review score distribution.  

📌 **Covered CLOs:** 6  
📌 **Covered COs:** CO6  

---

## **3. Statistical & Hypothesis Testing**  
✅ **Objective:** Validate business decisions with data (PAO3, CO5)  
✅ **Tasks:**  
- **A/B Testing:**  
  - Does a higher `product_photos_qty` lead to better review scores? (t-test)  
  - Is there a difference in `payment_value` between states? (ANOVA)  
- **Confidence Intervals:**  
  - Estimate average delivery time with 95% CI.  

📌 **Covered CLOs:** 4, 5  
📌 **Covered COs:** CO5  

---

## **4. Text Analysis (NLP)**  
✅ **Objective:** Extract insights from customer reviews (PAO4, CO4)  
✅ **Tasks:**  
- **Sentiment Analysis:**  
  - Classify reviews as positive/negative using `review_score`.  
- **Topic Modeling (LDA/Gibbs Sampling):**  
  - Extract key themes from `review_comment_message`.  
- **Word Embeddings (Word2Vec):**  
  - Identify semantically related terms (e.g., "slow delivery" → "late").  

📌 **Covered CLOs:** 3  
📌 **Covered COs:** CO4  

---

## **5. Network & Recommender System**  
✅ **Objective:** Improve recommendations & identify key sellers (PAO5, PAO6, CO3)  
✅ **Tasks:**  
- **Network Analysis:**  
  - Build a seller-customer graph.  
  - Compute **PageRank** and **betweenness centrality** to find influential sellers.  
- **Recommender System:**  
  - Collaborative filtering (user-item matrix).  
  - Matrix factorization (SVD) for personalized recommendations.  

📌 **Covered CLOs:** 2  
📌 **Covered COs:** CO3  

---

## **6. Time Series Forecasting**  
✅ **Objective:** Predict future order demand (PAO7, CO2)  
✅ **Tasks:**  
- **Decomposition:**  
  - Identify trend/seasonality in `order_purchase_timestamp`.  
- **ARIMA/SARIMA:**  
  - Forecast daily orders.  
- **Autocorrelation (ACF/PACF):**  
  - Check for lag effects.  

📌 **Covered CLOs:** 1  
📌 **Covered COs:** CO2  

---

# **Project Structure**  

```
olist-analytics/  
├── data/  
│   ├── raw/ (original CSVs)  
│   └── processed/ (cleaned/merged data)  
├── notebooks/  
│   ├── 1_Data_Cleaning.ipynb  
│   ├── 2_EDA.ipynb  
│   ├── 3_Statistical_Tests.ipynb  
│   ├── 4_Text_Analysis.ipynb  
│   ├── 5_Network_Recommender.ipynb  
│   └── 6_Time_Series_Forecasting.ipynb  
├── src/  
│   ├── utils.py (helper functions)  
│   └── config.py (paths/constants)  
├── reports/  
│   ├── dashboards/ (Plotly/Power BI)  
│   └── insights.pdf (summary)  
├── requirements.txt  
├── .gitignore  
└── README.md  
```

---

# **Technical Setup**  

### **`requirements.txt`**  
```text
pandas>=1.3.0  
numpy>=1.21.0  
matplotlib>=3.4.0  
seaborn>=0.11.0  
scipy>=1.7.0  
statsmodels>=0.13.0  
scikit-learn>=1.0.0  
nltk>=3.6.0  
gensim>=4.0.0  
networkx>=2.6.0  
plotly>=5.0.0  
jupyter>=1.0.0  
pyarrow>=6.0.0  # For parquet  
tqdm>=4.62.0  # Progress bars  
```

### **`.gitignore`**  
```text
# Data  
data/processed/  
!data/processed/.gitkeep  

# Notebooks  
.ipynb_checkpoints  

# Environment  
.venv/  
env/  

# IDE  
.vscode/  
.idea/  
```

---
# **End-to-End E-Commerce Analytics Platform with Flask/Dash Application**

## **Enhanced Problem Statement with Application Development**
Olist requires not just an analytical solution but a **deployable web application** that allows business users to interact with insights. The platform will integrate:
- **Dynamic dashboards** for business intelligence
- **Interactive recommender system** for product suggestions
- **Forecasting interface** for demand planning
- **NLP-powered review analyzer**

## **Updated Solution Architecture**

### **1. Application Components**
| Component | Technology | Purpose |
|-----------|------------|---------|
| Backend API | Flask | Data processing & model serving |
| Frontend | Dash/Plotly | Interactive visualizations |
| Database | SQLite (lightweight) | Store processed data |
| Caching | Redis (optional) | Improve recommender performance |

### **2. Extended Project Structure**
```
olist-platform/
├── .gitignore
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── config/
│   ├── __init__.py
│   ├── settings.py
│   └── constants.py
├── data/
│   ├── raw/                   # Original datasets
│   │   ├── olist_*.csv
│   ├── processed/             # Cleaned/merged data
│   │   ├── master_dataset.parquet
│   └── models/                # Trained models
│       ├── recommender.joblib
│       └── forecast_model.pkl
├── notebooks/
│   ├── 1_EDA.ipynb
│   ├── 2_Statistical_Analysis.ipynb
│   ├── 3_NLP_Analysis.ipynb
│   ├── 4_Network_Analysis.ipynb
│   └── 5_Time_Series.ipynb
├── src/
│   ├── __init__.py
│   ├── data_pipeline/         # Data processing
│   │   ├── cleaning.py
│   │   └── feature_engineering.py
│   ├── models/                # ML modeling
│   │   ├── train_recommender.py
│   │   └── train_forecaster.py
│   └── utils/
│       ├── helpers.py
│       └── visualization.py
├── app/                      # Flask/Dash Application
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   ├── templates/
│   │   ├── base.html
│   │   └── dashboard.html
│   ├── routes/
│   │   ├── api.py            # REST endpoints
│   │   ├── dashboards.py      # Plotly Dash
│   │   └── auth.py           # Auth (optional)
│   ├── __init__.py
│   └── run.py                # App entrypoint
└── tests/
    ├── unit/
    └── integration/
```


## **Application Features Covering CLOs**

### **Feature 1: Dynamic EDA Dashboard (CLO6, CO6)**
```python
# Dash Implementation Example
@app.callback(
    Output('sales-heatmap', 'figure'),
    [Input('state-dropdown', 'value')]
)
def update_heatmap(selected_state):
    filtered_df = df[df['seller_state'] == selected_state]
    fig = px.density_heatmap(filtered_df, x='order_month', y='price')
    return fig
```

### **Feature 2: Recommender System UI (CLO2, CO3)**
```python
# Flask API Endpoint
@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = request.json['user_id']
    recs = model.predict(user_id)
    return jsonify(recs.to_dict())
```

### **Feature 3: Forecasting Interface (CLO1, CO2)**
```mermaid
sequenceDiagram
    User->>Frontend: Selects forecast horizon
    Frontend->>Backend: POST /forecast?months=3
    Backend->>Model: predict(n_periods=3)
    Model-->>Backend: JSON {dates, values}
    Backend-->>Frontend: Plotly graph
```

### **Feature 4: Review Sentiment Analyzer (CLO3, CO4)**
```python
# NLP Processing Route
@app.route('/analyze-review', methods=['POST'])
def analyze_review():
    text = request.json['text']
    sentiment = nlp_model.predict(text)
    topics = lda_model.get_topics(text)
    return jsonify({
        'sentiment': sentiment,
        'topics': topics
    })
```

## **Technical Enhancements**

### **Updated requirements.txt**
```text
# Application Stack
flask>=2.0.0
dash>=2.0.0
plotly>=5.0.0
gunicorn>=20.0.0

# Analytics Add-ons
dash-bootstrap-components>=1.0.0
flask-caching>=2.0.0
```

### **Dockerfile for Deployment**
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8050
CMD ["gunicorn", "--bind", "0.0.0.0:8050", "app:server"]
```

## **Workflow Integration**
1. **Development Phase**:
   - Jupyter notebooks for prototyping (as before)
   - Model training scripts in `/analytics`

2. **Productionization**:
   ```bash
   # Convert notebook to Flask route
   jupyter nbconvert --to script notebooks/4_Text_Analysis.ipynb
   python -m src.deploy.text_analyzer
   ```

3. **CI/CD Pipeline** (Bonus):
   ```yaml
   # .github/workflows/deploy.yml
   jobs:
     deploy:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v2
         - run: docker build -t olist-app .
         - run: docker run -d -p 8050:8050 olist-app
   ```

## **Validation Against Course Objectives**
| CLO | Implementation | Application Feature |
|-----|----------------|---------------------|
| CLO1 | ARIMA forecasting | Forecast dashboard |
| CLO2 | PageRank analysis | Seller network visualization |
| CLO3 | LDA topic modeling | Review insights panel |
| CLO4 | A/B testing module | Statistical test UI |
| CLO5 | Bootstrap sampling | Confidence interval calculator |
| CLO6 | Interactive EDA | Filterable heatmaps |

**Final Deliverables**:
1. Fully functional web application
2. API documentation (Swagger/Postman)
3. Deployment guide (Heroku/Docker)
4. Video demo of all features


