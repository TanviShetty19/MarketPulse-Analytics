# ============================================================================= 
# PA10: BUYER-SIDE RECOMMENDER APPLICATION
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, jsonify, session
import json
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class BuyerRecommenderApp:
    """
    Complete buyer-side recommender application with search, recommendations, and trust scores
    """
    
    def __init__(self, df, recommender):
        self.df = df
        self.recommender = recommender
        self.app = Flask(__name__)
        self.app.secret_key = 'buyer_recommender_secret_key'
        self.setup_routes()
        self.prepare_application_data()
    
    def prepare_application_data(self):
        """Prepare data specifically for buyer application"""
        print("🛍️ Preparing Buyer Application Data...")
        
        # Product catalog
        self.product_catalog = self.df.groupby('product_id').agg({
            'product_category_name_english': 'first',
            'price': 'mean',
            'review_score': 'mean',
            'seller_id': 'first',
            'product_weight_g': 'mean'
        }).reset_index()
        
        # Seller reliability scores
        self.seller_scores = self.df.groupby('seller_id').agg({
            'review_score': 'mean',
            'is_late': 'mean',
            'delivery_time_days': 'mean',
            'order_id': 'count'
        }).round(3)
        
        self.seller_scores['reliability_score'] = (
            self.seller_scores['review_score'] * 0.5 +
            (1 - self.seller_scores['is_late']) * 0.3 +
            (1 - (self.seller_scores['delivery_time_days'] / self.seller_scores['delivery_time_days'].max())) * 0.2
        )
        
        # Product sentiment scores (from PA6)
        if 'vader_score' in self.df.columns:
            product_sentiment = self.df.groupby('product_id').agg({
                'vader_score': 'mean',
                'review_score': 'mean'
            })
            product_sentiment['sentiment_score'] = (
                product_sentiment['vader_score'] * 0.6 +
                product_sentiment['review_score'] * 0.4
            )
            self.product_sentiment = product_sentiment
        else:
            # Fallback to review scores
            self.product_sentiment = self.df.groupby('product_id')['review_score'].mean()
        
        print("✅ Buyer application data prepared")
        print(f"   📦 Products: {len(self.product_catalog):,}")
        print(f"   🏪 Sellers: {len(self.seller_scores):,}")
    
    def setup_routes(self):
        """Setup all application routes for buyer experience"""
        
        @self.app.route('/')
        def home():
            """Home page with search and featured recommendations"""
            return render_template('index.html')
        
        @self.app.route('/search')
        def search_page():
            """Product search page"""
            query = request.args.get('q', '')
            return render_template('search.html', query=query)
        
        @self.app.route('/product/<product_id>')
        def product_detail(product_id):
            """Product detail page with recommendations"""
            return render_template('product.html', product_id=product_id)
        
        @self.app.route('/recommendations')
        def recommendations_page():
            """Personalized recommendations page"""
            user_id = session.get('user_id', 'default_user')
            return render_template('recommendations.html', user_id=user_id)
        
        # API Endpoints
        @self.app.route('/api/search')
        def api_search():
            """API for product search"""
            query = request.args.get('q', '').lower()
            category = request.args.get('category', '')
            min_price = request.args.get('min_price', 0, type=float)
            max_price = request.args.get('max_price', float('inf'), type=float)
            
            results = self.search_products(query, category, min_price, max_price)
            return jsonify(results)
        
        @self.app.route('/api/recommendations')
        def api_recommendations():
            """API for personalized recommendations"""
            user_id = request.args.get('user_id', 'default_user')
            n_recommendations = request.args.get('n', 10, type=int)
            
            recommendations = self.get_personalized_recommendations(user_id, n_recommendations)
            return jsonify(recommendations)
        
        @self.app.route('/api/product/<product_id>')
        def api_product_detail(product_id):
            """API for product details"""
            product_info = self.get_product_details(product_id)
            return jsonify(product_info)
        
        @self.app.route('/api/similar/<product_id>')
        def api_similar_products(product_id):
            """API for similar products"""
            similar = self.get_similar_products(product_id)
            return jsonify(similar)
        
        @self.app.route('/api/seller/<seller_id>')
        def api_seller_info(seller_id):
            """API for seller reliability information"""
            seller_info = self.get_seller_reliability(seller_id)
            return jsonify(seller_info)
    
    def search_products(self, query, category='', min_price=0, max_price=float('inf')):
        """Search products with filters"""
        try:
            # Filter products
            filtered_products = self.product_catalog.copy()
            
            # Apply category filter
            if category and category != 'all':
                filtered_products = filtered_products[
                    filtered_products['product_category_name_english'] == category
                ]
            
            # Apply price filter
            filtered_products = filtered_products[
                (filtered_products['price'] >= min_price) & 
                (filtered_products['price'] <= max_price)
            ]
            
            # Apply search query
            if query:
                # Search in product IDs and categories
                matching_products = filtered_products[
                    filtered_products['product_id'].str.contains(query, case=False, na=False) |
                    filtered_products['product_category_name_english'].str.contains(query, case=False, na=False)
                ]
            else:
                matching_products = filtered_products
            
            # Enhance with additional data
            results = []
            for _, product in matching_products.head(50).iterrows():  # Limit results
                product_id = product['product_id']
                
                # Get seller info
                seller_id = product['seller_id']
                seller_score = self.seller_scores.loc[seller_id]['reliability_score'] if seller_id in self.seller_scores.index else 0.5
                
                # Get sentiment score
                sentiment = self.product_sentiment.loc[product_id]['sentiment_score'] if product_id in self.product_sentiment.index else product['review_score']
                
                result = {
                    'product_id': product_id,
                    'name': f"Product {product_id[:8]}...",
                    'category': product['product_category_name_english'],
                    'price': round(product['price'], 2),
                    'rating': round(product['review_score'], 1),
                    'seller_score': round(seller_score, 2),
                    'sentiment_score': round(sentiment, 2),
                    'trust_score': self.calculate_trust_score(product['review_score'], seller_score, sentiment)
                }
                results.append(result)
            
            # Sort by trust score (descending)
            results.sort(key=lambda x: x['trust_score'], reverse=True)
            
            return {
                'query': query,
                'results': results[:20],  # Return top 20
                'total_results': len(results),
                'filters': {
                    'category': category,
                    'min_price': min_price,
                    'max_price': max_price
                }
            }
            
        except Exception as e:
            return {'error': str(e), 'results': [], 'total_results': 0}
    
    def calculate_trust_score(self, rating, seller_score, sentiment):
        """Calculate overall trust score for a product"""
        trust_score = (
            rating * 0.4 +           # Product rating 40%
            seller_score * 0.3 +     # Seller reliability 30%
            sentiment * 0.3          # Review sentiment 30%
        )
        return round(trust_score * 20, 1)  # Scale to 0-10
    
    def get_personalized_recommendations(self, user_id, n_recommendations=10):
        """Get personalized recommendations for a user"""
        try:
            # Use the recommender system from PA8
            if hasattr(self.recommender, 'get_user_recommendations_final'):
                recommendations = self.recommender.get_user_recommendations_final(user_id, n_recommendations)
            else:
                # Fallback to popular items
                recommendations = self.get_popular_recommendations(n_recommendations)
            
            # Enhance recommendations with product details
            enhanced_recs = []
            for rec in recommendations:
                if isinstance(rec, dict) and 'product_id' in rec:
                    product_id = rec['product_id']
                    product_details = self.get_product_details(product_id)
                    
                    enhanced_rec = {
                        'product_id': product_id,
                        'name': f"Product {product_id[:8]}...",
                        'category': product_details.get('category', 'Unknown'),
                        'price': product_details.get('price', 0),
                        'rating': product_details.get('rating', 0),
                        'seller_score': product_details.get('seller_score', 0.5),
                        'trust_score': product_details.get('trust_score', 5),
                        'recommendation_score': rec.get('popularity_score', rec.get('similarity_score', 0.5)),
                        'reason': self.get_recommendation_reason(rec)
                    }
                    enhanced_recs.append(enhanced_rec)
            
            return {
                'user_id': user_id,
                'recommendations': enhanced_recs,
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {'error': str(e), 'recommendations': []}
    
    def get_popular_recommendations(self, n_recommendations=10):
        """Get popular products as fallback recommendations"""
        try:
            # Get popular products based on review count and rating
            product_popularity = self.df.groupby('product_id').agg({
                'order_id': 'count',
                'review_score': 'mean'
            })
            product_popularity['popularity_score'] = (
                product_popularity['order_id'] * 0.7 +
                product_popularity['review_score'] * 0.3
            )
            
            popular_products = product_popularity.nlargest(n_recommendations, 'popularity_score')
            
            recommendations = []
            for product_id, row in popular_products.iterrows():
                recommendations.append({
                    'product_id': product_id,
                    'popularity_score': row['popularity_score']
                })
            
            return recommendations
            
        except Exception as e:
            return []
    
    def get_recommendation_reason(self, recommendation):
        """Generate human-readable reason for recommendation"""
        score = recommendation.get('popularity_score', recommendation.get('similarity_score', 0))
        
        if score > 0.8:
            return "Highly popular among buyers like you"
        elif score > 0.6:
            return "Frequently purchased with your favorite items"
        elif score > 0.4:
            return "Matches your shopping preferences"
        else:
            return "You might be interested in this"
    
    def get_product_details(self, product_id):
        """Get detailed information about a product"""
        try:
            # Basic product info
            product_data = self.product_catalog[self.product_catalog['product_id'] == product_id].iloc[0]
            seller_id = product_data['seller_id']
            
            # Seller reliability
            seller_score = self.seller_scores.loc[seller_id]['reliability_score'] if seller_id in self.seller_scores.index else 0.5
            
            # Sentiment score
            if product_id in self.product_sentiment.index:
                sentiment = self.product_sentiment.loc[product_id]['sentiment_score'] if hasattr(self.product_sentiment.loc[product_id], '__len__') else self.product_sentiment.loc[product_id]
            else:
                sentiment = product_data['review_score']
            
            # Additional product stats
            product_stats = self.df[self.df['product_id'] == product_id].agg({
                'order_id': 'count',
                'review_score': 'mean',
                'price': ['mean', 'std']
            })
            
            details = {
                'product_id': product_id,
                'name': f"Product {product_id[:8]}...",
                'category': product_data['product_category_name_english'],
                'description': f"High-quality {product_data['product_category_name_english'].lower()} with excellent reviews",
                'price': round(product_data['price'], 2),
                'rating': round(product_data['review_score'], 1),
                'seller_id': seller_id,
                'seller_score': round(seller_score, 2),
                'sentiment_score': round(sentiment, 2),
                'trust_score': self.calculate_trust_score(product_data['review_score'], seller_score, sentiment),
                'total_orders': int(product_stats[('order_id', 'count')]),
                'price_consistency': round(product_stats[('price', 'std')], 2)
            }
            
            return details
            
        except Exception as e:
            return {'error': str(e), 'product_id': product_id}
    
    def get_similar_products(self, product_id, n_similar=8):
        """Get similar products based on various factors"""
        try:
            # Get current product details
            current_product = self.get_product_details(product_id)
            current_category = current_product.get('category', '')
            current_price = current_product.get('price', 0)
            
            # Find similar products in same category with similar price
            similar_products = self.product_catalog[
                (self.product_catalog['product_category_name_english'] == current_category) &
                (self.product_catalog['product_id'] != product_id)
            ].copy()
            
            # Calculate similarity score based on price difference and rating
            similar_products['price_diff'] = abs(similar_products['price'] - current_price)
            similar_products['similarity_score'] = (
                (1 - (similar_products['price_diff'] / similar_products['price_diff'].max())) * 0.6 +
                (similar_products['review_score'] / 5) * 0.4
            )
            
            # Get top similar products
            top_similar = similar_products.nlargest(n_similar, 'similarity_score')
            
            similar_results = []
            for _, product in top_similar.iterrows():
                product_details = self.get_product_details(product['product_id'])
                similar_results.append({
                    'product_id': product['product_id'],
                    'name': f"Product {product['product_id'][:8]}...",
                    'category': product['product_category_name_english'],
                    'price': round(product['price'], 2),
                    'rating': round(product['review_score'], 1),
                    'similarity_score': round(product['similarity_score'], 3),
                    'trust_score': product_details.get('trust_score', 5)
                })
            
            return {
                'original_product': product_id,
                'similar_products': similar_results
            }
            
        except Exception as e:
            return {'error': str(e), 'similar_products': []}
    
    def get_seller_reliability(self, seller_id):
        """Get seller reliability information"""
        try:
            if seller_id in self.seller_scores.index:
                seller_data = self.seller_scores.loc[seller_id]
                
                reliability_info = {
                    'seller_id': seller_id,
                    'reliability_score': round(seller_data['reliability_score'], 3),
                    'average_rating': round(seller_data['review_score'], 2),
                    'on_time_delivery_rate': round(1 - seller_data['is_late'], 3),
                    'average_delivery_days': round(seller_data['delivery_time_days'], 1),
                    'total_orders': int(seller_data['order_id']),
                    'trust_level': self.get_trust_level(seller_data['reliability_score'])
                }
                
                return reliability_info
            else:
                return {'error': 'Seller not found', 'seller_id': seller_id}
                
        except Exception as e:
            return {'error': str(e), 'seller_id': seller_id}
    
    def get_trust_level(self, reliability_score):
        """Convert reliability score to trust level"""
        if reliability_score >= 0.8:
            return "Excellent"
        elif reliability_score >= 0.7:
            return "Very Good"
        elif reliability_score >= 0.6:
            return "Good"
        elif reliability_score >= 0.5:
            return "Fair"
        else:
            return "Needs Improvement"
    
    def run_app(self, host='0.0.0.0', port=5000, debug=True):
        """Run the buyer recommender application"""
        print(f"🚀 Starting Buyer Recommender Application...")
        print(f"🛍️  Application URL: http://{host}:{port}")
        print(f"🔍 Search Interface: http://{host}:{port}/search")
        print(f"🎯 Recommendations: http://{host}:{port}/recommendations")
        print(f"🔧 API Documentation:")
        print(f"   • Search: http://{host}:{port}/api/search?q=query")
        print(f"   • Recommendations: http://{host}:{port}/api/recommendations?user_id=123")
        print(f"   • Product Details: http://{host}:{port}/api/product/PRODUCT_ID")
        print(f"   • Similar Products: http://{host}:{port}/api/similar/PRODUCT_ID")
        print(f"   • Seller Info: http://{host}:{port}/api/seller/SELLER_ID")
        
        self.app.run(host=host, port=port, debug=debug)

def create_buyer_templates():
    """
    Create HTML templates for the buyer application
    """
    print("\n🎨 Creating Buyer Application Templates...")
    
    # Create templates directory structure
    import os
    os.makedirs('templates', exist_ok=True)
    
    # Main index template
    index_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Buyer Recommender - Find Your Perfect Products</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f8f9fa; color: #333; }
            .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 2rem 0; }
            .container { max-width: 1200px; margin: 0 auto; padding: 0 20px; }
            .nav { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem; }
            .logo { font-size: 1.5rem; font-weight: bold; }
            .nav-links a { color: white; text-decoration: none; margin-left: 2rem; }
            .hero { text-align: center; padding: 3rem 0; }
            .hero h1 { font-size: 3rem; margin-bottom: 1rem; }
            .hero p { font-size: 1.2rem; opacity: 0.9; margin-bottom: 2rem; }
            .search-box { max-width: 600px; margin: 0 auto; }
            .search-input { width: 100%; padding: 1rem; border: none; border-radius: 50px; font-size: 1.1rem; }
            .features { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 2rem; margin: 4rem 0; }
            .feature-card { background: white; padding: 2rem; border-radius: 10px; box-shadow: 0 5px 15px rgba(0,0,0,0.1); text-align: center; }
            .feature-icon { font-size: 3rem; margin-bottom: 1rem; }
            .btn { display: inline-block; background: #667eea; color: white; padding: 0.8rem 2rem; border-radius: 50px; text-decoration: none; margin-top: 1rem; }
        </style>
    </head>
    <body>
        <div class="header">
            <div class="container">
                <div class="nav">
                    <div class="logo">🛍️ BuyerRecommender</div>
                    <div class="nav-links">
                        <a href="/">Home</a>
                        <a href="/search">Search</a>
                        <a href="/recommendations">My Recommendations</a>
                    </div>
                </div>
                <div class="hero">
                    <h1>Find Products You'll Love</h1>
                    <p>AI-powered recommendations with trust scores and seller reliability</p>
                    <div class="search-box">
                        <form action="/search" method="GET">
                            <input type="text" name="q" class="search-input" placeholder="Search for products, categories..." required>
                        </form>
                    </div>
                </div>
            </div>
        </div>

        <div class="container">
            <div class="features">
                <div class="feature-card">
                    <div class="feature-icon">🔍</div>
                    <h3>Smart Search</h3>
                    <p>Find products with advanced filtering and...
                    <p>Find products with advanced filtering and intelligent ranking based on trust scores.</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🤝</div>
                    <h3>Seller Reliability</h3>
                    <p>Know how trustworthy each seller is with our reliability and delivery performance scores.</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🎯</div>
                    <h3>Personalized Recommendations</h3>
                    <p>Get AI-powered recommendations tailored to your shopping behavior.</p>
                </div>
            </div>
        </div>
    </body>
    </html>
    """

    # Write index.html
    with open("templates/index.html", "w", encoding="utf-8") as f:
        f.write(index_html)

    # Continue with other templates (search, product, recommendations)
    search_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Search Products</title>
        <style>
            body { font-family: Arial, sans-serif; background: #f8f9fa; padding: 20px; }
            .container { max-width: 1000px; margin: auto; }
            .search-title { font-size: 2rem; margin-bottom: 1rem; }
            .product-list { margin-top: 2rem; }
            .product-card { background: white; padding: 1.5rem; border-radius: 8px; margin-bottom: 1rem;
                            box-shadow: 0 4px 10px rgba(0,0,0,0.1); display: flex; justify-content: space-between; }
            .product-name { font-weight: bold; font-size: 1.2rem; }
            .tag { background: #667eea; color: white; padding: 2px 8px; border-radius: 5px; font-size: 0.8rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="search-title">Search Results for: "{{ query }}"</div>
            <div id="results">Loading...</div>
        </div>

        <script>
            fetch(`/api/search?q={{ query }}`)
                .then(res => res.json())
                .then(data => {
                    const container = document.getElementById("results");
                    container.innerHTML = "";

                    data.results.forEach(p => {
                        container.innerHTML += `
                            <div class="product-card">
                                <div>
                                    <div class="product-name">${p.name}</div>
                                    <div>Category: ${p.category}</div>
                                    <div>Price: $${p.price}</div>
                                    <div>Rating: ${p.rating}</div>
                                </div>
                                <div>
                                    <span class="tag">Trust: ${p.trust_score}</span>
                                </div>
                            </div>
                        `;
                    });
                });
        </script>
    </body>
    </html>
    """

    with open("templates/search.html", "w", encoding="utf-8") as f:
        f.write(search_html)

    # Product details template
    product_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Product Details</title>
        <style>
            body { font-family: Arial, sans-serif; background: #f1f3f5; padding: 20px; }
            .container { max-width: 900px; margin: auto; }
            .card { background: white; padding: 2rem; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
            .title { font-size: 2rem; font-weight: bold; }
            .label { font-weight: bold; margin-top: 1rem; }
            .similar { margin-top: 3rem; }
            .similar-item { background: white; padding: 1rem; margin-bottom: 1rem; border-radius: 8px;
                            box-shadow: 0 3px 8px rgba(0,0,0,0.1); }
        </style>
    </head>
    <body>
        <div class="container">
            <div id="product-card" class="card">Loading product...</div>

            <div class="similar">
                <h2>Similar Products</h2>
                <div id="similar-list">Loading...</div>
            </div>
        </div>

        <script>
            const productId = "{{ product_id }}";

            fetch(`/api/product/${productId}`)
                .then(res => res.json())
                .then(p => {
                    document.getElementById("product-card").innerHTML = `
                        <div class="title">${p.name}</div>
                        <div class="label">Category:</div> ${p.category}
                        <div class="label">Price:</div> $${p.price}
                        <div class="label">Rating:</div> ${p.rating}
                        <div class="label">Trust Score:</div> ${p.trust_score}
                        <div class="label">Seller Reliability:</div> ${p.seller_score}
                        <div class="label">Total Orders:</div> ${p.total_orders}
                    `;
                });

            fetch(`/api/similar/${productId}`)
                .then(res => res.json())
                .then(data => {
                    const container = document.getElementById("similar-list");
                    container.innerHTML = "";
                    data.similar_products.forEach(s => {
                        container.innerHTML += `
                            <div class="similar-item">
                                <div><b>${s.name}</b></div>
                                <div>Price: $${s.price}</div>
                                <div>Rating: ${s.rating}</div>
                                <div>Similarity: ${s.similarity_score}</div>
                                <div>Trust: ${s.trust_score}</div>
                            </div>
                        `;
                    });
                });
        </script>
    </body>
    </html>
    """

    with open("templates/product.html", "w", encoding="utf-8") as f:
        f.write(product_html)

    # Recommendations template
    recommendations_html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Your Recommendations</title>
        <style>
            body { font-family: Arial, sans-serif; background: #f9fafb; padding: 20px; }
            .container { max-width: 1000px; margin: auto; }
            .rec-item { background: white; padding: 1.5rem; margin-bottom: 1rem; border-radius: 10px;
                        box-shadow: 0 3px 10px rgba(0,0,0,0.1); display: flex; justify-content: space-between; }
            .name { font-size: 1.3rem; font-weight: bold; }
            .reason { font-style: italic; color: #444; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Your Personalized Recommendations</h1>
            <div id="rec-list">Loading...</div>
        </div>

        <script>
            fetch(`/api/recommendations?user_id={{ user_id }}`)
                .then(res => res.json())
                .then(data => {
                    const container = document.getElementById("rec-list");
                    container.innerHTML = "";
                    data.recommendations.forEach(r => {
                        container.innerHTML += `
                            <div class="rec-item">
                                <div>
                                    <div class="name">${r.name}</div>
                                    <div>Category: ${r.category}</div>
                                    <div>Price: $${r.price}</div>
                                    <div>Rating: ${r.rating}</div>
                                    <div class="reason">${r.reason}</div>
                                </div>
                                <div>
                                    <div>Trust: ${r.trust_score}</div>
                                    <div>Score: ${r.recommendation_score}</div>
                                </div>
                            </div>
                        `;
                    });
                });
        </script>
    </body>
    </html>
    """

    with open("templates/recommendations.html", "w", encoding="utf-8") as f:
        f.write(recommendations_html)

    print("✅ All Buyer Application templates created successfully.")
# ================================
# START OF FLASK APPLICATION
# ================================

from flask import Flask, render_template, request, jsonify

app = Flask(__name__, template_folder="templates")

# ---------------------------------
# Load Database (Mock for Demo)
# ---------------------------------
import json

with open("database/products.json", "r", encoding="utf-8") as f:
    PRODUCTS = json.load(f)

with open("database/users.json", "r", encoding="utf-8") as f:
    USERS = json.load(f)

# ---------------------------------
# Home Page
# ---------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------------
# Search Page Route
# ---------------------------------
@app.route("/search")
def search_page():
    query = request.args.get("q", "")
    return render_template("search.html", query=query)


# ---------------------------------
# API: Search Products
# ---------------------------------
@app.route("/api/search")
def search_api():
    q = request.args.get("q", "").lower()

    results = []
    for p in PRODUCTS:
        if q in p["name"].lower() or q in p["category"].lower():
            results.append(p)

    return jsonify({"results": results})


# ---------------------------------
# Product Details Page
# ---------------------------------
@app.route("/product/<product_id>")
def product_page(product_id):
    return render_template("product.html", product_id=product_id)


# ---------------------------------
# API: Product Details
# ---------------------------------
@app.route("/api/product/<product_id>")
def product_api(product_id):
    for p in PRODUCTS:
        if str(p["id"]) == str(product_id):
            return jsonify(p)
    return jsonify({"error": "Product not found"}), 404


# ---------------------------------
# API: Similar Products
# ---------------------------------
@app.route("/api/similar/<product_id>")
def similar_api(product_id):

    # Find the target product
    target = None
    for p in PRODUCTS:
        if str(p["id"]) == str(product_id):
            target = p
            break

    if not target:
        return jsonify({"similar_products": []})

    target_category = target["category"]
    target_price = target["price"]

    similar = []
    for p in PRODUCTS:
        if p["id"] == target["id"]:
            continue

        score = 0

        # Category similarity
        if p["category"] == target_category:
            score += 0.6

        # Price similarity
        price_diff = abs(p["price"] - target_price)
        if price_diff <= 200:
            score += 0.3

        # Rating proximity
        if abs(p["rating"] - target["rating"]) <= 0.5:
            score += 0.1

        if score > 0:
            p_copy = p.copy()
            p_copy["similarity_score"] = round(score, 2)
            similar.append(p_copy)

    similar = sorted(similar, key=lambda x: x["similarity_score"], reverse=True)

    return jsonify({"similar_products": similar})


# ---------------------------------
# Recommendations Page
# ---------------------------------
@app.route("/recommendations")
def recommendations_page():
    user_id = request.args.get("user_id", "1")
    return render_template("recommendations.html", user_id=user_id)


# ---------------------------------
# API: Recommendations
# ---------------------------------
@app.route("/api/recommendations")
def recommendations_api():

    user_id = request.args.get("user_id", "1")

    # Find user
    user = None
    for u in USERS:
        if str(u["id"]) == str(user_id):
            user = u
            break

    if not user:
        return jsonify({"recommendations": []})

    fav_cat = user["favorite_category"]
    min_rating = user["min_rating"]

    rec = []
    for p in PRODUCTS:
        if p["category"] == fav_cat and p["rating"] >= min_rating:
            r = p.copy()
            r["reason"] = f"Matches your preference for {fav_cat} with good rating"
            r["recommendation_score"] = round((p["rating"] * 0.7) + (p["trust_score"] * 0.3), 2)
            rec.append(r)

    rec = sorted(rec, key=lambda x: x["recommendation_score"], reverse=True)

    return jsonify({"recommendations": rec})


# ---------------------------------
# Run Server
# ---------------------------------
if __name__ == "__main__":
    print("🚀 Buyer Application Running on http://127.0.0.1:5000/")
    app.run(debug=True)



