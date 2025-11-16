# youtube_revenue_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="YouTube Ad Revenue Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF0000;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #FF0000;
    }
    .feature-importance {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


def load_model_and_encoders():
    """Load the trained model and encoders"""
    try:
        model = joblib.load('best_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        return model, scaler, label_encoders
    except FileNotFoundError:
        st.error("Model files not found. Please train the model first.")
        return None, None, None


def predict_revenue(input_features, model, scaler, label_encoders):
    """Make prediction using the trained model"""
    try:
        # Scale features if using scaled model
        input_scaled = scaler.transform(input_features.reshape(1, -1))
        prediction = model.predict(input_scaled)[0]
        return prediction
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


def main():
    # Header
    st.markdown('<h1 class="main-header">🎬 YouTube Ad Revenue Predictor</h1>', unsafe_allow_html=True)

    # Load model and encoders
    model, scaler, label_encoders = load_model_and_encoders()

    if model is None:
        st.warning("Please run the model training script first to generate the required model files.")
        return

    # Create sidebar for user input
    st.sidebar.header("📋 Video Parameters")

    # Video metrics section
    st.sidebar.subheader("📊 Performance Metrics")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        views = st.number_input("Views", min_value=1000, max_value=10000000, value=10000, step=1000)
        likes = st.number_input("Likes", min_value=0, max_value=100000, value=1000, step=100)
        comments = st.number_input("Comments", min_value=0, max_value=50000, value=100, step=10)

    with col2:
        watch_time = st.number_input("Watch Time (minutes)", min_value=0.0, max_value=500000.0, value=1000.0,
                                     step=100.0)
        video_length = st.number_input("Video Length (minutes)", min_value=0.1, max_value=120.0, value=10.0, step=0.5)
        subscribers = st.number_input("Subscribers", min_value=0, max_value=10000000, value=10000, step=1000)

    # Content details section
    st.sidebar.subheader("🎯 Content Details")

    col3, col4 = st.sidebar.columns(2)

    with col3:
        if 'category' in label_encoders:
            category = st.selectbox("Category", options=label_encoders['category'].classes_)
        else:
            category = st.selectbox("Category",
                                    options=['Entertainment', 'Music', 'Gaming', 'Education', 'Tech', 'Lifestyle'])

    with col4:
        if 'device' in label_encoders:
            device = st.selectbox("Device", options=label_encoders['device'].classes_)
        else:
            device = st.selectbox("Device", options=['Mobile', 'Desktop', 'TV', 'Tablet'])

    if 'country' in label_encoders:
        country = st.sidebar.selectbox("Country", options=label_encoders['country'].classes_)
    else:
        country = st.sidebar.selectbox("Country", options=['US', 'UK', 'IN', 'CA', 'DE', 'AU'])

    # Calculate derived features
    engagement_rate = (likes + comments) / views if views > 0 else 0
    watch_time_per_view = watch_time / views if views > 0 else 0
    completion_rate = watch_time / video_length if video_length > 0 else 0

    # Encode categorical variables
    try:
        category_encoded = label_encoders['category'].transform([category])[0] if 'category' in label_encoders else 0
        device_encoded = label_encoders['device'].transform([device])[0] if 'device' in label_encoders else 0
        country_encoded = label_encoders['country'].transform([country])[0] if 'country' in label_encoders else 0
    except Exception as e:
        st.warning(f"Using default encoding due to: {e}")
        category_encoded, device_encoded, country_encoded = 0, 0, 0

    # Create feature array (match the training feature order)
    feature_columns = [
        'views', 'likes', 'comments', 'watch_time_minutes',
        'video_length_minutes', 'subscribers', 'engagement_rate',
        'watch_time_per_view', 'completion_rate', 'month', 'day_of_week',
        'category_encoded', 'device_encoded', 'country_encoded'
    ]

    # Use current month and day (or defaults)
    current_month = pd.Timestamp.now().month
    current_day = pd.Timestamp.now().dayofweek

    features = np.array([views, likes, comments, watch_time, video_length, subscribers,
                         engagement_rate, watch_time_per_view, completion_rate,
                         current_month, current_day, category_encoded, device_encoded, country_encoded])

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🎯 Revenue Prediction")

        if st.button("🚀 Predict Ad Revenue", use_container_width=True):
            with st.spinner("Calculating revenue prediction..."):
                prediction = predict_revenue(features, model, scaler, label_encoders)

                if prediction is not None:
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="color: #FF0000; margin-bottom: 1rem;">Predicted Ad Revenue</h2>
                        <h1 style="color: #00AA00; font-size: 3rem; margin: 0;">${prediction:,.2f}</h1>
                        <p style="color: #666; margin-top: 0.5rem;">Estimated earnings from this video</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Show confidence indicators
                    st.subheader("📈 Performance Indicators")

                    col_a, col_b, col_c = st.columns(3)

                    with col_a:
                        engagement_score = min(engagement_rate * 1000, 100)
                        st.metric("Engagement Score", f"{engagement_score:.1f}%")

                    with col_b:
                        completion_score = min(completion_rate * 100, 100)
                        st.metric("Completion Rate", f"{completion_score:.1f}%")

                    with col_c:
                        revenue_per_view = prediction / views if views > 0 else 0
                        st.metric("Revenue per View", f"${revenue_per_view:.4f}")

    with col2:
        st.subheader("📊 Quick Stats")

        # Display calculated metrics
        metrics_data = {
            'Metric': ['Engagement Rate', 'Watch Time/View', 'Completion Rate'],
            'Value': [f"{engagement_rate * 100:.2f}%", f"{watch_time_per_view:.3f} min",
                      f"{completion_rate * 100:.1f}%"]
        }

        metrics_df = pd.DataFrame(metrics_data)
        st.table(metrics_df)

        # Performance gauge
        st.subheader("🎯 Performance Gauge")

        # Simple gauge based on engagement
        engagement_level = "Low"
        if engagement_rate > 0.05:
            engagement_level = "Medium"
        if engagement_rate > 0.1:
            engagement_level = "High"
        if engagement_rate > 0.2:
            engagement_level = "Excellent"

        st.info(f"Current Engagement: **{engagement_level}**")

    # Feature Importance Section
    st.markdown("---")
    st.subheader("🔍 Feature Importance Analysis")

    col3, col4 = st.columns([3, 2])

    with col3:
        # Feature importance visualization (using sample data)
        feature_importance_data = {
            'Feature': ['Watch Time', 'Views', 'Subscribers', 'Engagement Rate', 'Likes',
                        'Country', 'Category', 'Comments', 'Device', 'Video Length'],
            'Importance': [0.25, 0.20, 0.15, 0.12, 0.08, 0.07, 0.06, 0.04, 0.02, 0.01]
        }

        importance_df = pd.DataFrame(feature_importance_data)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis', ax=ax)
        ax.set_title('Feature Importance in Revenue Prediction', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score')
        plt.tight_layout()
        st.pyplot(fig)

    with col4:
        st.markdown("""
        <div class="feature-importance">
            <h4>🎯 Key Drivers</h4>
            <ul>
                <li><b>Watch Time:</b> Most critical factor</li>
                <li><b>Views:</b> Direct ad impressions</li>
                <li><b>Subscribers:</b> Channel authority</li>
                <li><b>Engagement:</b> Audience quality</li>
                <li><b>Geography:</b> Market rates vary</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # Optimization tips
        st.subheader("💡 Optimization Tips")
        st.write("""
        - **Increase Watch Time**: Create compelling content
        - **Boost Engagement**: Encourage likes and comments
        - **Grow Subscribers**: Build loyal audience
        - **Target High-Value Markets**: Geographic optimization
        - **Optimize Length**: Balance content duration
        """)

    # Insights and Recommendations Section
    st.markdown("---")
    st.subheader("📈 Insights & Recommendations")

    col5, col6, col7 = st.columns(3)

    with col5:
        st.markdown("""
        ### 🎭 Category Performance
        - **Entertainment**: High volume, moderate RPM
        - **Tech**: High RPM, niche audience
        - **Gaming**: Strong engagement, loyal fans
        - **Education**: Steady growth, quality audience
        """)

    with col6:
        st.markdown("""
        ### 🌍 Geographic Insights
        - **US/UK**: Highest RPM rates
        - **CA/AU**: Strong performance
        - **DE**: Tech-focused, high value
        - **IN**: High volume, growing market
        """)

    with col7:
        st.markdown("""
        ### 📱 Device Strategy
        - **Mobile**: Highest usage, shorter sessions
        - **Desktop**: Longer sessions, higher engagement
        - **TV**: Premium experience, highest RPM
        - **Tablet**: Balanced performance
        """)

    # Performance Simulation
    st.markdown("---")
    st.subheader("🎮 Performance Simulator")

    sim_col1, sim_col2 = st.columns(2)

    with sim_col1:
        st.write("**Adjust metrics to see revenue impact:**")
        views_sim = st.slider("Views Simulation", 1000, 1000000, views, key="views_sim")
        engagement_sim = st.slider("Engagement Rate Simulation", 0.01, 0.5, float(engagement_rate), key="eng_sim")

    with sim_col2:
        if st.button("🔄 Simulate Revenue Impact"):
            # Simple simulation based on linear relationships
            base_revenue = prediction if prediction else 250.0
            views_impact = (views_sim / views) if views > 0 else 1
            engagement_impact = (engagement_sim / engagement_rate) if engagement_rate > 0 else 1

            simulated_revenue = base_revenue * views_impact * engagement_impact

            st.metric("Simulated Revenue", f"${simulated_revenue:,.2f}")
            st.write(f"Views Impact: {views_impact:.1f}x")
            st.write(f"Engagement Impact: {engagement_impact:.1f}x")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>YouTube Ad Revenue Predictor • Built with Streamlit • Data-driven insights for content creators</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()