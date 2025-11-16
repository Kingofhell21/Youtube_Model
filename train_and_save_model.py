# train_and_save_model.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings

warnings.filterwarnings('ignore')


def train_and_save_model():
    # Load your dataset
    df = pd.read_csv('youtube_ad_revenue_dataset.csv')

    print("Training model...")

    # Preprocessing
    numerical_columns = ['likes', 'comments', 'watch_time_minutes']
    for col in numerical_columns:
        df[col].fillna(df[col].median(), inplace=True)

    # Feature Engineering
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek

    categorical_columns = ['category', 'device', 'country']
    label_encoders = {}

    for col in categorical_columns:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Create engagement metrics
    df['engagement_rate'] = (df['likes'] + df['comments']) / df['views']
    df['watch_time_per_view'] = df['watch_time_minutes'] / df['views']
    df['completion_rate'] = df['watch_time_minutes'] / df['video_length_minutes']

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in ['engagement_rate', 'watch_time_per_view', 'completion_rate']:
        df[col].fillna(df[col].median(), inplace=True)

    # Feature selection
    feature_columns = [
        'views', 'likes', 'comments', 'watch_time_minutes',
        'video_length_minutes', 'subscribers', 'engagement_rate',
        'watch_time_per_view', 'completion_rate', 'month', 'day_of_week',
        'category_encoded', 'device_encoded', 'country_encoded'
    ]

    X = df[feature_columns]
    y = df['ad_revenue_usd']

    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest (usually performs well for this type of data)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Model trained successfully!")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.2f}")

    # Save model and preprocessing objects
    joblib.dump(model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')

    print("Model and preprocessing objects saved successfully!")

    return model, scaler, label_encoders, r2


if __name__ == "__main__":
    train_and_save_model()