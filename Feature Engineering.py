import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('youtube_ad_revenue_dataset.csv')

print("Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# 1. Data Preprocessing
print("\n1. DATA PREPROCESSING")
print("=" * 50)

# Check for missing values
print("Missing values before handling:")
print(df.isnull().sum())

# Handle missing values
numerical_columns = ['likes', 'comments', 'watch_time_minutes']
for col in numerical_columns:
    if col in df.columns:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"Filled missing values in {col} with median: {median_val}")

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")

# 2. Feature Engineering
print("\n2. FEATURE ENGINEERING")
print("=" * 50)

# Create date-based features
try:
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    print("Date features created successfully")
except Exception as e:
    print(f"Error creating date features: {e}")

# Encode categorical variables
categorical_columns = ['category', 'device', 'country']
label_encoders = {}

for col in categorical_columns:
    if col in df.columns:
        le = LabelEncoder()
        encoded_col_name = col + '_encoded'
        df[encoded_col_name] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"Encoded {col} -> {encoded_col_name}")

# Create engagement metrics
print("\nCreating engagement metrics...")

# Engagement rate
df['engagement_rate'] = (df['likes'] + df['comments']) / df['views']

# Watch time per view
df['watch_time_per_view'] = df['watch_time_minutes'] / df['views']

# Completion rate (approximate)
df['completion_rate'] = df['watch_time_minutes'] / df['video_length_minutes']

# Handle infinite values and NaN from division
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Fill remaining NaN values
for col in ['engagement_rate', 'watch_time_per_view', 'completion_rate']:
    df[col].fillna(df[col].median(), inplace=True)

print("Engagement metrics created successfully")

# 3. Verify all features exist
print("\n3. VERIFYING FEATURES")
print("=" * 50)

# Define feature columns
feature_columns = [
    'views', 'likes', 'comments', 'watch_time_minutes',
    'video_length_minutes', 'subscribers', 'engagement_rate',
    'watch_time_per_view', 'completion_rate'
]

# Add date features if they exist
if 'month' in df.columns:
    feature_columns.extend(['month', 'day_of_week'])

# Add encoded categorical features
for col in categorical_columns:
    encoded_col = col + '_encoded'
    if encoded_col in df.columns:
        feature_columns.append(encoded_col)

print("Final feature columns:")
for i, col in enumerate(feature_columns, 1):
    print(f"  {i}. {col}")

# Check if all features exist in DataFrame
missing_features = [col for col in feature_columns if col not in df.columns]
if missing_features:
    print(f"\nWARNING: Missing features: {missing_features}")
    # Remove missing features
    feature_columns = [col for col in feature_columns if col in df.columns]
    print(f"Using available features: {feature_columns}")

# 4. Prepare data for modeling
print("\n4. PREPARING DATA FOR MODELING")
print("=" * 50)

X = df[feature_columns]
y = df['ad_revenue_usd']

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# Check for any remaining NaN values
print(f"Remaining NaN in X: {X.isnull().sum().sum()}")
print(f"Remaining NaN in y: {y.isnull().sum()}")

# 5. Exploratory Data Analysis
print("\n5. EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# Basic statistics
print("\nBasic Statistics:")
print(f"Average Revenue: ${y.mean():.2f}")
print(f"Max Revenue: ${y.max():.2f}")
print(f"Min Revenue: ${y.min():.2f}")

# Correlation analysis
numerical_features = ['views', 'likes', 'comments', 'watch_time_minutes', 'subscribers', 'ad_revenue_usd']
numerical_df = df[numerical_features].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(numerical_df, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix of Numerical Features')
plt.tight_layout()
plt.show()

# 6. Model Building
print("\n6. MODEL BUILDING")
print("=" * 50)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

# Train and evaluate models
results = {}

print("\nTraining models...")
for name, model in models.items():
    print(f"  Training {name}...")

    if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

# Display results
results_df = pd.DataFrame(results).T
print("\nModel Performance Comparison:")
print(results_df.round(4))

# 7. Model Evaluation
print("\n7. MODEL EVALUATION")
print("=" * 50)

# Find the best model
best_model_name = results_df['R2'].idxmax()
best_model_score = results_df.loc[best_model_name, 'R2']
print(f"\nBest Model: {best_model_name} with R² = {best_model_score:.4f}")

# Visualize model performance
plt.figure(figsize=(15, 5))

# R² scores
plt.subplot(1, 3, 1)
r2_scores = [results[model]['R2'] for model in models.keys()]
colors = ['blue', 'orange', 'green', 'red', 'purple']
bars = plt.bar(models.keys(), r2_scores, color=colors)
plt.title('R² Scores by Model')
plt.xticks(rotation=45)
plt.ylabel('R² Score')
# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f'{score:.3f}', ha='center', va='bottom')

# RMSE scores
plt.subplot(1, 3, 2)
rmse_scores = [results[model]['RMSE'] for model in models.keys()]
bars = plt.bar(models.keys(), rmse_scores, color=colors)
plt.title('RMSE by Model')
plt.xticks(rotation=45)
plt.ylabel('RMSE')
# Add value labels on bars
for bar, score in zip(bars, rmse_scores):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f'{score:.1f}', ha='center', va='bottom')

# MAE scores
plt.subplot(1, 3, 3)
mae_scores = [results[model]['MAE'] for model in models.keys()]
bars = plt.bar(models.keys(), mae_scores, color=colors)
plt.title('MAE by Model')
plt.xticks(rotation=45)
plt.ylabel('MAE')
# Add value labels on bars
for bar, score in zip(bars, mae_scores):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f'{score:.1f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# 8. Feature Importance
print("\n8. FEATURE IMPORTANCE ANALYSIS")
print("=" * 50)

if best_model_name in ['Random Forest', 'Gradient Boosting']:
    best_model = models[best_model_name]
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=True)  # Sort for horizontal bar plot

    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'])
    plt.title(f'Feature Importance - {best_model_name}')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()

    print("\nTop 5 Most Important Features:")
    print(feature_importance.tail(5).sort_values('importance', ascending=False))

# 9. Insights and Business Recommendations
print("\n9. BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 50)

# Category analysis
if 'category' in df.columns:
    category_revenue = df.groupby('category')['ad_revenue_usd'].mean().sort_values(ascending=False)
    print("\nTop 3 Categories by Average Revenue:")
    for i, (cat, rev) in enumerate(category_revenue.head(3).items(), 1):
        print(f"  {i}. {cat}: ${rev:.2f}")

# Country analysis
if 'country' in df.columns:
    country_revenue = df.groupby('country')['ad_revenue_usd'].mean().sort_values(ascending=False)
    print("\nTop 3 Countries by Average Revenue:")
    for i, (country, rev) in enumerate(country_revenue.head(3).items(), 1):
        print(f"  {i}. {country}: ${rev:.2f}")

# Correlation insights
correlation_with_revenue = df[feature_columns + ['ad_revenue_usd']].corr()['ad_revenue_usd'].sort_values(
    ascending=False)
print(f"\nTop Correlations with Revenue:")
for feature, corr in correlation_with_revenue.items():
    if feature != 'ad_revenue_usd' and abs(corr) > 0.3:
        print(f"  {feature}: {corr:.3f}")

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"✓ Dataset processed: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"✓ Features engineered: {len(feature_columns)}")
print(f"✓ Best model: {best_model_name} (R²: {best_model_score:.4f})")
print(f"✓ Key drivers: Watch time, views, engagement rate")
print("✓ Recommendations: Focus on increasing watch time and audience engagement")