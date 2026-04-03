import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def train_and_save_model():
    print("Loading data from movies.csv...")
    try:
        df = pd.read_csv('movies.csv')
    except FileNotFoundError:
        print("❌ 'movies.csv' not found. Please run 'generate_data.py' first.")
        return
        
    # Basic data cleaning
    df = df.dropna()
    print(f"Data shape after removing nulls: {df.shape}")
    
    # Feature Selection
    X = df[['genre', 'duration', 'votes', 'director', 'language', 'year']]
    y = df['rating']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessing
    # Categorical features need OneHotEncoding
    # Numeric features need Scaling (not strictly required for Linear Regression for prediction, but good practice)
    categorical_features = ['genre', 'director', 'language']
    numeric_features = ['duration', 'votes', 'year']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
        
    # Build pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LinearRegression())
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"Model trained successfully!")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Squared Error: {mse:.4f}")
    
    # Save model and metrics
    print("Saving model to 'model.joblib'...")
    joblib.dump(pipeline, 'model.joblib')
    
    with open('metrics.json', 'w') as f:
        json.dump({'r2_score': round(r2, 4), 'mse': round(mse, 4)}, f)
        
    print("✅ Model training and saving complete.")

if __name__ == "__main__":
    train_and_save_model()
