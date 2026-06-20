"""
SmartDrive-AI Model Training Pipeline
Trains multiple regression models and exports the best performer.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Add project root directory to path for package resolution
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import load_and_preprocess

def train_models(X_train, X_test, y_train, y_test):
    """
    Train regression models, compare performance metrics, 
    and track the overall best performer.
    """
    print("🚀 Training SmartDrive-AI Regression Models...")

    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree Regressor': DecisionTreeRegressor(random_state=42, max_depth=10),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    }
    
    results = {}
    best_model = None
    best_r2 = -np.inf
    best_name = None

    for name, model in models.items():
        print(f"   🔄 Fitting {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate performance statistics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        results[name] = {
            'R2 Score': r2,
            'MAE': mae,
            'RMSE': rmse
        }
        
        # Track top performer
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_name = name

    # Persist the absolute best performing machine learning model asset
    os.makedirs('models', exist_ok=True)
    best_save_path = 'models/random_forest_model.pkl'
    joblib.dump(best_model, best_save_path)
    print(f"✅ Production Model Saved: {best_save_path} ({best_name})")

    # Format evaluation summary console layout
    results_df = pd.DataFrame(results).T.sort_values(by='R2 Score', ascending=False)
    
    print("\n" + "="*60)
    print("📊 MODEL PERFORMANCE EVALUATION COMPARISON")
    print("="*60)
    print(results_df.to_string())
    print("="*60)
    print(f"🏆 System Selected Champion: {best_name} (R² = {best_r2:.4f})\n")
    
    return results_df, best_model, best_name


if __name__ == "__main__":
    print("🔄 Starting Model Training Execution Framework...\n")
    try:
        # Pull preprocessed sets from our optimized data preprocessing layer
        X_train, X_test, y_train, y_test, preprocessor, df = load_and_preprocess()
        
        # Run comparison and train models
        results_df, best_model, best_name = train_models(X_train, X_test, y_train, y_test)
        print("✅ Model training lifecycle completed successfully.")
        
    except Exception as e:
        print(f"❌ Error encountered during pipeline execution: {e}")