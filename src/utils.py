"""
Utility functions for SmartDrive-AI Valuation System
Reusable helper functions across the project.
"""

import pandas as pd
import joblib
import os
from datetime import datetime

def load_model(model_path='models/random_forest_model.pkl'):
    """Load the trained machine learning model safely"""
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded successfully from {model_path}")
        return model
    except FileNotFoundError:
        print(f"❌ Model not found at {model_path}")
        print("   Please run: python src/model_training.py")
        return None
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def load_preprocessor(path='models/preprocessor.pkl'):
    """Load the data preprocessor"""
    try:
        return joblib.load(path)
    except Exception:
        print("❌ Preprocessor not found. Please retrain the model.")
        return None


def save_plot(fig, filename, folder='screenshots'):
    """Save plotly or standalone matplotlib figure"""
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)
    
    if hasattr(fig, 'write_image'):
        fig.write_image(filepath)
    else:
        fig.savefig(filepath)
    
    print(f"✅ Plot saved: {filepath}")


def format_price(price):
    """Format numerical prices in Pakistani Rupees (Lacs/Crores) nicely"""
    if price >= 10000000:
        return f"Rs. {price/10000000:.2f} Crore"
    elif price >= 100000:
        return f"Rs. {price/100000:.1f} Lac"
    else:
        return f"Rs. {price:,.0f}"


def get_car_age(year):
    """Calculate car age based on current academic timeline year (2026)"""
    return 2026 - year


def validate_input(brand, model, engine_cc, fuel, transmission):
    """Basic structural input validation for user parameters"""
    warnings = []
    
    if engine_cc < 600 or engine_cc > 6000:
        warnings.append("Engine size seems highly unrealistic for the Pakistani domestic market.")
    
    small_cars = ['mehran', 'alto', 'cuore', 'mira']
    if any(car in model.lower() for car in small_cars) and engine_cc > 1200:
        warnings.append(f"Validation Notice: {model} traditionally carries a smaller engine displacement (~660cc - 1000cc).")
    
    return warnings


if __name__ == "__main__":
    print("✅ src/utils.py loaded and verified successfully.")