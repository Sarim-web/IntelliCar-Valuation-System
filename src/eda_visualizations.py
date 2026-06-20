"""
SmartDrive-AI EDA Visualizations Engine
Generates static diagnostic plots for reports and document presentations.
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Setup workspace roots
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def generate_eda_plots(data_path='data/cleaned_cars.csv'):
    """Generate standardized exploratory visual figures from the cleaned repository"""
    if not os.path.exists(data_path):
        print(f"❌ Cannot build graphics. Clean data target not found at: {data_path}")
        return

    df = pd.read_csv(data_path)
    os.makedirs('screenshots', exist_ok=True)
    print("📊 Compiling Exploratory Data Analysis Graphics into /screenshots ...")
    
    # 1. Distribution of Car Prices
    plt.figure(figsize=(10, 5))
    sns.histplot(df['Price'], bins=50, kde=True, color='#1E88E5')
    plt.title("Market Distribution of Car Prices", fontsize=14, fontweight='bold')
    plt.xlabel("Price (PKR)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("screenshots/price_distribution.png", dpi=150)
    plt.close()
    
    # 2. Top 10 Car Brands by Volume Representation
    plt.figure(figsize=(10, 5))
    brand_counts = df['Brand'].value_counts().head(10)
    sns.bar_plot = sns.barplot(x=brand_counts.values, y=brand_counts.index, hue=brand_counts.index, legend=False, palette='Blues_r')
    plt.title("Top 10 Represented Car Brands in Market", fontsize=14, fontweight='bold')
    plt.xlabel("Total Listings Available")
    plt.tight_layout()
    plt.savefig("screenshots/brand_market_volume.png", dpi=150)
    plt.close()
    
    # 3. Correlation Feature Heatmap Matrix
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=['number'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title("SmartDrive-AI Feature Correlation Matrix Heatmap", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("screenshots/correlation_heatmap.png", dpi=150)
    plt.close()
    
    # 4. Engine CC vs Price Trend
    plt.figure(figsize=(10, 5))
    sns.scatterplot(data=df, x='Engine', y='Price', alpha=0.5, color='#2E7D32')
    plt.title("Engine Displacement (CC) vs Market Price Value", fontsize=14, fontweight='bold')
    plt.xlabel("Engine Size (CC)")
    plt.ylabel("Price (PKR)")
    plt.tight_layout()
    plt.savefig("screenshots/engine_vs_price.png", dpi=150)
    plt.close()

    print("✅ EDA Visual Assets saved successfully inside the /screenshots directory.")


if __name__ == "__main__":
    generate_eda_plots()