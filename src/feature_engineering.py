import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def calculate_mileage_per_year(mileage, car_age):
    """
    Calculate mileage per year ratio.
    Can accept single values or arrays/series.
    
    Args:
        mileage: Float or pandas Series of mileage values
        car_age: Float or pandas Series of car age values
        
    Returns:
        Float or pandas Series of mileage per year ratio
    """
    return mileage / (car_age + 1)  # avoid division by zero

def create_features(df):
    """
    Perform Feature Engineering
    Returns enhanced dataframe with new features
    """
    print("🔧 Performing Feature Engineering...")
    
    df = df.copy()
    
    # 1. Car Age (already created in preprocessing)
    # 2. Mileage per Year
    df['Mileage_Per_Year'] = calculate_mileage_per_year(df['Mileage'], df['Car_Age'])
    
    # 3. Price Category (for analysis only)
    df['Price_Category'] = pd.cut(df['Price'], 
                                  bins=[0, 500000, 1000000, 2000000, 5000000, np.inf],
                                  labels=['Budget', 'Economy', 'Mid-Range', 'Premium', 'Luxury'])
    
    # 4. Brand Popularity (optional)
    brand_counts = df['Brand'].value_counts()
    df['Brand_Popularity'] = df['Brand'].map(brand_counts)
    
    # 5. Age Group
    df['Age_Group'] = pd.cut(df['Car_Age'], 
                             bins=[0, 5, 10, 15, 20, np.inf],
                             labels=['New', 'Recent', 'Mature', 'Old', 'Classic'])
    
    print("✅ Feature Engineering completed. New features added:", 
          [col for col in df.columns if col not in ['Price', 'Brand', 'Model', 'Fuel Type', 'Transmission']])
    
    return df

if __name__ == "__main__":

    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data_preprocessing import load_and_preprocess
    
    _, _, _, _, _, df = load_and_preprocess()
    enhanced_df = create_features(df)
    enhanced_df.to_csv('data/enhanced_cars.csv', index=False)
    print("✅ Enhanced dataset saved as data/enhanced_cars.csv")