import re
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def clean_price(price_str):
    """Clean PakWheels price string formats into numeric forms"""
    if pd.isna(price_str):
        return np.nan
    price_str = str(price_str).lower().replace(',', '').strip()
    price_str = re.sub(r'pkrs?\.?\s*', '', price_str)

    if 'lac' in price_str:
        match = re.search(r'(\d+(?:\.\d+)?)', price_str)
        return float(match.group(1)) * 100_000 if match else np.nan

    if 'cr' in price_str or 'crore' in price_str:
        match = re.search(r'(\d+(?:\.\d+)?)', price_str)
        return float(match.group(1)) * 10_000_000 if match else np.nan

    match = re.search(r'(\d+(?:\.\d+)?)', price_str)
    if not match:
        return np.nan
    value = float(match.group(1))
    return value * 100_000 if value <= 100 else value


def clean_mileage(mileage_str):
    """Extract standard numeric mileage integers"""
    if pd.isna(mileage_str):
        return np.nan
    mileage_str = str(mileage_str).lower().replace(',', '')
    digits = re.findall(r'\d+', mileage_str)
    return float(''.join(digits)) if digits else np.nan


def extract_brand_model(name):
    """Clean Brand and Model categorical attributes extraction"""
    if pd.isna(name):
        return 'Unknown', 'Standard'
    
    name = str(name).strip()
    tokens = name.split()
    brand = tokens[0].title() if tokens else 'Unknown'
    
    model_tokens = []
    for token in tokens[1:]:
        if re.fullmatch(r'\d{4}', token) or token.lower() in ['for', 'sale', 'model']:
            break
        model_tokens.append(token)
    
    model = ' '.join(model_tokens[:3]).title() if model_tokens else 'Standard'
    return brand, model


def apply_pakistan_realism(row):
    """Apply domain specific constraints to correct inconsistent user listing records"""
    brand = str(row['Brand']).lower()
    model = str(row['Model']).lower()
    engine = row['Engine']
    
    # Small Kei Cars & Economy Segment
    if any(x in model for x in ['mehran', 'alto', 'cuore', 'bolan', 'ravi', 'mira', 'hijet']):
        engine = min(int(engine), 1000)
        row['Transmission'] = 'Manual' if 'mehran' in model or 'ravi' in model else row['Transmission']
        
    # Suzuki Mid-tiers
    elif any(x in model for x in ['cultus', 'wagon r', 'swift']):
        engine = clip_value(engine, 1000, 1300)
        
    # Honda & Toyota Mid-size core options
    elif any(x in model for x in ['city', 'civic', 'corolla', 'yaris']):
        if engine < 1200:
            engine = 1300
        elif engine > 1800 and 'city' in model:
            engine = 1500
            
    # Changan Alsvin Specifics
    elif 'alsvin' in model:
        row['Fuel Type'] = 'Petrol'
        engine = clip_value(engine, 1300, 1500)
        
    # Chinese/Newer entrants cross-overs
    elif any(x in brand for x in ['haval', 'mg', 'proton']) and engine < 1500:
        engine = 1500
        
    # Fallback corrections
    if engine > 2500 and brand in ['suzuki', 'daihatsu']:
        engine = 1300
        
    row['Engine'] = engine
    return row


def clip_value(val, min_v, max_v):
    if val < min_v: return min_v
    if val > max_v: return max_v
    return val


def load_and_preprocess(data_path='data/pak_wheel.csv'):
    """Main clean executable preprocessing pipeline mapping data into standard structures"""
    print("🔄 Loading initial project data file...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing required base file structural dataset at {data_path}")

    df = pd.read_csv(data_path).drop_duplicates().copy()
    print(f"Original unique data volume size: {df.shape}")

    # Structural scrubbing
    df['Price'] = df['Price'].apply(clean_price)
    df = df.dropna(subset=['Price'])
    df['Mileage'] = df['Mileage'].apply(clean_mileage)

    # Date handling age features
    df['Registered In'] = pd.to_numeric(df['Registered In'], errors='coerce')
    df['Car_Age'] = 2026 - df['Registered In']

    # Unpack parsed textual categorical metrics
    df[['Brand', 'Model']] = df['Car Name'].apply(lambda x: pd.Series(extract_brand_model(x)))

    if 'Engine' in df.columns:
        df['Engine'] = pd.to_numeric(df['Engine'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')

    # Remove unneeded spatial/external identifiers
    drop_cols = ['Link', 'City']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    important_cols = ['Price', 'Mileage', 'Car_Age', 'Brand', 'Model', 'Fuel Type', 'Transmission', 'Engine']
    df = df.dropna(subset=important_cols)

    # Direct Feature Engineering Integration (Mileage Per Year Ratio)
    df['Mileage_Per_Year'] = df['Mileage'] / (df['Car_Age'] + 1)

    # Filter to targeted local competitive brands matching your market insights scope
    popular_brands = [
        'Toyota', 'Honda', 'Suzuki', 'Daihatsu', 'Hyundai',
        'Kia', 'Nissan', 'Mitsubishi', 'Changan', 'MG',
        'Haval', 'Proton', 'Mercedes', 'BMW', 'Audi'
    ]
    df = df[df['Brand'].isin(popular_brands)].copy()
    print(f"Filtered clean operational market records size: {df.shape}")

    # Build underlying lookup combinations using regional domain assumptions
    print("🔧 Generating structural Car Variants database lookup matrix...")
    variants = df.groupby(['Brand', 'Model']).agg({
        'Fuel Type': lambda x: x.mode().iloc[0] if not x.empty else 'Petrol',
        'Transmission': lambda x: x.mode().iloc[0] if not x.empty else 'Manual',
        'Engine': 'median'
    }).reset_index()
    
    variants['Engine'] = variants['Engine'].round(0).astype(int)
    variants = variants.apply(apply_pakistan_realism, axis=1)
    
    # Save the only 2 mandatory output CSV references required by the system
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/cleaned_cars.csv', index=False)
    variants.to_csv('data/car_variants.csv', index=False)
    print("✅ Datasets finalized and optimized inside data/")

    # Setup Preprocessing Pipeline objects for Sci-kit Learn models
    categorical_features = ['Brand', 'Model', 'Fuel Type', 'Transmission']
    numerical_features = ['Mileage', 'Car_Age', 'Engine', 'Mileage_Per_Year']

    X = df[categorical_features + numerical_features]
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='drop'
    )

    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    os.makedirs('models', exist_ok=True)
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    print("✅ Preprocessor transformations successfully bound and saved to models/preprocessor.pkl")

    return X_train_prep, X_test_prep, y_train, y_test, preprocessor, df


if __name__ == "__main__":
    load_and_preprocess()