"""
IntelliCar Valuation System
Streamlit Frontend Application Dashboard
"""

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
import sys

# Append project path roots for seamless utility imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_model, load_preprocessor, format_price, validate_input, get_car_age
from src.feature_engineering import calculate_mileage_per_year

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="IntelliCar Valuation System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================== CUSTOM CSS THEME ======================
st.markdown("""
<style>
    .main-header { font-size: 2.6rem; color: #1E88E5; font-weight: bold; margin-bottom: 5px; }
    .sub-header { font-size: 1.1rem; color: #4B5563; margin-bottom: 25px; }
    .price-card {
        background: linear-gradient(135deg, #E3F2FD 0%, #BBDEFB 100%);
        color: #0D47A1;
        padding: 35px; 
        border-radius: 16px; 
        text-align: center;
        box-shadow: 0 10px 25px rgba(30, 136, 229, 0.2);
        margin: 20px 0;
    }
    .price-val { font-size: 3rem; font-weight: 800; margin-top: 10px; color: #1565C0; }
    .stButton>button {
        width: 100%;
        height: 55px;
        font-size: 1.2rem;
        font-weight: bold;
        background-color: #1E88E5;
        color: white;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1565C0;
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# ====================== DATA & MODEL LIFECYCLE LOADERS ======================
@st.cache_data
def load_cached_variants():
    if os.path.exists('data/car_variants.csv'):
        return pd.read_csv('data/car_variants.csv')
    return pd.DataFrame(columns=['Brand', 'Model', 'Fuel Type', 'Transmission', 'Engine'])

@st.cache_data
def load_cleaned_records():
    if os.path.exists('data/cleaned_cars.csv'):
        return pd.read_csv('data/cleaned_cars.csv')
    return None

variants_df = load_cached_variants()
raw_data = load_cleaned_records()
model = load_model()
preprocessor = load_preprocessor()

# ====================== SIDEBAR NAVIGATION ======================
st.sidebar.image("https://img.icons8.com/fluency/144/car.png", width=100)
st.sidebar.title("IntelliCar AI")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("Navigate System", ["Value Predictor", "Market Insights", "About Project"])

# ====================== VIEW 1: PREDICTOR INTERFACE ======================
if app_mode == "Value Predictor":
    st.markdown('<div class="main-header">🚗 IntelliCar Valuation System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predictive machine learning architectures optimized for domestic automobile markets</div>', unsafe_allow_html=True)

    if model is None or preprocessor is None:
        st.error("⚠️ AI Assets Missing: Please ensure you run `main.py` option 4 or train models before initializing the engine application layer.")
    else:
        if variants_df.empty:
            st.warning("⚠️ Lookup matrix `car_variants.csv` not found. Falling back to static input controls.")
            brand_list = ["Toyota", "Honda", "Suzuki", "Kia", "Hyundai"]
            model_map = {"Toyota": ["Corolla", "Yaris"], "Honda": ["Civic", "City"], "Suzuki": ["Swift", "Alto"]}
            selected_brand = st.selectbox("Select Manufacturer Brand", brand_list)
            selected_model = st.selectbox("Select Model Variant", model_map.get(selected_brand, ["Standard"]))
            default_fuel, default_trans, default_cc = "Petrol", "Manual", 1300
        else:
            brand_list = sorted(variants_df['Brand'].unique())
            selected_brand = st.selectbox("Select Manufacturer Brand", brand_list)
            
            filtered_models = sorted(variants_df[variants_df['Brand'] == selected_brand]['Model'].unique())
            selected_model = st.selectbox("Select Model Variant", filtered_models)
            
            match_row = variants_df[(variants_df['Brand'] == selected_brand) & (variants_df['Model'] == selected_model)].iloc[0]
            default_fuel = match_row['Fuel Type']
            default_trans = match_row['Transmission']
            default_cc = int(match_row['Engine'])

        col1, col2 = st.columns(2)
        with col1:
            year = st.slider("Manufacturing Registration Year", 2000, 2026, 2020)
            mileage = st.number_input("Total Driven Mileage (KM)", min_value=0, max_value=1000000, value=65000, step=5000)
            engine_cc = st.number_input("Engine Capacity Displacement (CC)", min_value=600, max_value=6000, value=default_cc, step=100)
        
        with col2:
            fuel_types = ['Petrol', 'Diesel', 'Hybrid', 'CNG']
            fuel = st.selectbox("Fuel Configuration Type", fuel_types, index=fuel_types.index(default_fuel) if default_fuel in fuel_types else 0)
            
            trans_types = ['Manual', 'Automatic']
            transmission = st.selectbox("Transmission Gear System", trans_types, index=trans_types.index(default_trans) if default_trans in trans_types else 0)

        warnings = validate_input(selected_brand, selected_model, engine_cc, fuel, transmission)
        for warn in warnings:
            st.warning(f"ℹ️ {warn}")

        st.markdown(" ")
        if st.button("Calculate Value Price"):
            car_age = get_car_age(year)
            mileage_per_year = calculate_mileage_per_year(mileage, car_age)
            
            input_data = pd.DataFrame([{
                'Brand': selected_brand,
                'Model': selected_model,
                'Fuel Type': fuel,
                'Transmission': transmission,
                'Mileage': float(mileage),
                'Car_Age': float(car_age),
                'Engine': float(engine_cc),
                'Mileage_Per_Year': float(mileage_per_year)
            }])
            
            try:
                processed_input = preprocessor.transform(input_data)
                predicted_raw = model.predict(processed_input)[0]
                
                st.markdown(f"""
                <div class="price-card">
                    <div style="font-size: 1.2rem; font-weight: 500; text-transform: uppercase; letter-spacing: 1px;">Estimated Fair Market Valuation</div>
                    <div class="price-val">{format_price(predicted_raw)}</div>
                    <div style="margin-top: 10px; font-size: 0.9rem; opacity: 0.85; color: #555;">Confidence Range: {format_price(predicted_raw*0.95)} - {format_price(predicted_raw*1.05)}</div>
                </div>
                """, unsafe_allow_html=True)
                st.balloons()
            except Exception as e:
                st.error(f"Execution Error processing prediction pipeline vector matrix shapes: {e}")

# ====================== VIEW 2: RE-MADE MARKET INSIGHTS ======================
elif app_mode == "Market Insights":
    st.markdown('<div class="main-header">📊 Strategic Market Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Clean, interactive visual market breakdowns generated from current PakWheels domestic listings data.</div>', unsafe_allow_html=True)
    
    if raw_data is None:
        st.info("💡 Exploratory repository missing. Please process the primary dataset via execution tools.")
    else:
        # 1. Metric Overview Bar Cards
        total_cars = len(raw_data)
        avg_market_price = raw_data['Price'].mean()
        avg_mileage = raw_data['Mileage'].mean()

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Market Listings", f"{total_cars:,} Cars")
        m2.metric("Average Market Price", format_price(avg_market_price))
        m3.metric("Average Car Odometer", f"{int(avg_mileage):,} KM")
        st.markdown("---")

        col1, col2 = st.columns(2)
        
        with col1:
            # Chart A: Top 10 Car Brands by Volume (Fixed grouping structure)
            brand_counts = raw_data['Brand'].value_counts().head(10).reset_index()
            brand_counts.columns = ['Brand', 'Total Listings']
            
            fig1 = px.bar(
                brand_counts, 
                x='Total Listings', 
                y='Brand', 
                orientation='h',
                title="<b>Top 10 Most Popular Brands by Market Volume</b>",
                color='Total Listings',
                color_continuous_scale='Blues',
                text_auto=True
            )
            fig1.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False, title_x=0.05)
            st.plotly_chart(fig1, use_container_width=True)
            
            # Chart B: Average Price by Brand (Fixed original blank graph error)
            brand_avg = raw_data.groupby('Brand')['Price'].mean().sort_values(ascending=False).head(10).reset_index()
            brand_avg.columns = ['Brand', 'Average Price']
            
            fig2 = px.bar(
                brand_avg,
                x='Brand',
                y='Average Price',
                title="<b>Top 10 Premium Valued Automotive Brands (Average Price)</b>",
                color='Average Price',
                color_continuous_scale='Blues'
            )
            # Make the labels clean instead of raw scientific strings (e.g. 1.2M, 4.5M)
            fig2.update_layout(title_x=0.05, showlegend=False, yaxis_title="Average Price (PKR)")
            fig2.update_traces(texttemplate='%{y:.2s}', textposition='outside')
            st.plotly_chart(fig2, use_container_width=True)
            
        with col2:
            # Chart C: Price Distribution by Fuel Type (Cleaned up extreme outliers for human visibility)
            fig3 = px.box(
                raw_data, 
                x='Fuel Type', 
                y='Price', 
                title="<b>Car Price Distribution Profiles by Fuel Type</b>", 
                color='Fuel Type',
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            # Clip axis range to 95th percentile so the boxes are readable instead of compressed by multi-crore luxury car outliers
            fig3.update_layout(title_x=0.05, yaxis=dict(range=[0, raw_data['Price'].quantile(0.95)]), yaxis_title="Price (PKR)")
            st.plotly_chart(fig3, use_container_width=True)
            
            # Chart D: Vehicle Depreciation (Fixed Trendline ValueError completely)
            sample_size = min(len(raw_data), 1000)
            scatter_sample = raw_data.sample(sample_size, random_state=42)
            
            fig4 = px.scatter(
                scatter_sample, 
                x='Mileage', 
                y='Price', 
                color='Transmission',
                opacity=0.5,
                title=f"<b>Vehicle Depreciation: Value vs Mileage ({sample_size} Car Sample)</b>",
                color_discrete_sequence=['#1E88E5', '#FB8C00']
            )
            # Adjust axis to 95th percentile to keep the scatter dots neat and human-scannable
            fig4.update_layout(title_x=0.05, yaxis_title="Price (PKR)", xaxis_title="Odometer Mileage (KM)", yaxis=dict(range=[0, raw_data['Price'].quantile(0.95)]))
            st.plotly_chart(fig4, use_container_width=True)

# ====================== VIEW 3: ABOUT PROJECT & 5-MEMBER ROSTER ======================
else:
    st.markdown('<div class="main-header">📁 About IntelliCar Valuation System</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Project Overview
    **IntelliCar Valuation System** is a production-grade, machine learning-powered application that predicts the market price of used cars in Pakistan using real PakWheels data.
    
    ### Structural Pipeline Objectives
    - Provide instant and accurate used car valuations to remove pricing asymmetries.
    - Standardize inconsistent user configurations through local market domain checks.
    - Demonstrate an end-to-end ML pipeline deployment (from data to deployment).
    
    ### Methodology Core
    - **Models Used:** Linear Regression, Decision Tree, Random Forest Ensemble Regressor
    - **Champion Model Asset:** Random Forest Regressor
    - **Evaluation Tracking:** R² Score, MAE, RMSE via scaled preprocessing column transforms.
    """)
    
    st.markdown("---")
    st.markdown("### 👥 Operational Engineering Core Roster (5 Members)")
    
    m1, m2, m3 = st.columns(3)
    with m1:
        st.info("**Member 1**\n\n**Data Engineer**\n\nPrimary data ingestion, structural formatting, and database scrub sequences.")
    with m2:
        st.info("**Member 2**\n\n**Model training+EDA Specialist**\n\nAnalytical market trends, correlations, and static chart generation.")
    with m3:
        st.info("**Member 3**\n\n**UI/UX Developer**\n\nStreamlit UI component building, state management, and client styling.")
