import streamlit as st
from src.data_preprocessing import load_data

st.title('SmartDrive-AI')

st.write('Load dataset and interact with models here')

# Example: upload or load dataset
uploaded = st.file_uploader('Upload used_car_data.csv', type='csv')
if uploaded:
    df = load_data(uploaded)
    st.dataframe(df.head())
