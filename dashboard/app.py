import os
import sys
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Allow dashboard to import from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_generator import generate_house_data
from src.train_model import train_house_price_model


st.set_page_config(
    page_title="House Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction Dashboard")
st.markdown(
    """
    This dashboard predicts house prices using regression models.
    It is built with **Python, Scikit-learn, Pandas, Matplotlib, Seaborn, and Streamlit**.
    """
)

# Auto-create dataset/model if not found
if not os.path.exists("data/synthetic_house_data.csv"):
    generate_house_data(rows=1000)

if not os.path.exists("models/house_price_model.pkl"):
    train_house_price_model()

df = pd.read_csv("data/synthetic_house_data.csv")
model = joblib.load("models/house_price_model.pkl")

st.sidebar.header("Enter House Details")

area_sqft = st.sidebar.slider("Area in Square Feet", 500, 4000, 1800, 50)
bedrooms = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=2)
bathrooms = st.sidebar.selectbox("Bathrooms", [1, 2, 3], index=1)
location = st.sidebar.selectbox("Location", ["Urban", "Suburban", "Rural"])
property_age = st.sidebar.slider("Property Age", 0, 30, 5)
parking = st.sidebar.selectbox("Parking Available", ["Yes", "No"])
furnishing = st.sidebar.selectbox(
    "Furnishing Status",
    ["Unfurnished", "Semi-Furnished", "Fully-Furnished"],
    index=2
)
distance_from_city_center = st.sidebar.slider("Distance from City Center in KM", 1, 35, 8)

parking_value = 1 if parking == "Yes" else 0

new_house = pd.DataFrame({
    "area_sqft": [area_sqft],
    "bedrooms": [bedrooms],
    "bathrooms": [bathrooms],
    "location": [location],
    "property_age": [property_age],
    "parking": [parking_value],
    "furnishing": [furnishing],
    "distance_from_city_center": [distance_from_city_center],
})

predicted_price = model.predict(new_house)[0]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Records", len(df))

with col2:
    st.metric("Average House Price", f"₹ {df['price'].mean():,.0f}")

with col3:
    st.metric("Predicted Price", f"₹ {predicted_price:,.0f}")

st.subheader("🏡 Input House Details")
st.dataframe(new_house, use_container_width=True)

st.success(f"Estimated House Price: ₹ {predicted_price:,.2f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dataset Preview",
    "Price Distribution",
    "Correlation Heatmap",
    "Model Results",
    "Feature Importance"
])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Dataset Summary")
    st.dataframe(df.describe(), use_container_width=True)

with tab2:
    st.subheader("House Price Distribution")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["price"], kde=True, ax=ax)
    ax.set_title("House Price Distribution")
    ax.set_xlabel("Price")
    ax.set_ylabel("Count")
    st.pyplot(fig)

with tab3:
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

with tab4:
    st.subheader("Model Comparison Results")

    if os.path.exists("outputs/model_results.csv"):
        results_df = pd.read_csv("outputs/model_results.csv")
        st.dataframe(results_df, use_container_width=True)
    else:
        st.warning("Model results not found. Run python main.py first.")

    if os.path.exists("outputs/actual_vs_predicted.csv"):
        actual_pred_df = pd.read_csv("outputs/actual_vs_predicted.csv")
        st.subheader("Actual vs Predicted Price")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(actual_pred_df["Actual Price"], actual_pred_df["Predicted Price"], alpha=0.7)
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")
        ax.set_title("Actual vs Predicted House Price")
        st.pyplot(fig)

with tab5:
    st.subheader("Feature Importance")

    if os.path.exists("outputs/feature_importance.csv"):
        importance_df = pd.read_csv("outputs/feature_importance.csv")
        st.dataframe(importance_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x="Importance", y="Feature", data=importance_df, ax=ax)
        ax.set_title("Feature Importance")
        st.pyplot(fig)
    else:
        st.info("Feature importance will appear after Random Forest training.")

st.divider()

st.subheader("📌 Business Insight")
st.markdown(
    """
    - Larger houses generally have higher prices.
    - Urban location increases property value.
    - Fully furnished houses are usually more expensive.
    - Parking availability increases predicted price.
    - Older houses and houses far from city center may have lower prices.
    """
)
