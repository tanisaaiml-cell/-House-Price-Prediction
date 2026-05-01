# House Price Prediction using Regression Models

## Project Overview

This project predicts house prices using regression-based machine learning models. It includes a complete machine learning pipeline and an interactive Streamlit dashboard.

The project is designed for students who want to build a strong proof-of-work project for GitHub, internships, placements, and data science portfolios.

## Problem Statement

Real estate prices depend on several factors such as area, location, number of bedrooms, bathrooms, property age, furnishing status, parking, and distance from the city center.

The goal of this project is to build a machine learning model that predicts house prices based on these features.

## Industry Relevance

House price prediction is used by:

- Real estate companies
- Property listing portals
- Banks and loan companies
- Real estate investors
- Buyers and sellers
- Brokers and agents

It helps in:

- Fair price estimation
- Property comparison
- Loan approval support
- Market trend analysis
- Investment decision-making

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Machine Learning Models Used

- Linear Regression
- Random Forest Regressor

## Dataset

This project uses synthetic housing data generated using Python.

Features:

- Area in square feet
- Bedrooms
- Bathrooms
- Location
- Property age
- Parking
- Furnishing status
- Distance from city center

Target:

- House price

## Project Architecture

```text
Housing Data
     ↓
Data Cleaning
     ↓
Feature Engineering
     ↓
Encoding and Scaling
     ↓
Regression Models
     ↓
Model Evaluation
     ↓
Dashboard Prediction
```

## Folder Structure

```text
House-Price-Prediction-Dashboard/
│
├── data/
├── src/
│   ├── data_generator.py
│   ├── train_model.py
│   └── predict.py
├── models/
├── outputs/
├── images/
├── dashboard/
│   └── app.py
├── notebooks/
├── docs/
├── README.md
├── requirements.txt
└── main.py
```

## How to Run the Project

### 1. Create virtual environment

```bash
python -m venv venv
```

### 2. Activate virtual environment

For Windows CMD:

```bash
venv\Scripts\activate
```

For Git Bash:

```bash
source venv/Scripts/activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the ML pipeline

```bash
python main.py
```

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Output Files

After running the project, the following files are generated:

- `data/synthetic_house_data.csv`
- `models/house_price_model.pkl`
- `outputs/model_results.csv`
- `outputs/actual_vs_predicted.csv`
- `outputs/feature_importance.csv`
- `images/price_distribution.png`
- `images/correlation_heatmap.png`
- `images/actual_vs_predicted.png`
- `images/feature_importance.png`

## Dashboard Features

The dashboard includes:

- House price prediction form
- Dataset preview
- Price distribution graph
- Correlation heatmap
- Model comparison table
- Actual vs predicted graph
- Feature importance chart
- Business insights

## Evaluation Metrics

The models are evaluated using:

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- R² Score

## Screenshots to Add

Add screenshots inside the `images/` folder:

- Dashboard home page
- Prediction result
- Dataset preview
- Price distribution chart
- Correlation heatmap
- Model comparison result
- Actual vs predicted chart
- Feature importance chart
- GitHub repository preview

## Resume Description

House Price Prediction using Regression Models: Built a machine learning regression system with an interactive dashboard to predict house prices using synthetic real estate data. Performed data preprocessing, feature engineering, model training, evaluation, and visualization using Python, Pandas, Scikit-learn, Matplotlib, Seaborn, and Streamlit.

## GitHub Repository Description

A complete machine learning project with Streamlit dashboard that predicts house prices using Linear Regression and Random Forest Regressor.

## GitHub Tags

- machine-learning
- data-science
- regression
- house-price-prediction
- python
- scikit-learn
- streamlit
- real-estate-analytics
- random-forest
- portfolio-project

## Author

Tanisa Das
