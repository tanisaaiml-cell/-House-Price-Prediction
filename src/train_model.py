import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_house_price_model():
    """Train Linear Regression and Random Forest models, save best model and graphs."""

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("images", exist_ok=True)

    df = pd.read_csv("data/synthetic_house_data.csv")

    print("\nDataset Preview:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    # ---------------- EDA Graph 1: Price Distribution ----------------
    plt.figure(figsize=(8, 5))
    sns.histplot(df["price"], kde=True)
    plt.title("House Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("images/price_distribution.png")
    plt.close()

    # ---------------- EDA Graph 2: Correlation Heatmap ----------------
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    plt.figure(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/correlation_heatmap.png")
    plt.close()

    # ---------------- Features and Target ----------------
    X = df.drop("price", axis=1)
    y = df["price"]

    categorical_features = ["location", "furnishing"]
    numerical_features = [
        "area_sqft",
        "bedrooms",
        "bathrooms",
        "property_age",
        "parking",
        "distance_from_city_center",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    linear_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression())
        ]
    )

    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, random_state=42))
        ]
    )

    models = {
        "Linear Regression": linear_model,
        "Random Forest Regressor": random_forest_model
    }

    results = []
    best_model = None
    best_score = -999
    best_model_name = ""
    best_predictions = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2 Score": round(r2, 4)
        })

        print(f"\n{name} Results:")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2 Score: {r2:.4f}")

        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name
            best_predictions = y_pred

    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_results.csv", index=False)

    joblib.dump(best_model, "models/house_price_model.pkl")

    print("\nBest Model:", best_model_name)
    print("Model saved at: models/house_price_model.pkl")

    # ---------------- Actual vs Predicted Graph ----------------
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.7)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted House Price")
    plt.tight_layout()
    plt.savefig("images/actual_vs_predicted.png")
    plt.close()

    # Save actual vs predicted values
    prediction_df = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": best_predictions
    })
    prediction_df.to_csv("outputs/actual_vs_predicted.csv", index=False)

    # ---------------- Feature Importance Graph ----------------
    if best_model_name == "Random Forest Regressor":
        rf_model = best_model.named_steps["model"]
        preprocessor_fitted = best_model.named_steps["preprocessor"]

        cat_features = preprocessor_fitted.named_transformers_["cat"].get_feature_names_out(
            categorical_features
        )

        all_features = numerical_features + list(cat_features)

        importance_df = pd.DataFrame({
            "Feature": all_features,
            "Importance": rf_model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        importance_df.to_csv("outputs/feature_importance.csv", index=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(x="Importance", y="Feature", data=importance_df)
        plt.title("Feature Importance")
        plt.tight_layout()
        plt.savefig("images/feature_importance.png")
        plt.close()

    return best_model


if __name__ == "__main__":
    train_house_price_model()
