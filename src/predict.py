import pandas as pd
import joblib


def predict_house_price():
    """Predict price for a sample new house."""

    model = joblib.load("models/house_price_model.pkl")

    new_house = pd.DataFrame({
        "area_sqft": [1800],
        "bedrooms": [3],
        "bathrooms": [2],
        "location": ["Urban"],
        "property_age": [5],
        "parking": [1],
        "furnishing": ["Fully-Furnished"],
        "distance_from_city_center": [8],
    })

    predicted_price = model.predict(new_house)

    print("\nNew House Details:")
    print(new_house)

    print("\nPredicted House Price:")
    print(f"₹ {predicted_price[0]:,.2f}")

    return predicted_price[0]


if __name__ == "__main__":
    predict_house_price()
