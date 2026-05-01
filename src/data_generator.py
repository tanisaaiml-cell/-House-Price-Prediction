import pandas as pd
import numpy as np
import os


def generate_house_data(rows=1000):
    """Generate synthetic housing data for model training."""

    np.random.seed(42)

    locations = ["Urban", "Suburban", "Rural"]
    furnishing = ["Unfurnished", "Semi-Furnished", "Fully-Furnished"]

    data = {
        "area_sqft": np.random.randint(500, 4000, rows),
        "bedrooms": np.random.randint(1, 6, rows),
        "bathrooms": np.random.randint(1, 4, rows),
        "location": np.random.choice(locations, rows),
        "property_age": np.random.randint(0, 30, rows),
        "parking": np.random.choice([0, 1], rows),
        "furnishing": np.random.choice(furnishing, rows),
        "distance_from_city_center": np.random.randint(1, 35, rows),
    }

    df = pd.DataFrame(data)

    location_price = {
        "Urban": 2500000,
        "Suburban": 1500000,
        "Rural": 700000
    }

    furnishing_price = {
        "Unfurnished": 0,
        "Semi-Furnished": 300000,
        "Fully-Furnished": 700000
    }

    df["price"] = (
        df["area_sqft"] * 3500
        + df["bedrooms"] * 400000
        + df["bathrooms"] * 300000
        + df["location"].map(location_price)
        + df["furnishing"].map(furnishing_price)
        + df["parking"] * 500000
        - df["property_age"] * 50000
        - df["distance_from_city_center"] * 30000
        + np.random.randint(-500000, 500000, rows)
    )

    df["price"] = df["price"].astype(int)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/synthetic_house_data.csv", index=False)

    print("Dataset created successfully!")
    print("File saved at: data/synthetic_house_data.csv")

    return df


if __name__ == "__main__":
    generate_house_data()
