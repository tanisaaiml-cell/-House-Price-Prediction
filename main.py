from src.data_generator import generate_house_data
from src.train_model import train_house_price_model
from src.predict import predict_house_price


def main():
    print("House Price Prediction using Regression Models")
    print("-" * 60)

    print("\nStep 1: Generating synthetic housing dataset...")
    generate_house_data(rows=1000)

    print("\nStep 2: Training regression models...")
    train_house_price_model()

    print("\nStep 3: Predicting price for a sample house...")
    predict_house_price()

    print("\nProject executed successfully!")


if __name__ == "__main__":
    main()
