import json
import joblib
import pandas as pd
import argparse


# Load saved model
model = joblib.load("models/best_model.pkl")


def predict_machine_failure(input_file):

    # Read new sensor readings
    with open(input_file, "r") as file:
        sensor_data = json.load(file)

    # Convert input into DataFrame
    input_df = pd.DataFrame([sensor_data])

    # Get expected input columns
    expected_columns = list(model.feature_names_in_)

    # Validate input
    missing_columns = [
        col for col in expected_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing sensor features: {missing_columns}"
        )

    # Keep only required features in correct order
    input_df = input_df[expected_columns]

    # Predict
    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    print("\n========== MACHINE PREDICTION ==========")

    if prediction == 1:
        print("Prediction: FAILURE RISK")
    else:
        print("Prediction: NO FAILURE DETECTED")

    print(f"Predicted failure probability: {probability:.2%}")

    print("\n========================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/raw/new_machine.json",
        help="Path to machine sensor JSON file"
    )

    args = parser.parse_args()

    predict_machine_failure(args.input)