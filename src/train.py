import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_and_split, build_preprocessor


# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("artifacts/metrics", exist_ok=True)


# Load and preprocess dataset
(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_columns,
    categorical_columns
) = load_and_split()


# Build preprocessing configuration
preprocessor = build_preprocessor(
    numerical_columns,
    categorical_columns
)


# Define ML algorithms
models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# Train all models
for model_name, algorithm in models.items():

    print(f"\nTraining {model_name}...")

    # Create complete ML pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(
            numerical_columns,
            categorical_columns
        )),
        ("classifier", algorithm)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Save trained model
    filename = model_name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"models/{filename}.pkl"
    )

    print(f"{model_name} trained and saved!")


# Save test data for evaluation
X_test.to_csv("data/processed/X_test.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nALL MODELS TRAINED SUCCESSFULLY!")