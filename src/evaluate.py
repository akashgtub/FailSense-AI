import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


os.makedirs("artifacts/metrics", exist_ok=True)
os.makedirs("artifacts/confusion_matrices", exist_ok=True)


# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


# Model paths
model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}


results = []


# Evaluate each model
for model_name, model_path in model_files.items():

    print(f"\nEvaluating {model_name}...")

    model = joblib.load(model_path)

    # Predict labels
    predictions = model.predict(X_test)

    # Predict probabilities for ROC-AUC
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    # Print classification report
    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    filename = model_name.lower().replace(" ", "_")

    plt.tight_layout()

    plt.savefig(
        f"artifacts/confusion_matrices/{filename}.png"
    )

    plt.close()


# Create comparison table
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "artifacts/metrics/model_comparison.csv",
    index=False
)


# Select model using recall first, then F1
best_model_name = (
    results_df.sort_values(
        by=["Recall", "F1 Score", "ROC AUC"],
        ascending=False
    ).iloc[0]["Model"]
)

best_model_path = model_files[best_model_name]

best_model = joblib.load(best_model_path)

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\nBEST MODEL:", best_model_name)
print("SAVED: models/best_model.pkl")