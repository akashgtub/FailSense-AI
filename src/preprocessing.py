import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


TARGET = "Machine failure"

DROP_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]


def load_and_split():

    # Load dataset
    df = pd.read_csv("data/raw/in.csv")

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove records without target labels
    df = df.dropna(subset=[TARGET])

    # Validate target
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    # Separate features and target
    X = df.drop(
        columns=[TARGET] + [
            col for col in DROP_COLUMNS if col in df.columns
        ]
    )

    y = df[TARGET].astype(int)

    # Identify feature types
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    print("\nNUMERICAL FEATURES:", numerical_columns)
    print("CATEGORICAL FEATURES:", categorical_columns)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Save raw train and test splits
    os.makedirs("data/processed", exist_ok=True)

    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)

    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    print("\nTRAINING SHAPE:", X_train.shape)
    print("TESTING SHAPE:", X_test.shape)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categorical_columns
    )


def build_preprocessor(numerical_columns, categorical_columns):

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor