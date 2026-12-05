import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/in.csv")

os.makedirs("artifacts/eda", exist_ok=True)

# 1. First five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# 2. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 3. Column information
print("\nDATASET INFORMATION")
df.info()

# 4. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))

# 5. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 6. Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 7. Target distribution
target = "Machine failure"

print("\nFAILURE DISTRIBUTION")
print(df[target].value_counts())

print("\nFAILURE PERCENTAGE")
print(df[target].value_counts(normalize=True) * 100)

# 8. Target visualization
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x=target)
plt.title("Machine Failure Distribution")
plt.savefig("artifacts/eda/failure_distribution.png")
plt.show()

# 9. Numerical feature distributions
numeric_df = df.select_dtypes(include=np.number)

numeric_df.hist(
    figsize=(15, 12),
    bins=30
)

plt.tight_layout()
plt.savefig("artifacts/eda/numerical_distributions.png")
plt.show()

# 10. Correlation heatmap
plt.figure(figsize=(12, 8))

correlation = numeric_df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation")
plt.tight_layout()
plt.savefig("artifacts/eda/correlation_heatmap.png")
plt.show()

# 11. Failure rate by machine type
if "Type" in df.columns:
    failure_by_type = df.groupby("Type")[target].mean() * 100

    print("\nFAILURE RATE BY MACHINE TYPE")
    print(failure_by_type)

    failure_by_type.plot(
        kind="bar",
        figsize=(7, 4),
        title="Failure Rate by Machine Type"
    )

    plt.ylabel("Failure Rate (%)")
    plt.tight_layout()
    plt.savefig("artifacts/eda/failure_by_type.png")
    plt.show()

print("\nEDA COMPLETED")