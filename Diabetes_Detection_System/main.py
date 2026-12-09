
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)


# Dataset loading
df = pd.read_csv('diabetes.csv')

print(df.head())

df.info()

print(df.isnull().sum())

print("Dataset Shape:", df.shape)

# Dataset validation
if "Outcome" not in df.columns:
    raise ValueError("Outcome column is missing!")

if df["Outcome"].isnull().any():
    raise ValueError("Outcome contains missing values!")

if not set(df["Outcome"].unique()).issubset({0, 1}):
    raise ValueError("Outcome must contain only 0 and 1!")


# EDA
print(df['Outcome'].value_counts())

sns.countplot(x='Outcome', data=df)
plt.title('Diabetes Distribution')
plt.xlabel('Diabetes Outcome (0: No, 1: Yes)')
plt.ylabel('Number of people')
plt.show()


plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()


# Replacing invalid zeros with NaN
columns_to_fix = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[columns_to_fix] = df[columns_to_fix].replace(0, np.nan)


# Separating Features and Target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Handling Missing Values (Preventing Data Leakage)
for col in columns_to_fix:

    median_value = X_train[col].median()

    X_train[col] = X_train[col].fillna(median_value)

    X_test[col] = X_test[col].fillna(median_value)


print("\nMissing values in training data:")
print(X_train.isnull().sum())

print("\nMissing values in testing data:")
print(X_test.isnull().sum())


# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# Creating models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# Model training
for name, model in models.items():

    if name in ["Logistic Regression", "K-Nearest Neighbors"]:
        model.fit(X_train_scaled, y_train)

    else:
        model.fit(X_train, y_train)

    print(name, "Training completed.")


# Evaluating models
results = []

for name, model in models.items():

    if name in ["Logistic Regression", "K-Nearest Neighbors"]:
        X_test_model = X_test_scaled

    else:
        X_test_model = X_test

    # Predictions
    y_pred = model.predict(X_test_model)

    # Probabilities
    y_prob = model.predict_proba(X_test_model)[:, 1]

    # Evaluation metrics
    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    print("\nModel:", name)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


# Results
results_df = pd.DataFrame(results)

print("\nModel Comparisons:")
print(results_df.to_string(index=False))


results_df.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# ROC Curve
plt.figure(figsize=(9, 7))

for name, model in models.items():

    if name in ["Logistic Regression", "K-Nearest Neighbors"]:
        X_test_model = X_test_scaled

    else:
        X_test_model = X_test

    y_prob = model.predict_proba(X_test_model)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    auc = roc_auc_score(y_test, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.2f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


# Plot individual confusion matrices for each model
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (name, model) in zip(axes.flatten(), models.items()):

    if name in ["Logistic Regression", "K-Nearest Neighbors"]:
        X_test_model = X_test_scaled

    else:
        X_test_model = X_test

    y_pred = model.predict(X_test_model)

    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")


plt.tight_layout()
plt.show()


# Best performing model
best_model = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
).iloc[0]

print("\nBest Model:", best_model["Model"])

print("Precision:", best_model["Precision"])
print("Recall:", best_model["Recall"])
print("F1 Score:", best_model["F1 Score"])
print("ROC-AUC:", best_model["ROC-AUC"])






