# CodeAlpha Internship - Task 1
# Iris Flower Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset loaded successfully!")
print("Total flowers:", len(X))

# Step 2: Create DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = [iris.target_names[i] for i in y]

# Save dataset
project_folder = Path(__file__).resolve().parent
df.to_csv(project_folder / "iris_dataset.csv", index=False)

print("\nFirst 5 rows of dataset:")
print(df.head())

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: Train Machine Learning Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

print("\nModel training completed!")

# Step 5: Make Predictions
y_pred = model.predict(X_test)

# Step 6: Check Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Step 7: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Step 8: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Iris Flower Classification")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()

plt.savefig(project_folder / "confusion_matrix.png")
plt.show()

# Step 9: Test a New Flower
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])

print("\nProject completed successfully!")