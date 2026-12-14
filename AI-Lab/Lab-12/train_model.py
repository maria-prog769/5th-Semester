import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix

# Fictional fruit dataset provided in Lab 12.
df = pd.DataFrame({
    "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                  8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],
    "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                 1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],
    "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                 140, 150, 155, 160, 170, 180, 135, 145,
                 170, 190, 200, 210, 220, 230, 195, 185],
    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})

# Select input features and target.
feature_names = ["sweetness", "sourness", "weight_g"]
X = df[feature_names]
y = df["fruit"]

# Split into 75% training and 25% testing data.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train the Decision Tree model.
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model using unseen test records.
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
class_order = ["Apple", "Lemon", "Orange"]
matrix = confusion_matrix(y_test, y_pred, labels=class_order)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix (Apple, Lemon, Orange):")
print(matrix)
print("\nLearned Decision Tree Rules:")
print(export_text(model, feature_names=feature_names))

# Save model and its test accuracy together.
os.makedirs("model", exist_ok=True)
joblib.dump(
    {"model": model, "accuracy": accuracy},
    "model/model.joblib"
)
print("\nModel and accuracy saved to model/model.joblib")
