# STEP 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from collections import Counter

# STEP 2: Load the dataset
df = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv")
print('matplotlib.__version')

# STEP 3: Handle missing values
print("Original shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
df.fillna(df.median(numeric_only=True), inplace=True)
print("\n✅ Missing values handled. Total remaining:", df.isnull().sum().sum())

# STEP 4: Feature/target split
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

# STEP 5: Import model & utilities
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve
)

# STEP 6: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# STEP 7: Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_model.fit(X_train, y_train)
print("✅ Random Forest model trained successfully.")

# STEP 8: Predictions
y_pred = rf_model.predict(X_test)
y_proba = rf_model.predict_proba(X_test)[:, 1]  # For ROC curve

# STEP 9: Evaluation reports
print("🔍 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

# STEP 10: Actual vs Predicted Bar Chart
actual_counts = Counter(y_test)
predicted_counts = Counter(y_pred)

labels = ['No Diabetes (0)', 'Diabetes (1)']
actual_vals = [actual_counts[0.0], actual_counts[1.0]]
predicted_vals = [predicted_counts[0.0], predicted_counts[1.0]]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, actual_vals, width, label='Actual', color='skyblue')
plt.bar(x + width/2, predicted_vals, width, label='Predicted', color='salmon')
plt.ylabel('Number of Cases')
plt.title('Actual vs Predicted Diabetes Cases')
plt.xticks(x, labels)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# STEP 11: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

plt.figure(figsize=(6, 5))
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title('Confusion Matrix: Actual vs Predicted')
plt.grid(False)
plt.show()

# STEP 12: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()



# STEP 13: Feature Importance
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = X.columns

plt.figure(figsize=(10, 6))
plt.title("Top 10 Feature Importances")
plt.bar(range(10), importances[indices[:10]], align='center', color='teal')
plt.xticks(range(10), [feature_names[i] for i in indices[:10]], rotation=45)
plt.ylabel("Importance Score")
plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
