import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load the dataset
df = pd.read_csv('heart.csv')

# Fix flipped labels so 1 = disease, 0 = healthy
df['target'] = 1 - df['target']

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nDataset info:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())

# Separate features and target
X = df.drop('target', axis=1)
y = df['target']

# 🔍 Print the exact column order used for training
print("\nFeature column order used for model training:")
print(list(X.columns))

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "="*50)
print("Training Models...")
print("="*50)

# Train Logistic Regression
log_model = LogisticRegression(random_state=42, max_iter=1000)
log_model.fit(X_train_scaled, y_train)
log_pred = log_model.predict(X_test_scaled)
log_acc = accuracy_score(y_test, log_pred)

print("\nLogistic Regression Accuracy:", f"{log_acc*100:.2f}%")
print("Classification Report:")
print(classification_report(y_test, log_pred))

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", f"{rf_acc*100:.2f}%")
print("Classification Report:")
print(classification_report(y_test, rf_pred))

# Choose the best model
if rf_acc > log_acc:
    best_model = rf_model
    model_name = "Random Forest"
    best_acc = rf_acc
else:
    best_model = log_model
    model_name = "Logistic Regression"
    best_acc = log_acc

print("\n" + "="*50)
print(f"Best Model: {model_name} with {best_acc*100:.2f}% accuracy")
print("="*50)

# Save the model and scaler
with open('heart_disease_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nModel and scaler saved successfully!")
print("Files created: heart_disease_model.pkl, scaler.pkl")
