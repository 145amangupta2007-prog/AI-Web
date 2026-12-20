
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Dataset location
DATASET_PATH = "dataset/news.csv"

# Load dataset
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("dataset/news.csv not found")

data = pd.read_csv(DATASET_PATH)

# Required columns: text and label
data = data[["text", "label"]].dropna()

data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip().str.lower()

# Keep only valid labels
data = data[data["label"].isin(["fake", "real"])]

if len(data) < 10:
    raise ValueError("Dataset must contain at least 10 valid news samples.")

if data["label"].nunique() != 2:
    raise ValueError("Dataset must contain both fake and real labels.")

X = data["text"]
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert news into numerical features
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    strip_accents="unicode"
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train AI model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vector, y_train)

# Evaluate model
predictions = model.predict(X_test_vector)

print("Model Accuracy:",
      accuracy_score(y_test, predictions))

print(classification_report(y_test, predictions))

# Save trained model
joblib.dump(model, "model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")

print("AI Model trained successfully!")
