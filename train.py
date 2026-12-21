import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Dataset location
DATASET_PATH = "news.csv"

# Load dataset
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("news.csv not found")

data = pd.read_csv(DATASET_PATH)

# Check required columns
if "text" not in data.columns or "label" not in data.columns:
    raise ValueError("CSV must contain text and label columns")

# Clean dataset
data = data[["text", "label"]].dropna()

data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip().str.lower()

# Remove empty news
data = data[data["text"] != ""]

# Keep valid labels
data = data[data["label"].isin(["fake", "real"])]

# Check dataset
if len(data) < 20:
    raise ValueError("Dataset must contain at least 20 valid news samples")

if data["label"].nunique() != 2:
    raise ValueError("Dataset must contain both fake and real labels")

print("Dataset loaded successfully!")
print("Total articles:", len(data))
print("Label distribution:")
print(data["label"].value_counts())

# Split dataset
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    strip_accents="unicode",
    stop_words="english"
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train AI model
model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
)

model.fit(X_train_vector, y_train)

# Evaluate model
predictions = model.predict(X_test_vector)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save trained model
joblib.dump(model, "model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")

print("\nAI Model trained successfully!")
print("model.joblib saved")
print("vectorizer.joblib saved")

