
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model.joblib"
VECTORIZER_PATH = "vectorizer.joblib"

model = None
vectorizer = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
except Exception as e:
    print("Model loading error:", e)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "AI Fake News Detection API is running",
        "status": "success"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "model_loaded": model is not None and vectorizer is not None
    })


@app.route("/predict", methods=["POST"])
def predict():

    if model is None or vectorizer is None:
        return jsonify({
            "error": "AI model is not trained or loaded yet."
        }), 503

    data = request.get_json(silent=True) or {}

    news = data.get("news", "").strip()
    language = data.get("language", "en")

    if not news:
        return jsonify({
            "error": "Please enter news."
        }), 400

    if language not in ["en", "hi"]:
        return jsonify({
            "error": "Unsupported language."
        }), 400

    try:
        news_vector = vectorizer.transform([news])
        prediction = str(model.predict(news_vector)[0]).lower()

        if prediction in ["fake", "0"]:
            label = "Likely Fake"
        elif prediction in ["real", "1"]:
            label = "Likely Real"
        else:
            label = "Unverified"

        confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(news_vector)[0]
            confidence = round(float(max(probabilities)) * 100, 2)

        return jsonify({
            "label": label,
            "confidence": confidence,
            "message": (
                "This is an AI prediction, not factual verification. "
                "Check reliable sources before trusting the news."
            )
        })

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({
            "error": "Prediction failed."
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
    
