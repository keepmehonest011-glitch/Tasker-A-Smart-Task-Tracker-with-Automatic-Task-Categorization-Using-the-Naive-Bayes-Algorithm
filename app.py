"""Flask prediction API for TaskWise.  Run with:  python app.py"""
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

MODEL_PATH = Path(__file__).parent / "model" / "taskwise_model.joblib"

app = Flask(__name__)
try:  # optional: lets Flutter web (Chrome) call the API; pip install flask-cors
    from flask_cors import CORS
    CORS(app)
except ImportError:
    pass
model = joblib.load(MODEL_PATH)  # loaded once at start-up, not on every request


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    text = str(data.get("text", "")).strip() if isinstance(data, dict) else ""
    if not text:
        return jsonify(error="Task text is required."), 400
    category = model.predict([text])[0]
    return jsonify(category=str(category))


if __name__ == "__main__":
    # Use host="0.0.0.0" only if a physical phone must reach the API over Wi-Fi.
    app.run(host="127.0.0.1", port=5000)
