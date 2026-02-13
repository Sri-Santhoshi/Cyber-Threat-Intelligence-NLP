from flask import Flask, request, jsonify
import pickle
from pymongo import MongoClient
from datetime import datetime

app = Flask(__name__)

# Load model
model, vectorizer = pickle.load(open("models/model.pkl", "rb"))

# MongoDB connection
client = MongoClient("mongodb://host.docker.internal:27017/")
db = client["cyber_db"]
collection = db["logs"]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    log_text = data["log"]

    X = vectorizer.transform([log_text])
    prediction = model.predict(X)[0]

    # Store in MongoDB
    collection.insert_one({
        "log": log_text,
        "prediction": prediction,
        "timestamp": datetime.now()
    })

    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

