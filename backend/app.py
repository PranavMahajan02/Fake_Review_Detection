from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)

print("Loading trained fake review model...")

MODEL_PATH = "backend/fake_review_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

print("Model loaded!")

def detect_review(review):

    inputs = tokenizer(review, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)

    fake_prob = probs[0][1].item()
    trust_score = 1 - fake_prob

    if fake_prob > 0.5:
        prediction = "Fake"
    else:
        prediction = "Genuine"

    return prediction, round(fake_prob*100,2), round(trust_score*100,2)


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    review = data["review"]

    prediction, fake_prob, trust_score = detect_review(review)

    return jsonify({
        "prediction": prediction,
        "fake_probability": fake_prob,
        "trust_score": trust_score
    })


if __name__ == "__main__":
    app.run(port=5000)