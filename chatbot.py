"""Intent recognition and response generation."""
import json
from pathlib import Path
import joblib
from preprocess import preprocess  # needed to load the model

ROOT = Path(__file__).parent
THRESHOLD = 0.20
FALLBACK = "Sorry, I did not understand. Try asking about AI, ML, NLP or datasets."

model = joblib.load(ROOT / "models" / "chatbot.joblib")
data = json.loads((ROOT / "data" / "intents.json").read_text(encoding="utf-8"))
responses = {i["tag"]: i["response"] for i in data["intents"]}

def reply(message):
    if not preprocess(message):
        return FALLBACK
    probs = model.predict_proba([message])[0]
    best = probs.argmax()
    if probs[best] < THRESHOLD:
        return FALLBACK
    return responses[model.classes_[best]]
