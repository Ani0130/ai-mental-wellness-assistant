import joblib
from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "emotion_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

# ---------- Emotion to Response Map ----------
responses = {
    "sad": "I'm really sorry you're feeling this way. Want to talk about it?",
    "fear": "That sounds scary. I'm here with you.",
    "angry": "That sounds really upsetting. What happened?",
    "happy": "That's great to hear! What made you feel this way?",
    "guilty": "It sounds like something is weighing on you. Want to talk about it?",
    "calm": "It sounds like you're feeling peaceful or hopeful."

}

def get_response(text):
    vec = vectorizer.transform([text.lower()])
    emotion = model.predict(vec)[0]

    reply = responses.get(emotion, "I'm here to listen. Tell me more.")
    return emotion, reply

# ---------- Chat Loop ----------
print("Mental Wellness Bot (type 'exit' to quit)\n")
print("Model emotions:", model.classes_)


while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Bot: Take care. You're not alone.")
        break

    emotion, reply = get_response(user_input)
    print(f"Bot ({emotion}): {reply}")
