from sentence_transformers import SentenceTransformer, util
from flask import Flask, request, jsonify, session 
from flask_cors import CORS
import random
import joblib
from pathlib import Path
import pickle
import re

BASELINE_MODE = False

GENERIC_ADVICE_RESPONSES = [
    "It sounds like you’re dealing with something difficult. Taking a moment to slow down and focus on one small step at a time may help.",
    "When things feel overwhelming, it can help to pause, take a few deep breaths, and remind yourself that you don’t need to solve everything at once.",
    "You might find it helpful to talk about this with someone you trust or write down what’s been bothering you.",
    "Trying small self-care actions—like resting, stepping away briefly, or doing something calming—can sometimes make things feel more manageable.",
    "You’re not alone in feeling this way. Taking gentle, practical steps can help you regain some sense of control."
]

GENERIC_EMPATHETIC_RESPONSES = [
    "That sounds really difficult. I’m here with you.",
    "I’m sorry you’re feeling this way. You don’t have to go through it alone.",
    "It sounds like a lot has been weighing on you lately.",
    "Thank you for sharing this. It’s okay to feel the way you do.",
    "I’m here to listen whenever you feel like sharing more."
]

CRISIS_KEYWORDS = [
    "suicide",
    "kill myself",
    "want to die",
    "end my life",
    "hurt myself",
    "self harm",
    "i don't want to live",
    "i want to disappear"
]

CRISIS_RESPONSE = (
    "I'm really sorry that you're feeling this way. "
    "You deserve support and you don't have to go through this alone. "
    "If you can, please consider reaching out to someone you trust or a mental health professional. "
    "If you're in immediate danger, please contact your local emergency number or a suicide prevention helpline."
)

EMOTION_PREFIX = {
    "sad": [
        "I'm really sorry you're feeling this way.",
        "That sounds really difficult.",
        "I'm sorry you're going through this.",
        "It sounds like you're dealing with a lot."
    ],
    "fear": [
        "That sounds really stressful or worrying.",
        "It seems like something is making you anxious."
    ],
    "angry": [
        "It sounds like something frustrating happened.",
        "That must feel really frustrating."
    ],
    "guilty": [
        "It seems like something has been weighing on your mind.",
        "It sounds like you're carrying some heavy feelings."
    ],
    "happy": [
        "I'm glad you're sharing this with me.",
        "That sounds like a positive moment."
    ],
    "calm": [
        "It sounds like you're reflecting on things calmly.",
        "You seem to be thinking things through carefully."
    ]
}

PROBLEM_KEYWORDS = [
    "relationship",
    "breakup",
    "divorce",
    "ended",
    "family",
    "parents",
    "job",
    "work",
    "boss",
    "money",
    "stress",
    "exam",
    "school",
    "college"
]

SIMILARITY_THRESHOLD = 0.65



app = Flask(__name__)
app.secret_key = "mental_wellness_secret"
CORS(app)
# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

EMP_EMB_PATH = MODEL_DIR / "emp_embeddings.pkl"
COUNSEL_EMB_PATH = MODEL_DIR / "counsel_embeddings.pkl"

model = joblib.load(MODEL_DIR / "emotion_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

import pandas as pd






EMP_PATH = BASE_DIR / "data" / "processed" / "empathetic_clean.csv"
emp_df = pd.read_csv(EMP_PATH)

# ---------- Counseling Dataset ----------
COUNSEL_PATH = BASE_DIR / "data" / "processed" / "counseling_clean.csv"
counsel_df = pd.read_csv(COUNSEL_PATH)

st_model = SentenceTransformer('all-MiniLM-L6-v2')

# Clean user_text column
counsel_df["user_text"] = counsel_df["user_text"].astype(str).str.lower()
counsel_df["user_text"] = counsel_df["user_text"].str.replace(r"[^a-z\s]", "", regex=True)
counsel_df["user_text"] = counsel_df["user_text"].str.replace(r"\s+", " ", regex=True).str.strip()

print("Total counseling rows:", len(counsel_df))

if len(counsel_df) > 0:
    if COUNSEL_EMB_PATH.exists():
        print("Loading counseling embeddings...")
        with open(COUNSEL_EMB_PATH, "rb") as f:
            counsel_embeddings = pickle.load(f)
    else:
        print("Generating counseling embeddings (first time)...")
        counsel_embeddings = st_model.encode(counsel_df["user_text"].tolist(), convert_to_tensor=True)
        with open(COUNSEL_EMB_PATH, "wb") as f:
            pickle.dump(counsel_embeddings, f)
else:
    counsel_embeddings = None
    print("WARNING: Counseling dataset is empty.")

# Clean user_text column
emp_df["user_text"] = emp_df["user_text"].astype(str).str.lower()
emp_df["user_text"] = emp_df["user_text"].str.replace(r"[^a-z\s]", "", regex=True)
emp_df["user_text"] = emp_df["user_text"].str.replace(r"\s+", " ", regex=True).str.strip()

print("Total empathetic rows:", len(emp_df))

if len(emp_df) > 0:
    if EMP_EMB_PATH.exists():
        print("Loading empathetic embeddings...")
        with open(EMP_EMB_PATH, "rb") as f:
            emp_embeddings = pickle.load(f)
    else:
        print("Generating empathetic embeddings (first time)...")
        emp_embeddings = st_model.encode(emp_df["user_text"].tolist(), convert_to_tensor=True)
        with open(EMP_EMB_PATH, "wb") as f:
            pickle.dump(emp_embeddings, f)
else:
    emp_embeddings = None
    print("WARNING: Empathetic dataset is empty.")

if emp_embeddings is not None:
    emp_embeddings = emp_embeddings.cpu()

if counsel_embeddings is not None:
    counsel_embeddings = counsel_embeddings.cpu()


# ---------- Clean Input ----------
def clean_input(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
def clean_reply(text):
    text = text.replace("_comma_", ",")
    text = text.replace("_period_", ".")
    text = text.replace("_question_", "?")
    return text
def detect_intent(text, emotion):
    text = text.lower()

    advice_phrases = [
        "what should i do",
        "how can i",
        "any advice",
        "should i",
        "help me"
    ]

    reflection_phrases = [
        "lately",
        "these days",
        "i have been",
        "i think"
    ]

    emotional_words = [
    # general feeling expressions
    "feel", "feeling", "felt",

    # sadness / low mood
    "sad", "low", "down", "empty", "hopeless", "helpless",
    "lonely", "alone", "worthless", "numb", "cry", "crying",

    # stress / exhaustion
    "tired", "exhausted", "drained", "burnt", "burned",
    "overwhelmed", "stressed", "pressure",

    # anger / frustration
    "angry", "anger", "upset", "frustrated", "frustration",
    "irritated", "annoyed", "mad", "furious",

    # anxiety / fear
    "anxious", "anxiety", "worried", "worry",
    "scared", "fear", "afraid", "panic", "panicking",
    "nervous", "tense", "uneasy",

    # guilt / shame
    "guilty", "shame", "ashamed", "regret", "regretful",

    # hurt / emotional pain
    "hurt", "broken", "rejected", "betrayed",

    # mental strain
    "confused", "lost", "trapped", "stuck"
    ]


    # 1. Advice first
    for p in advice_phrases:
        if p in text:
            return "seeking_advice"

    # 2. Venting = emotion + emotional language
    if emotion in ["sad", "angry", "fear", "guilty"]:
        for w in emotional_words:
            if w in text:
                return "venting"

    # 3. Reflection
    for p in reflection_phrases:
        if p in text:
            return "self_reflection"

    return "unknown"




# ---------- Routes ----------
@app.route("/")
def home():
    return "Mental Wellness Bot API is running."

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_text = data.get("message", "")

    if "history" not in session:
        session["history"] = []
    
    if "recent_replies" not in session:
        session["recent_replies"] = []

    if "emotion_history" not in session:
        session["emotion_history"] = []

    if not user_text:
        return jsonify({"error": "No message provided"}), 400
    
    # get last bot reply (for repetition control)
    last_bot_reply = ""
    for item in reversed(session["history"]):
        if item["role"] == "bot":
            last_bot_reply = item["message"]
            break

    clean_text = clean_input(user_text)
    dataset_used = "none"
    
    previous_message = ""

    for item in reversed(session["history"]):
        if item["role"] == "user":
            previous_message = item["message"]
            break

    for word in CRISIS_KEYWORDS:
        if word in clean_text:
            session["history"].append({"role": "user", "message": clean_text})
            session["history"].append({"role": "bot", "message": CRISIS_RESPONSE})
            session["history"] = session["history"][-6:]

            return jsonify({
                "user_message": user_text,
                "emotion": "crisis_detected",
                "intent": "crisis",
                "dataset_used": "safety_layer",
                "bot_reply": CRISIS_RESPONSE
            })
    vec = vectorizer.transform([clean_text])
    emotion = model.predict(vec)[0]
    user_embedding = st_model.encode(clean_text, convert_to_tensor=True)

    print("DEBUG: embedding created")

    # Override emotion for strong negative phrases
    negative_keywords = ["broken", "hurt", "sad", "cry", "pain", "upset", "lonely"]

    if any(word in clean_text for word in negative_keywords):
        emotion = "sad"

    session["emotion_history"].append(emotion)
    session["emotion_history"] = session["emotion_history"][-5:]

    recent_negative = ["sad", "fear", "guilty", "angry"]

    last_three = session["emotion_history"][-3:]

    negative_trend = False
    if len(last_three) == 3 and all(e in ["sad", "fear", "guilty", "angry"] for e in last_three):
        negative_trend = True
    
    intent = detect_intent(clean_text, emotion)
    is_repeat = any(word in clean_text for word in ["again", "still"])

    # Dataset routing
    use_dataset = "empathetic"

    for word in PROBLEM_KEYWORDS:
        if word in clean_text:
            use_dataset = "counseling"
            break

    # Reply selection logic (STEP 3)

    if intent == "seeking_advice" and not BASELINE_MODE:
        # Return a generic, reusable advice response
        reply = GENERIC_ADVICE_RESPONSES[
            hash(clean_text) % len(GENERIC_ADVICE_RESPONSES)
        ]

    elif emp_embeddings is not None and len(emp_df) > 0:

        print("DEBUG: entered similarity block")

        # ----- Empathetic similarity -----
        emp_sims = util.cos_sim(user_embedding, emp_embeddings)[0]
        #Get top 3 matches
        top_results = emp_sims.topk(10)
        top_indices = top_results.indices.tolist()
        emp_idx = top_indices[0]
        emp_score = emp_sims[emp_idx].item()

        print("DEBUG: emp_score =", emp_score)

        # ----- Counseling similarity -----
        if counsel_embeddings is not None and len(counsel_df) > 0:
            counsel_sims = util.cos_sim(user_embedding, counsel_embeddings)[0]
            counsel_idx = counsel_sims.argmax().item()
            counsel_score = counsel_sims[counsel_idx].item()
        else:
            counsel_score = 0

        # ----- Choose best dataset -----
        if use_dataset == "empathetic" and emp_score >= SIMILARITY_THRESHOLD:

            if BASELINE_MODE:
                # simple baseline: pick top result only
                for idx in top_indices:
                    reply = emp_df.iloc[idx]["bot_reply"]
                    dataset_used = "empathetic"
                    break
            else:
                reply = None
                valid_candidates = []

                for idx in top_indices:
                    candidate = emp_df.iloc[idx]["bot_reply"]

                    # (KEEP ALL YOUR FILTERS HERE — no change)

                    valid_candidates.append(candidate)

                if valid_candidates:
                    reply = random.choice(valid_candidates[:3])
                    dataset_used = "empathetic"
                else:
                    reply = random.choice([
                        "That sounds really difficult. I'm here with you.",
                        "I'm really sorry you're feeling this way. Do you want to share more?",
                        "It seems like this has been weighing on you. You don’t have to go through it alone."
                    ])
                    dataset_used = "fallback"
            


        elif use_dataset == "counseling" and counsel_score >= SIMILARITY_THRESHOLD:
            candidate = counsel_df.iloc[counsel_idx]["bot_reply"]

            clinical_terms = ["ptsd", "emdr", "cognitive processing", "diagnosis", "treatment plan", "clinician", "therapy sessions"]
            #filter overly clinical replies
            if BASELINE_MODE:
                reply = candidate
                dataset_used = "counseling"
            else:
                if any(term in candidate.lower() for term in clinical_terms):
                    reply = random.choice(GENERIC_EMPATHETIC_RESPONSES)
                    dataset_used = "fallback"
                else:
                    reply = candidate
                    dataset_used = "counseling"
        else:
            reply = GENERIC_EMPATHETIC_RESPONSES[
                hash(clean_text) % len(GENERIC_EMPATHETIC_RESPONSES)
            ]
            dataset_used = "fallback"

    else:
        reply = "I'm here to listen. Tell me more."


    reply = clean_reply(reply)

    if not BASELINE_MODE:

        # -------- SMART SAFETY + REWRITE LAYER --------

        unsafe_patterns = [
            "trump", "president", "war", "weed", "drug",
            "government", "politics",
            "because of", "that's why",
        ]

        # if reply is unsafe → fallback
        if any(p in reply.lower() for p in unsafe_patterns):
            reply = random.choice([
                "That sounds really difficult. I'm here with you.",
                "I'm really sorry you're feeling this way. Do you want to share more?",
                "It seems like this has been weighing on you. You don’t have to go through it alone."
            ])
        else:
        # lightly rewrite instead of replacing
            reply = reply.split(".")[0]  # keep only first sentence
    
            # attach safe empathetic ending
            reply += ". " + random.choice([
                "I'm here to listen if you want to share more.",
                "You don’t have to go through this alone.",
                "Do you want to talk more about what's been on your mind?"
            ])

        # remove duplicate sentences
        sentences = reply.split(". ")
        unique_sentences = []

        for s in sentences:
            s_clean = s.strip().lower()
            if s_clean and s_clean not in [x.lower() for x in unique_sentences]:
                unique_sentences.append(s.strip())

        reply = ". ".join(unique_sentences)

        # limit repeated emotional phrases
        apology_phrases = [
            "i'm sorry",
            "i am sorry",
            "sorry",
            "that sounds",
            "it sounds like",
            "i understand"
        ]


        used_phrases = set()

        new_sentences = []
        for sentence in reply.split(". "):
            sentence_lower = sentence.lower()
    
            skip = False
            for phrase in apology_phrases:
                if phrase in sentence_lower:
                    if phrase in used_phrases:
                        skip = True
                        break
                    used_phrases.add(phrase)
    
            if not skip:
                new_sentences.append(sentence)

        reply = ". ".join(new_sentences)

        # STEP 4 — fix repeated structures
        reply = reply.replace(
            "I'm sorry you're feeling this way. I'm sorry to hear that.",
            "I'm really sorry you're feeling this way."
        )
        reply = reply.replace("It sounds like. It sounds like", "It sounds like")

        # STEP 5 — variation injection
        if reply.count("It sounds like") > 1:
            reply = reply.replace("It sounds like", random.choice([
                "It seems like",
                "It feels like",
                "It looks like"
            ]), 1)

        # improve natural tone
        reply = reply.replace("feeling lonely isn’t a good thing.", "feeling lonely can be really hard.")
        reply = reply.replace("Oh man.", "")
        reply = reply.replace("That’s so sad.", "That sounds really hard.")

        # shorten very long replies
        if len(reply.split()) > 60:
            reply = " ".join(reply.split()[:60]) + "..."

        # soften robotic tone
        reply = reply.replace("I can relate,","")
        reply = reply.replace("I think ","")
        reply = reply.strip()
    
        # Expand very short replies to make them sound natural
        if len(reply.split()) <=3:
            expansions = [
            "I'm here to listen if you'd like to share more.",
            "You can tell me more about what's been on your mind.",
            "If you feel comfortable, you can talk more about it.",
            "I'm here with you if you want to share more."
            ]
            reply = reply + " " + random.choice(expansions)
    
        # Replace weak replies
        weak_replies = ["are you", "really", "why?"]
        if reply.lower().strip() in weak_replies:
            reply = "I'm here with you. Do you want to talk a little more about what's making you feel this way?"

        if emotion in EMOTION_PREFIX:
            prefix = random.choice(EMOTION_PREFIX.get(emotion, [""]))
    
            if prefix and prefix.lower() not in reply.lower() and not any(
                p in reply.lower() for p in ["i'm sorry", "that sounds", "it sounds like"]
            ):
                reply = prefix + " " + reply

        if negative_trend:
            reply = (
                "It seems like this has been weighing on you for a while. "
                + reply + " You don't have to go through this alone. I'm here to listen."
            )
        if is_repeat:
            if not any(p in reply.lower() for p in ["it sounds like", "it seems like", "it feels like"]):
                reply = "It sounds like this feeling is staying with you. " + reply
    
        # escalation for prolonged distress
        if negative_trend and is_repeat:
            reply += " If things have been feeling this heavy for a while, it might really help to talk to someone you trust or a professional."
    
        # strengthen support for vulnerable statements
        if ("by myself" in clean_text or "alone" in clean_text) and "handle everything on your own" not in reply.lower():
            reply += " You don’t have to handle everything on your own—I’m here with you. Do you want to tell me what feels hardest right now?"
    
    session["history"].append({"role": "user", "message": clean_text})
    session["history"].append({"role": "bot", "message": reply})

    if "recent_replies" not in session:
        session["recent_replies"] = []
    session["recent_replies"].append(reply)

    # keep only last 5 replies
    session["recent_replies"] = session["recent_replies"][-5:]  
    session["history"] = session["history"][-6:]

    return jsonify({
        "user_message": user_text,
        "emotion": emotion,
        "intent": intent,
        "dataset_used": dataset_used,
        "bot_reply": reply
    })


# ---------- Run ----------
if __name__ == "__main__":
    app.run(debug=False)
