import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

emotion_map = {
    "sad": "sad", "lonely": "sad", "devastated": "sad", "disappointed": "sad", "nostalgic": "sad",
    "afraid": "fear", "anxious": "fear", "terrified": "fear", "apprehensive": "fear",
    "angry": "angry", "furious": "angry", "annoyed": "angry", "jealous": "angry", "disgusted": "angry",
    "joyful": "happy", "excited": "happy", "proud": "happy", "confident": "happy", "impressed": "happy", "grateful": "happy",
    "guilty": "guilty", "ashamed": "guilty", "embarrassed": "guilty",
    "content": "calm", "caring": "calm", "trusting": "calm", "faithful": "calm", "hopeful": "calm"
}


# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "emotion69k_clean.csv"

# ---------- Load Data ----------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())

# Merge similar emotions
df["emotion"] = df["emotion"].map(emotion_map)
df = df.dropna(subset=["emotion"])

print("New emotion distribution:")
print(df["emotion"].value_counts())


print("\nTop emotion labels:")
print(df["emotion"].value_counts().head(20))


TEXT_COL = "user_text"   
LABEL_COL = "emotion"

df = df.dropna(subset=[TEXT_COL, LABEL_COL])
df[TEXT_COL] = df[TEXT_COL].astype(str).str.lower()


X = df[TEXT_COL]
y = df[LABEL_COL]

# ---------- Train-Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- TF-IDF Vectorization ----------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- Train Model ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ---------- Evaluate ----------
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------- Save Model ----------
joblib.dump(model, MODEL_DIR / "emotion_model.pkl")
joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

print("Model and vectorizer saved in models/ folder")
