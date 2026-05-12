import pandas as pd
from pathlib import Path
import math

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent  # mental_wellness_bot/
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Load the raw emotion 69k data ----------
raw_path = RAW_DIR / "emotion-emotion_69k.csv"

print(f"Loading {raw_path} ...")
df = pd.read_csv(raw_path, engine="python", on_bad_lines="skip")

print("Raw shape:", df.shape)
print("Columns:", df.columns.tolist())

# We expect columns something like:
# ['Unnamed: 0', 'Situation', 'emotion',
#  'empathetic_dialogues', 'labels', 'Unnamed: 5', 'Unnamed: 6']


def safe_str(x):
    """Convert to string safely, treating NaN as empty string."""
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


def extract_customer_text(dialogue: str) -> str:
    """
    From a string like 'Customer :...\\nAgent :',
    extract the part after 'Customer :' only.
    """
    text = safe_str(dialogue)

    # Try a few possible markers just in case of small format changes
    markers = ["Customer :", "customer :", "Customer:", "customer:"]
    for m in markers:
        if m in text:
            # Take everything after the marker
            text = text.split(m, 1)[1]
            break

    # Also remove any trailing 'Agent :' if present
    agent_markers = ["Agent :", "agent :", "Agent:", "agent:"]
    for m in agent_markers:
        if m in text:
            text = text.split(m, 1)[0]

    return text.strip()


# ---------- Build the cleaned dataframe ----------
user_texts = []
bot_replies = []
emotions = []

for _, row in df.iterrows():
    user_text = extract_customer_text(row.get("empathetic_dialogues", ""))
    bot_reply = safe_str(row.get("labels", "")).strip()
    emotion   = safe_str(row.get("emotion", "")).strip()

    # Only keep rows that actually have both sides of a conversation
    if user_text and bot_reply:
        user_texts.append(user_text)
        bot_replies.append(bot_reply)
        emotions.append(emotion if emotion else None)

emotion69k_clean = pd.DataFrame({
    "user_text": user_texts,
    "bot_reply": bot_replies,
    "emotion":  emotions,
    "source":   ["emotion69k"] * len(user_texts),
})

print("\nCleaned shape:", emotion69k_clean.shape)
print(emotion69k_clean.head())

# ---------- Save ----------
output_path = PROCESSED_DIR / "emotion69k_clean.csv"
emotion69k_clean.to_csv(output_path, index=False)
print(f"\nSaved cleaned emotion69k data to: {output_path}")
