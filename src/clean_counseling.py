import pandas as pd
from pathlib import Path
import math

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Load raw counseling data ----------
raw_path = RAW_DIR / "counseling_conversations.csv"

print(f"Loading {raw_path} ...")
df = pd.read_csv(raw_path)

print("Raw shape:", df.shape)
print("Columns:", df.columns.tolist())


def safe_str(x):
    """Convert value to string safely."""
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


# ---------- Cleaning ----------
user_texts = []
bot_replies = []

for _, row in df.iterrows():
    context = safe_str(row.get("Context", "")).strip()
    response = safe_str(row.get("Response", "")).strip()

    if context and response:
        user_texts.append(context)
        bot_replies.append(response)

counsel_clean = pd.DataFrame({
    "user_text": user_texts,
    "bot_reply": bot_replies,
    "emotion": [None] * len(user_texts),
    "source":  ["counseling"] * len(user_texts),
})

print("\nCleaned shape:", counsel_clean.shape)
print(counsel_clean.head())

# ---------- Save ----------
output_path = PROCESSED_DIR / "counseling_clean.csv"
counsel_clean.to_csv(output_path, index=False)

print(f"\nSaved cleaned counseling dataset to: {output_path}")
