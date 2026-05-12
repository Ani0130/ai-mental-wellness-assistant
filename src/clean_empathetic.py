import pandas as pd
from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

files = [
    "empathetic_train.csv",
    "empathetic_valid.csv",
    "empathetic_test.csv"
]

pairs = []

for f in files:

    print("Processing:", f)

    df = pd.read_csv(
        RAW_DIR / f,
        engine="python",
        on_bad_lines="skip"
    )

    # show columns once so we know structure
    print("Columns:", df.columns.tolist())

    df = df.sort_values(["conv_id", "utterance_idx"])

    for i in range(len(df) - 1):

        row = df.iloc[i]
        next_row = df.iloc[i + 1]

        if row["conv_id"] == next_row["conv_id"]:

            if row["speaker_idx"] != next_row["speaker_idx"]:

                emotion_value = row["emotion"] if "emotion" in df.columns else None

                pairs.append({
                    "user_text": row["utterance"],
                    "bot_reply": next_row["utterance"],
                    "emotion": emotion_value,
                    "source": "empathetic"
                })

clean_df = pd.DataFrame(pairs)

output_path = PROCESSED_DIR / "empathetic_clean.csv"
clean_df.to_csv(output_path, index=False)

print("\nSaved cleaned dataset to:", output_path)
print("Total rows:", len(clean_df))