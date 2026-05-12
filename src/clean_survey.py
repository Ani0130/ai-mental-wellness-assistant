import pandas as pd
from pathlib import Path
import math

#---------Paths------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

#---------load raw survey--------------
raw_path = RAW_DIR / "survey.csv"

print(f"loading {raw_path} ...")
df = pd.read_csv(raw_path)

print("Raw Shape:", df.shape)
print("Columns:", df.columns.tolist())

def safe_str(x):
    if isinstance(x,str):
        return x
    if x is None or (isinstance(x,float) and math.isnan(x)):
        return ""
    return str(x)


#-------------cleaning---------------
texts = []

#we use only comments column
for _, row in df.iterrows():
    comment = safe_str(row.get("comments", "")).strip()

    if comment and len(comment) >=10:
        texts.append(comment)

survey_clean = pd.DataFrame({
    "user_text": texts,
    "bot_reply": [None] * len(texts),
    "emotion": [None] * len(texts),
    "source": ["survey"] * len(texts),
})

print("\nCleaned shape:", survey_clean.shape)
print(survey_clean.head())

#---------save---------------
output_path = PROCESSED_DIR / "survey_clean.csv"
survey_clean.to_csv(output_path, index= False)

print(f"\nSaved cleaned survey dataset to: {output_path}")