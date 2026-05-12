import pandas as pd
from pathlib import Path
import math

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Load raw form data ----------
raw_path = RAW_DIR / "form_data.csv"

print(f"Loading {raw_path} ...")
df = pd.read_csv(raw_path, engine="python", on_bad_lines="skip")
print("Raw shape:", df.shape)
print("Columns:")
for c in df.columns:
    print(f"- {repr(c)}")

# We want the free-text columns:
# Q16, Q18, Q24, Q25, Q27 (by question number, not exact full text)

wanted_prefixes = ["Q16.", "Q18.", "Q24.", "Q25.", "Q27."]

TEXT_COLUMNS = []
for col in df.columns:
    stripped = col.strip()
    for pref in wanted_prefixes:
        if stripped.startswith(pref):
            TEXT_COLUMNS.append(col)
            break

print("\nDetected text columns to use:")
for c in TEXT_COLUMNS:
    print(f"- {repr(c)}")

def safe_str(x):
    """Make value a clean string, ignore NaNs."""
    if isinstance(x, str):
        return x.strip()
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x).strip()

entries = []

for _, row in df.iterrows():
    for col in TEXT_COLUMNS:
        text_val = safe_str(row[col])
        if text_val:  # keep only non-empty text
            entries.append({
                "user_text": text_val,
                "emotion": None,
                "role": "user",
                "reply": None,
                "intent": None,
                "source": "form_data"
            })

form_clean = pd.DataFrame(entries)

print("\nCleaned form data shape:", form_clean.shape)
print(form_clean.head())

output_path = PROCESSED_DIR / "formdata_clean.csv"
form_clean.to_csv(output_path, index=False)
print(f"\nSaved cleaned form data to: {output_path}")
