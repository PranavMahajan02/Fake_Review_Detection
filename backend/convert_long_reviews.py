import pandas as pd

print("Loading datasets...")

# =========================
# 1. TRAIN.CSV (Polarity dataset)
# =========================
df1 = pd.read_csv("dataset/train.csv", header=None)

# Columns: label, title, text
df1.columns = ["label", "title", "text"]

# Keep only text
df1 = df1[["text"]]

# All are genuine reviews → label = 0
df1["label"] = 0


# =========================
# 2. REVIEWS.CSV (Big dataset)
# =========================
df2 = pd.read_csv("dataset/Reviews.csv")

# Check columns once
print("Reviews.csv columns:", df2.columns)

# Use review text
df2 = df2[["Text"]]
df2.rename(columns={"Text": "text"}, inplace=True)

# Genuine reviews
df2["label"] = 0


# =========================
# COMBINE BOTH
# =========================
df = pd.concat([df1, df2], ignore_index=True)

# Clean
df.dropna(inplace=True)
df.drop_duplicates(subset=["text"], inplace=True)

print("After cleaning:", df.shape)


# =========================
# KEEP ONLY LONG REVIEWS
# =========================
df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))

df_long = df[df["word_count"] > 50]

print("Long reviews:", df_long.shape)


# =========================
# FINAL FORMAT
# =========================
df_final = df_long.sample(n=min(20000, len(df_long)), random_state=42)[["text", "label"]]

# Save
df_final.to_csv("dataset/long_genuine_reviews.csv", index=False)

print("✅ Long genuine dataset ready!")