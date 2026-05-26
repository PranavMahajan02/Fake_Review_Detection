import pandas as pd

print("Merging datasets...")

# =========================
# LOAD DATASETS
# =========================
df1 = pd.read_csv("dataset/clean_amazon.csv")
df2 = pd.read_csv("dataset/clean_processed.csv")
df3 = pd.read_csv("dataset/processed_reviews_2.csv")
df4 = pd.read_csv("dataset/fake.csv")
df5 = pd.read_csv("dataset/long_genuine_reviews.csv")
df6 = pd.read_csv("dataset/ai_fake_reviews.csv")   # ✅ ADD THIS


# =========================
# FIX COLUMN NAMES
# =========================
if 'review' in df4.columns:
    df4.rename(columns={'review': 'text'}, inplace=True)


# =========================
# STANDARDIZE FUNCTION
# =========================
def standardize(df, name):
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError(f"{name} must contain 'text' and 'label' columns")
    return df[['text', 'label']]


df1 = standardize(df1, "clean_amazon.csv")
df2 = standardize(df2, "clean_processed.csv")
df3 = standardize(df3, "processed_reviews_2.csv")
df4 = standardize(df4, "fake.csv")
df5 = standardize(df5, "long_genuine_reviews.csv")
df6 = standardize(df6, "ai_fake_reviews.csv")   # ✅ ADD THIS


# =========================
# MERGE ALL DATASETS
# =========================
df = pd.concat([df1, df2, df3, df4, df5, df6], ignore_index=True)

print("After merge:", df.shape)


# =========================
# CLEANING
# =========================
df.dropna(inplace=True)
df = df[df['text'].str.strip() != ""]
df.drop_duplicates(subset=['text'], inplace=True)

print("After cleaning:", df.shape)


# =========================
# SHUFFLE
# =========================
df = df.sample(frac=1, random_state=42).reset_index(drop=True)


# =========================
# CHECK DISTRIBUTION
# =========================
print("\nBefore balancing:")
print(df['label'].value_counts())


# =========================
# BALANCE DATASET
# =========================
fake = df[df['label'] == 1]
real = df[df['label'] == 0]

min_size = min(len(fake), len(real))

df_balanced = pd.concat([
    fake.sample(n=min_size, random_state=42),
    real.sample(n=min_size, random_state=42)
])

df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nAfter balancing:")
print(df_balanced['label'].value_counts())


# =========================
# SAVE FINAL DATASET
# =========================
df_balanced.to_csv("dataset/final_dataset.csv", index=False)

print("\n✅ Final BALANCED dataset ready!")
print("Final shape:", df_balanced.shape)