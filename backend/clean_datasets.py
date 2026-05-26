import pandas as pd

print("Cleaning started...")

# =========================
# 1. Clean Amazon dataset
# =========================
df = pd.read_csv("dataset/fake_reviews_dataset.csv")

# Keep only text
df = df[['text_']]

# Rename column
df.rename(columns={'text_': 'text'}, inplace=True)

# Assign label (0 = genuine)
df['label'] = 0

# Remove nulls & duplicates
df.dropna(inplace=True)
df.drop_duplicates(subset=['text'], inplace=True)

print("Cleaned Amazon dataset:", df.shape)

# Save
df.to_csv("dataset/clean_amazon.csv", index=False)


# =========================
# 2. Clean processed dataset
# =========================
df2 = pd.read_csv("dataset/processed_reviews.csv")

# Remove nulls & duplicates
df2.dropna(inplace=True)
df2.drop_duplicates(subset=['text'], inplace=True)

# Check label distribution
print("Before balancing:\n", df2['label'].value_counts())

# Balance dataset
fake = df2[df2['label'] == 1]
real = df2[df2['label'] == 0]

min_size = min(len(fake), len(real))

df2_balanced = pd.concat([
    fake.sample(min_size, random_state=42),
    real.sample(min_size, random_state=42)
])

print("After balancing:\n", df2_balanced['label'].value_counts())

# Save
df2_balanced.to_csv("dataset/clean_processed.csv", index=False)


print("✅ Cleaning completed!")