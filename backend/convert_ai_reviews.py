import pandas as pd

print("Converting manual AI reviews...")

# Read file
with open("dataset/ai_fake_reviews.txt", "r", encoding="utf-8") as f:
    reviews = f.readlines()

# Clean reviews (each line = one review)
reviews = [r.strip() for r in reviews if r.strip() != ""]

# Create dataframe
df = pd.DataFrame({
    "text": reviews,
    "label": 1   # all are fake
})

# Remove duplicates
df.drop_duplicates(subset=["text"], inplace=True)

print("Total reviews:", len(df))

# Save CSV
df.to_csv("dataset/ai_fake_reviews.csv", index=False)

print("✅ CSV created successfully!")