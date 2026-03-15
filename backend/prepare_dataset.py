import pandas as pd

# load dataset from project root
df = pd.read_csv("dataset/fake_reviews_dataset.csv")

# keep only needed columns
df = df[["text_", "label"]]

# rename column
df = df.rename(columns={"text_": "text"})

# convert labels
df["label"] = df["label"].map({
    "CG": 1,
    "OR": 0
})

# remove missing rows
df = df.dropna()

# save cleaned dataset
df.to_csv("dataset/processed_reviews.csv", index=False)

print("Dataset cleaned and saved!")
print(df.head())
print(df["label"].value_counts())