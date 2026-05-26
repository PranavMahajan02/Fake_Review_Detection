import pandas as pd
import random
import time
from google import genai

# 🔐 NEW API KEY
client = genai.Client(api_key="AIzaSyBmzTFODPXwPM9OrQSMqhl9jrxlanY-qb0")

print("Generating AI reviews using Gemini...")

prompts = [
    "Write a short realistic product review.",
    "Write a long detailed product review.",
    "Write an emotional review.",
    "Write a negative but realistic review.",
    "Write a promotional review.",
    "Write a casual human-like review.",
    "Write a technical review.",
    "Write a comparison review."
]

reviews = []
TOTAL = 100   # keep low first

for i in range(TOTAL):
    prompt = random.choice(prompts)

    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash-latest",
            contents=prompt
        )

        text = response.text.strip().replace("\n", " ")

        if len(text) > 20:
            reviews.append(text)

        print(f"{i+1}/{TOTAL} generated")

        time.sleep(1)

    except Exception as e:
        print("Error:", e)
        time.sleep(2)

df = pd.DataFrame({
    "text": reviews,
    "label": 1
})

df.drop_duplicates(subset=["text"], inplace=True)

df.to_csv("dataset/ai_fake_reviews_auto.csv", index=False)

print("✅ Gemini dataset ready!")