import pandas as pd
import random

# Base positive and negative sentences
positive_reviews = [
    "Amazing sound quality and great battery life",
    "I love this product",
    "Excellent build quality",
    "Superb performance and clear sound",
    "Very happy with this purchase",
    "Works perfectly without issues",
    "Highly recommend this product",
    "Great value for money",
    "Fantastic device and smooth performance",
    "Outstanding quality and design"
]

negative_reviews = [
    "Worst product ever",
    "Very bad sound quality",
    "Terrible experience and poor performance",
    "Not worth the money",
    "Completely useless device",
    "Battery drains very fast",
    "Very disappointed with this purchase",
    "Poor build quality",
    "Stopped working after few days",
    "Waste of money"
]

data = []

# Generate 500 positive reviews
for _ in range(500):
    sentence = random.choice(positive_reviews)
    modified = sentence + " " + random.choice(["Really impressed.", "Totally satisfied.", "Would buy again.", "Loved it.", "Excellent choice."])
    data.append([modified, 1])

# Generate 500 negative reviews
for _ in range(500):
    sentence = random.choice(negative_reviews)
    modified = sentence + " " + random.choice(["Very frustrating.", "Not recommended.", "Poor quality.", "Extremely disappointed.", "Never buying again."])
    data.append([modified, 0])

# Create DataFrame
df = pd.DataFrame(data, columns=["review", "sentiment"])

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

# Save to CSV
df.to_csv("reviews.csv", index=False)

print("1000 review dataset generated successfully!")