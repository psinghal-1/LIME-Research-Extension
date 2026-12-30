import string
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load

root = Path(__file__).resolve().parent
model = load(root / "models" / "spam_model.joblib")
test_data = pd.read_csv(root / "models" / "test_messages.csv")
test_message = (
    "Congratulations! You have won a free gift card. "
    "Reply WIN to claim your prize now."
)

original_probability = model.predict_proba([test_message])[0, 1]
print("Original message:", test_message)
print(f"\nSpam probability: {original_probability:.2%}")

def explain_lime(text, sample_size=500, seed=42):
    words = text.split()
    def normalize(word):
        return word.lower().strip(string.punctuation)

    
    features = list(dict.fromkeys(normalize(w) for w in words))
    feature_to_index = {
        word: i for i, word in enumerate(features)
    }
    word_indices = [feature_to_index[normalize(w)] for w in words]
    n = len(features)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0,2, size=(sample_size,n))
    samples[0] = 1
    modified_messages = [
        " ".join(word for word, index in zip(words, word_indices)
            if row[index]
        )
        for row in samples
    ]
    predictions = model.predict_proba(modified_messages)[:,1]
    similarity = np.sqrt(samples.sum(axis=1)/n)
    distances = 1-similarity
    weights = np.exp(-(distances**2)/(0.25**2))
    X = np.column_stack([np.ones(sample_size), samples])
    reg = np.eye(n + 1) * 0.01
    reg[0, 0] = 0
    coefficients = np.linalg.solve(
        X.T @ (weights[:, None] * X) + reg,
        X.T @ (weights*predictions)
    )[1:]

    importance = sorted(
        zip(features,coefficients),
        key=lambda item: abs(item[1]),
        reverse=True
    )
    return importance



explanation = explain_lime(test_message)
print("\nTop 10 most influential words:")
for word, score in explanation[:10]:
    direction = "Spam" if score > 0 else "Legitimate"
    print(f"{word:20} {score:+.4f}  ({direction})")
