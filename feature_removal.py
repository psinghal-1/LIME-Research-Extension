
import string
from pathlib import Path
import numpy as np
import pandas as pd
from real_lime import model, explain_lime


root = Path(__file__).resolve().parent
data = pd.read_csv(root / "models" / "test_messages.csv")
data = data.dropna(subset=["message"]).copy()
data["word_count"] = data["message"].str.split().str.len()
data = data[data["word_count"].between(10, 35)]

selected = pd.concat([
    data[data["label"] == label].sample(
        n=20, random_state=42
    )
    for label in [0, 1]
]).reset_index(drop=True)

def normalize(word):
    return word.lower().strip(string.punctuation)

def remove_words(text, selected_words):
    return " ".join(
        word for word in text.split()
        if normalize(word) not in selected_words
    )

results = []
for i, row in selected.iterrows():
    text = row["message"]
    probabilities = model.predict_proba([text])[0]
    predicted_class = int(np.argmax(probabilities))
    original_probability = probabilities[predicted_class]
    for seed in range(5):
        importance = explain_lime(
            text,sample_size=500,seed=seed
        )
        supporting = sorted(
            [
                (word, score if predicted_class == 1 else -score)
                for word, score in importance
                if (score if predicted_class == 1 else -score) > 0
            ],
            key=lambda item: item[1],
            reverse=True
        )

        if len(supporting)<3:
            continue

        top_words = {word for word, _ in supporting[:3]}
        lime_modified = remove_words(text, top_words)
        lime_probability = model.predict_proba(
            [lime_modified]
        )[0, predicted_class]
        lime_drop = original_probability - lime_probability
        rng = np.random.default_rng(1000*i+seed)
        all_features = [word for word, _ in importance]
        random_messages = []

        for _ in range(30):
            random_words = set(
                rng.choice(all_features, size=3,replace=False)
            )
            random_messages.append(
                remove_words(text, random_words)
            )

        random_probabilities = model.predict_proba(
            random_messages
        )[:, predicted_class]

        random_drop = (
            original_probability -random_probabilities.mean()
        )

        results.append({
            "message_id": i,
            "label": row["label"],
            "seed": seed,
            "lime_drop": lime_drop,
            "random_drop": random_drop,
            "difference": lime_drop-random_drop
        })

df = pd.DataFrame(results)
output_dir = root/"results"
output_dir.mkdir(exist_ok=True)
df.to_csv(
    output_dir/ "feature_removal_results.csv",
    index=False
)

print("\nLIME Feature Removal Evaluation")
print("__")
print("Valid evaluations:",len(df))

for label, name in [(0, "Legitimate"),(1,"Spam")]:
    subset = df[df["label"] == label]
    print(f"\n{name} messages:")
    print(
        f"LIME removal: {subset['lime_drop'].mean() * 100:.2f} "
        "percentage points"
    )
    print(
        f"Random removal: {subset['random_drop'].mean() * 100:.2f} "
        "percentage points"
    )
    print(
        f"Difference: {subset['difference'].mean() * 100:+.2f} "
        "percentage points"
    )
print("\nResults saved successfully.")