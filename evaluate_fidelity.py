
import string
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import r2_score, mean_absolute_error

root = Path(__file__).resolve().parent
model = load(root / "models" / "spam_model.joblib")
data = pd.read_csv(root / "models" / "test_messages.csv")
data = data.dropna(subset=["message"]).copy()
data["word_count"] = data["message"].str.split().str.len()
data = data[data["word_count"].between(10, 35)]
selected = pd.concat([
    data[data["label"] == label].sample(n=10, random_state=42)
    for label in [0, 1]
])



def evaluate_fidelity(text, sample_size, seed):
    words = text.split()
    normalized = [
        word.lower().strip(string.punctuation)
        for word in words
    ]
    features = list(dict.fromkeys(normalized))
    indices = [features.index(word) for word in normalized]
    n = len(features)
    rng = np.random.default_rng(seed)

    train_masks = rng.integers(0, 2, size=(sample_size, n))
    train_masks[0] = 1

    test_masks = rng.integers(0, 2, size=(300, n))
    def get_predictions(masks):
        messages = [
            " ".join(
                word for word, index in zip(words, indices)
                if mask[index]
            )
            for mask in masks
        ]
        return model.predict_proba(messages)[:, 1]


    def get_weights(masks):
        similarity = np.sqrt(masks.sum(axis=1) / n)
        return np.exp(-((1 - similarity) ** 2) / (0.25 ** 2))
    y_train = get_predictions(train_masks)
    train_weights = get_weights(train_masks)
    X_train = np.column_stack([
        np.ones(sample_size), train_masks
    ])
    reg = np.eye(n + 1) * 0.01
    reg[0, 0] = 0

    coefficients = np.linalg.solve(
        X_train.T @ (train_weights[:, None] * X_train) + reg,
        X_train.T @ (train_weights * y_train)
    )

    y_test = get_predictions(test_masks)
    test_weights = get_weights(test_masks)
    X_test = np.column_stack([
        np.ones(len(test_masks)), test_masks
    ])

    lime_predictions = X_test @ coefficients

    r2 = r2_score(
        y_test, lime_predictions, sample_weight=test_weights
    )

    mae = mean_absolute_error(
        y_test, lime_predictions, sample_weight=test_weights
    )
    return r2, mae

results = []
for size in [100, 500, 2000]:
    for _, row in selected.iterrows():
        for seed in range(5):
            r2, mae = evaluate_fidelity(
                row["message"], size, seed
            )
            results.append({
                "sample_size": size,
                "label": row["label"],
                "seed": seed,
                "r2": r2,
                "mae": mae
            })

df = pd.DataFrame(results)
output_dir = root / "results"
output_dir.mkdir(exist_ok=True)
df.to_csv(output_dir / "fidelity_results.csv", index=False)
print("\nLIME Local Fidelity Evaluation")
print("_________________________")

for size in [100, 500, 2000]:
    subset = df[df["sample_size"] == size]
    print(f"\nSamples: {size}")
    print(f"Mean R²: {subset['r2'].mean():.4f}")
    print(f"Mean MAE: {subset['mae'].mean():.4f}")
print("\nResults saved to results/fidelity_results.csv")