
from pathlib import Path
from itertools import combinations
from time import perf_counter
import numpy as np
import pandas as pd
from real_lime import explain_lime

root = Path(__file__).resolve().parent
test_data = pd.read_csv(root / "models" / "test_messages.csv")
test_data = test_data.dropna(subset=["message"]).copy()
test_data["word_count"] = test_data["message"].str.split().str.len()
test_data = test_data[
    test_data["word_count"].between(10, 35)
]
selected = pd.concat([
    test_data[test_data["label"] == label].sample(
        n=10, random_state=42
    )
    for label in [0, 1]
])

sample_sizes = [100, 500, 2000]
seeds = range(5)
results = []
for sample_size in sample_sizes:
    for _, row in selected.iterrows():
        explanations = []
        start = perf_counter()
        for seed in seeds:
            importance = explain_lime(
                row["message"],
                sample_size=sample_size,
                seed=seed
            )
            top_words = {
                word for word, _ in importance[:5]
            }
            explanations.append(top_words)
        elapsed = perf_counter() - start
        similarities = []
        for a, b in combinations(explanations, 2):
            jaccard = len(a & b) / len(a | b)
            similarities.append(jaccard)
        results.append({
            "sample_size": sample_size,
            "label": row["label"],
            "stability": np.mean(similarities),
            "seconds_per_run": elapsed / len(seeds)
        })

df = pd.DataFrame(results)
output_dir = root/"results"
output_dir.mkdir(exist_ok=True)

df.to_csv(
    output_dir / "stability_results.csv",
    index=False
)

print("\nLIME Stability Evaluation")
print("--------------------------")
for size in sample_sizes:
    for label in [0, 1]:
        subset = df[
            (df["sample_size"] == size) &
            (df["label"] == label)
        ]
        name = "Spam" if label == 1 else "Legitimate"
        stability = subset["stability"].mean() * 100
        runtime = subset["seconds_per_run"].mean()
        print(
            f"{size} samples | {name:10} | "
            f"Stability: {stability:.1f}% | "
            f"Runtime: {runtime:.3f}s"
        )