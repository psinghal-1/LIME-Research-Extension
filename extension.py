
import numpy as np
from lime import model, test_email

def explain(sample_size, seed):
    words = test_email.split()
    n = len(words)

    rng = np.random.default_rng(seed)
    samples = rng.integers(0, 2, size=(sample_size, n))
    samples[0] = 1
    modified = [
        " ".join(w for w, keep in zip(words, row) if keep)
        for row in samples
    ]
    predictions = model.predict_proba(modified)[:, 1]

    similarity = np.sqrt(samples.sum(axis=1) / n)
    weights = np.exp(-((1 - similarity) ** 2) / (0.25 ** 2))
    X = np.column_stack([np.ones(sample_size), samples])
    reg = np.eye(n + 1) * 0.01
    reg[0, 0] = 0
    coefficients = np.linalg.solve(
        X.T @ (weights[:, None] * X) + reg,
        X.T @ (weights * predictions)
    )[1:]
    # Return top 3 imp
    return set(np.argsort(np.abs(coefficients))[-3:])


for sample_size in [100, 500,2000]:
    results = []
    for seed in range(5):
        results.append(explain(sample_size,seed))
    overlaps = []
    for i in range(5):
        for j in range(i+1,5):
            overlap = len(results[i] & results[j]) /3
            overlaps.append(overlap)

    stability = np.mean(overlaps) * 100
    print(f"\nSamples: {sample_size}")
    print(f"Average top-3 agreement: {stability:.1f}%")
    print("First run top words:",
          [test_email.split()[i] for i in sorted(results[0])])
