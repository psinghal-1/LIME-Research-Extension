
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent


df = pd.read_csv(
    root / "results" / "stability_results.csv"
)
summary = df.groupby(
    ["sample_size", "label"]
).agg(
    mean_stability=("stability", "mean"),
    std_stability=("stability", "std"),
    mean_runtime=("seconds_per_run", "mean")
).reset_index()

plots_dir = root/"plots"
plots_dir.mkdir(exist_ok=True)
labels = {
    0: "Legitimate",
    1: "Spam"
}

# Plot 1: Explanation stability
fig, ax = plt.subplots(figsize=(8, 5))
for label, name in labels.items():
    subset = summary[summary["label"] == label]
    ax.plot(
        subset["sample_size"],
        subset["mean_stability"] * 100,
        marker="o",
        label=name
    )

ax.set_title("LIME Explanation Stability vs Sample Size")
ax.set_xlabel("Number of Perturbation Samples")
ax.set_ylabel("Mean Top-5 Jaccard Agreement (%)")
ax.set_xticks([100, 500, 2000])
ax.set_ylim(0, 105)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(plots_dir / "stability.png", dpi=300)
plt.close(fig)

# Plot 2: Runtime compare
fig, ax = plt.subplots(figsize=(8, 5))

for label, name in labels.items():
    subset = summary[summary["label"] == label]

    ax.plot(
        subset["sample_size"],
        subset["mean_runtime"],
        marker="o",
        label=name
    )

ax.set_title("LIME Runtime vs Sample Size")
ax.set_xlabel("Number of Perturbation Samples")
ax.set_ylabel("Mean Runtime per Explanation (seconds)")
ax.set_xticks([100, 500, 2000])
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(plots_dir / "runtime.png", dpi=300)
plt.close(fig)
summary.to_csv(
    plots_dir / "summary.csv",
    index=False
)

print("Saved stability.png")
print("Saved runtime.png")
print("Saved summary.csv")
