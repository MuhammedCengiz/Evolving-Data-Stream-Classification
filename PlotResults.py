import json

import matplotlib.pyplot as plt

models = [("awe", "AWE", "#c42121", "o"),
          ("arf", "ARF", "#fcb501", "s"),
          ("dwm", "DWM", "#2ab52a", "^"),
          ("samknn", "SAM-kNN", "#1f46b9", "D"),
          ("lb", "Leveraging Bagging", "#df7a06", "v"),
          ("mlp", "MLP", "#A72DA9", "P"),]

datasets = ["Hyperplane", "Waveform", "Rialto", "Spam"]

def load_result(model_prefix: str, dataset: str):
    with open(f"Results/{model_prefix}_{dataset}.json", "r", encoding="utf-8") as f:
        return json.load(f)

def plot_dataset_comparison(dataset: str):
    plt.figure(figsize=(8, 4.8))

    for prefix, label, color, marker in models:
        data = load_result(prefix, dataset)
        acc_pct = data["overall_accuracy"] * 100
        plt.plot(
            data["eval_points"],
            data["prequential_accuracies"],
            label=f"{label} ({acc_pct:.2f}%)",
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
        )

    plt.title(f"Prequential Accuracy Comparison - {dataset}")
    plt.xlabel("Instances")
    plt.ylabel("Prequential Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(f"Figures/comparison_{dataset}.png", dpi=300)
    plt.close()

if __name__ == "__main__":

    for dataset in datasets:
        plot_dataset_comparison(dataset)