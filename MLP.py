import json
import time

import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from skmultiflow.data import FileStream


def mlp_evaluate(csv_path: str, dataset_name: str = "", n_windows: int = 20):
    start_time = time.perf_counter()
    stream = FileStream(csv_path)

    total_samples = stream.n_remaining_samples()
    window_size = total_samples // n_windows

    mlp = MLPClassifier(hidden_layer_sizes=(16, 16))

    total_correct = 0
    window_correct = 0
    window_count = 0
    seen_samples = 0
    evaluated_samples = 0

    prequential_accs = []
    eval_points = []

    #Initial partial_fit to initialize weights
    if stream.has_more_samples():
        X_init, y_init = stream.next_sample()
        mlp.partial_fit(X_init, y_init, classes=stream.target_values)
        seen_samples += 1

    while stream.has_more_samples():
        X, y = stream.next_sample()

        # Test
        y_pred = mlp.predict(X)
        if y_pred[0] == y[0]:
            total_correct += 1
            window_correct += 1
        window_count += 1
        seen_samples += 1
        evaluated_samples += 1

        # Train
        mlp.partial_fit(X, y, classes=stream.target_values)

        if window_count == window_size and len(prequential_accs) < n_windows:
            window_acc = window_correct / window_count
            prequential_accs.append(window_acc)
            eval_points.append(seen_samples)
            window_correct = 0
            window_count = 0

            if dataset_name:
                elapsed = time.perf_counter() - start_time
                print(
                    f"[MLP | {dataset_name}] Window {len(prequential_accs):2d}/{n_windows} "
                    f"({seen_samples}/{total_samples}) | Window Acc: {window_acc:.4f} | "
                    f"Elapsed: {elapsed:.1f}s",
                    flush=True,
                )

    if window_count > 0 and len(prequential_accs) < n_windows:
        window_acc = window_correct / window_count
        prequential_accs.append(window_acc)
        eval_points.append(seen_samples)

        if dataset_name:
            elapsed = time.perf_counter() - start_time
            print(
                f"[MLP | {dataset_name}] Window {len(prequential_accs):2d}/{n_windows} "
                f"({seen_samples}/{total_samples}) | Window Acc: {window_acc:.4f} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True,
            )

    overall_acc = total_correct / evaluated_samples
    elapsed_seconds = time.perf_counter() - start_time
    return overall_acc, eval_points, prequential_accs, elapsed_seconds, total_samples, window_size


def plot_prequential(eval_points, prequential_accs, dataset, overall_acc):
    plt.plot(eval_points, prequential_accs, marker="o", linewidth=1.8, label="Prequential")
    plt.title(f"MLP Prequential Accuracy - {dataset}")
    plt.axhline(overall_acc, color="red", linestyle="--", label=f"Overall: {overall_acc:.4f}")
    plt.legend(loc="lower right")
    plt.xlabel("Instances")
    plt.ylabel("Prequential Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"Figures/mlp_{dataset}.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    datasets = {
        "Hyperplane": "DataSets/HyperplaneGenerator.csv",
        "Waveform": "DataSets/WaveformDataset.csv",
        "Rialto": "DataSets/rialto.csv",
        "Spam": "DataSets/spam.csv",
    }

    for name, path in datasets.items():
        overall_acc, x_pts, y_accs, elapsed, total_samples, window_size = mlp_evaluate(path, dataset_name=name)
        print(f"[MLP] {name} Overall Accuracy: {overall_acc:.4f} ({elapsed / 60:.2f} min)", flush=True)

        result_data = {
            "model": "MLP",
            "dataset": name,
            "overall_accuracy": overall_acc,
            "total_samples": total_samples,
            "window_size": window_size,
            "eval_points": x_pts,
            "prequential_accuracies": y_accs,
            "elapsed_seconds": elapsed,
        }
        with open(f"Results/mlp_{name}.json", "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2)

        plot_prequential(x_pts, y_accs, name, overall_acc)
