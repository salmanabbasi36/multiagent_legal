import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_legalbench_results(results_file: str, output_dir: str = "runs/plots"):
    """Plot LegalBench evaluation results."""
    with open(results_file, "r") as f:
        results = json.load(f)

    Path(output_dir).mkdir(exist_ok=True, parents=True)

    tasks = list(results.keys())
    metrics = ["accuracy", "f1"]
    for metric in metrics:
        scores = [results[task].get(metric, 0) for task in tasks]
        plt.figure(figsize=(10, 6))
        sns.barplot(x=tasks, y=scores)
        plt.title(f"LegalBench {metric.capitalize()} Scores")
        plt.xticks(rotation=45)
        plt.ylabel(metric.capitalize())
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{metric}_scores.png")
        plt.close()

    print(f"Plots saved to {output_dir}")

if __name__ == "__main__":
    plot_legalbench_results("runs/legalbench_results.json")