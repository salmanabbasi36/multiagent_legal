import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import json
import os
from typing import List, Dict

def plot_evaluation_results(data: List[Dict], output_image: str = "evaluation_plot.png"):
    """
    Plots performance metrics comparing different models across tasks.
    
    Args:
        data: List of dicts, e.g. [{'task': 'contract_nli', 'model': 'llama-3', 'score': 0.85}, ...]
        output_image: Path to save the generated plot.
    """
    if not data:
        print("No data provided for plotting.")
        return

    df = pd.DataFrame(data)
    
    # Validate required columns
    required_cols = {'task', 'score', 'model'}
    if not required_cols.issubset(df.columns):
        print(f"Data missing required columns: {required_cols - set(df.columns)}")
        return

    # Setup professional style
    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(12, 7))

    # Create grouped bar plot
    ax = sns.barplot(
        data=df, 
        x='task', 
        y='score', 
        hue='model', 
        palette="viridis", 
        edgecolor="black",
        alpha=0.9
    )

    # Customizations
    plt.title("LegalBench Evaluation Results", fontsize=16, pad=20)
    plt.ylabel("Accuracy / F1 Score", fontsize=14)
    plt.xlabel("Legal Task", fontsize=14)
    plt.legend(title="Model Configuration", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.ylim(0, 1.1)  # Assume scores are 0-1

    # Add value labels on top of bars
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3, fontsize=10)

    plt.tight_layout()
    
    # Save
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"✅ Plot saved successfully to {output_image}")

# Example usage block (for testing)
if __name__ == "__main__":
    sample_data = [
        {"task": "Clause Extraction", "model": "Base Llama-3", "score": 0.65},
        {"task": "Clause Extraction", "model": "Fine-Tuned", "score": 0.82},
        {"task": "Summarization", "model": "Base Llama-3", "score": 0.70},
        {"task": "Summarization", "model": "Fine-Tuned", "score": 0.75},
    ]
    plot_evaluation_results(sample_data)