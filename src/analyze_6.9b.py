"""
Run probe analysis on Pythia-6.9B activations and compare with 1.4B.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
np.random.seed(SEED)

BASE_DIR = "/workspaces/non-pokemon-quality-8c18-claude"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ACTS_DIR_6B = os.path.join(RESULTS_DIR, "activations_6.9b")
ACTS_DIR_1B = os.path.join(RESULTS_DIR, "activations")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


class DifferenceInMeansProbe:
    def __init__(self, direction, bias):
        self.direction = direction
        self.bias = bias

    @classmethod
    def from_data(cls, acts, labels):
        pos_mean = acts[labels == 1].mean(dim=0)
        neg_mean = acts[labels == 0].mean(dim=0)
        direction = pos_mean - neg_mean
        direction = direction / direction.norm()
        pos_proj = (acts[labels == 1] @ direction).mean().item()
        neg_proj = (acts[labels == 0] @ direction).mean().item()
        bias = -(pos_proj + neg_proj) / 2
        return cls(direction, bias)

    def predict(self, acts):
        scores = acts @ self.direction + self.bias
        return (scores > 0).long()

    def score(self, acts):
        return (acts @ self.direction).numpy()


def analyze_model(acts_dir, model_name):
    """Run full analysis for one model."""
    print(f"\n{'='*60}")
    print(f"ANALYZING: {model_name}")
    print(f"{'='*60}")

    train_data = torch.load(os.path.join(acts_dir, "train_activations.pt"), weights_only=False)
    nonpokemon_data = torch.load(os.path.join(acts_dir, "nonpokemon_activations.pt"), weights_only=False)

    labels = train_data["labels"]
    n_layers = len(train_data["activations"])
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=SEED, stratify=labels.numpy())

    # Layer sweep
    results = []
    for layer_idx in range(n_layers):
        acts = train_data["activations"][layer_idx]
        tr_acts, te_acts = acts[train_idx], acts[test_idx]
        tr_labels, te_labels = labels[train_idx], labels[test_idx]

        dim_probe = DifferenceInMeansProbe.from_data(tr_acts, tr_labels)
        dim_preds = dim_probe.predict(te_acts)
        dim_acc = (dim_preds == te_labels).float().mean().item()

        clf = LogisticRegression(max_iter=1000, random_state=SEED, C=1.0)
        clf.fit(tr_acts.numpy(), tr_labels.numpy())
        lr_preds = clf.predict(te_acts.numpy())
        lr_acc = accuracy_score(te_labels.numpy(), lr_preds)

        results.append({"layer": layer_idx, "dim_accuracy": dim_acc, "lr_accuracy": lr_acc})

    df_sweep = pd.DataFrame(results)
    best_layer = int(df_sweep.loc[df_sweep["lr_accuracy"].idxmax(), "layer"])
    best_acc = df_sweep["lr_accuracy"].max()
    print(f"Best layer: {best_layer}, Best LR accuracy: {best_acc:.4f}")

    # Pokemon quality scoring at best layer
    tr_acts = train_data["activations"][best_layer][train_idx]
    tr_labels = labels[train_idx]
    dim_probe = DifferenceInMeansProbe.from_data(tr_acts, tr_labels)

    np_acts = nonpokemon_data["activations"][best_layer]
    scores = dim_probe.score(np_acts)

    df_scores = pd.DataFrame({
        "entity": nonpokemon_data["entities"],
        "category": nonpokemon_data["categories"],
        "pokemon_quality": scores,
    }).sort_values("pokemon_quality", ascending=False)

    # Reference stats
    all_acts = train_data["activations"][best_layer]
    all_scores = dim_probe.score(all_acts)
    pokemon_mask = labels.numpy() == 1
    ref_stats = {
        "pokemon_mean": all_scores[pokemon_mask].mean(),
        "pokemon_std": all_scores[pokemon_mask].std(),
        "nonpokemon_mean": all_scores[~pokemon_mask].mean(),
        "nonpokemon_std": all_scores[~pokemon_mask].std(),
    }

    print(f"\nTop 20 non-Pokemon by Pokemon Quality:")
    print(df_scores.head(20).to_string(index=False))

    cat_stats = df_scores.groupby("category")["pokemon_quality"].agg(["mean", "std", "median"]).sort_values("mean", ascending=False)
    print(f"\nCategory means:")
    print(cat_stats.to_string())

    return df_sweep, df_scores, best_layer, ref_stats


def plot_comparison(sweep_1b, sweep_6b):
    """Plot layer sweep comparison between models."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Diff-in-means
    axes[0].plot(sweep_1b["layer"] / (len(sweep_1b)-1), sweep_1b["dim_accuracy"], "o-", label="Pythia-1.4B", color="#e74c3c", linewidth=2)
    axes[0].plot(sweep_6b["layer"] / (len(sweep_6b)-1), sweep_6b["dim_accuracy"], "s-", label="Pythia-6.9B", color="#3498db", linewidth=2)
    axes[0].set_xlabel("Relative Layer Position", fontsize=12)
    axes[0].set_ylabel("Test Accuracy", fontsize=12)
    axes[0].set_title("Difference-in-Means Probe", fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].set_ylim(0.4, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)

    # Logistic regression
    axes[1].plot(sweep_1b["layer"] / (len(sweep_1b)-1), sweep_1b["lr_accuracy"], "o-", label="Pythia-1.4B", color="#e74c3c", linewidth=2)
    axes[1].plot(sweep_6b["layer"] / (len(sweep_6b)-1), sweep_6b["lr_accuracy"], "s-", label="Pythia-6.9B", color="#3498db", linewidth=2)
    axes[1].set_xlabel("Relative Layer Position", fontsize=12)
    axes[1].set_ylabel("Test Accuracy", fontsize=12)
    axes[1].set_title("Logistic Regression Probe", fontsize=13)
    axes[1].legend(fontsize=11)
    axes[1].set_ylim(0.4, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)

    plt.suptitle("Pokemon Classification Accuracy: Model Size Comparison", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison_layer_sweep.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved model comparison plot")


def plot_quality_comparison(scores_1b, scores_6b):
    """Compare Pokemon quality rankings between models."""
    # Merge scores
    merged = scores_1b[["entity", "category", "pokemon_quality"]].rename(columns={"pokemon_quality": "pq_1.4b"})
    merged = merged.merge(
        scores_6b[["entity", "pokemon_quality"]].rename(columns={"pokemon_quality": "pq_6.9b"}),
        on="entity", how="inner"
    )

    # Normalize scores to 0-1 range for comparison
    for col in ["pq_1.4b", "pq_6.9b"]:
        merged[col + "_norm"] = (merged[col] - merged[col].min()) / (merged[col].max() - merged[col].min())

    # Scatter plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    category_colors = {
        "real_animals": "#2ecc71",
        "mythical_creatures": "#9b59b6",
        "digimon": "#e67e22",
        "fictional_characters": "#e74c3c",
        "plants": "#27ae60",
        "foods": "#f39c12",
        "everyday_objects": "#95a5a6",
        "famous_people": "#3498db",
        "places": "#1abc9c",
    }

    for cat, color in category_colors.items():
        mask = merged["category"] == cat
        ax.scatter(merged.loc[mask, "pq_1.4b_norm"], merged.loc[mask, "pq_6.9b_norm"],
                   c=color, label=cat, alpha=0.7, s=40, edgecolors="white", linewidth=0.5)

    # Add labels for top entities
    top_entities = merged.nlargest(10, "pq_6.9b_norm")
    for _, row in top_entities.iterrows():
        ax.annotate(row["entity"], (row["pq_1.4b_norm"], row["pq_6.9b_norm"]),
                    fontsize=8, ha="left", va="bottom", alpha=0.8)

    # Diagonal line
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)

    corr = merged["pq_1.4b_norm"].corr(merged["pq_6.9b_norm"])
    ax.set_xlabel("Pokemon Quality (Pythia-1.4B, normalized)", fontsize=12)
    ax.set_ylabel("Pokemon Quality (Pythia-6.9B, normalized)", fontsize=12)
    ax.set_title(f"Pokemon Quality Score Comparison (r={corr:.3f})", fontsize=14)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "quality_comparison_scatter.png"), dpi=150)
    plt.close()
    print(f"Saved quality comparison scatter (r={corr:.3f})")

    # Also save rank correlation
    rank_corr, rank_p = stats.spearmanr(merged["pq_1.4b"], merged["pq_6.9b"])
    print(f"Spearman rank correlation between models: rho={rank_corr:.4f}, p={rank_p:.6f}")

    return merged, corr, rank_corr


def plot_6b_ranking(scores_6b, ref_stats):
    """Plot the top non-Pokemon entities by Pokemon quality for 6.9B model."""
    top_n = 40
    top = scores_6b.head(top_n).copy()
    top = top.iloc[::-1]

    category_colors = {
        "real_animals": "#2ecc71",
        "mythical_creatures": "#9b59b6",
        "digimon": "#e67e22",
        "fictional_characters": "#e74c3c",
        "plants": "#27ae60",
        "foods": "#f39c12",
        "everyday_objects": "#95a5a6",
        "famous_people": "#3498db",
        "places": "#1abc9c",
    }
    colors = [category_colors.get(c, "#bdc3c7") for c in top["category"]]

    fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    ax.barh(range(len(top)), top["pokemon_quality"], color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(x=ref_stats["pokemon_mean"], color="red", linestyle="--", alpha=0.7, label=f"Pokemon mean ({ref_stats['pokemon_mean']:.2f})")
    ax.axvline(x=ref_stats["nonpokemon_mean"], color="blue", linestyle="--", alpha=0.7, label=f"Non-Pokemon mean ({ref_stats['nonpokemon_mean']:.2f})")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{row['entity']} ({row['category']})" for _, row in top.iterrows()], fontsize=9)
    ax.set_xlabel("Pokemon Quality Score", fontsize=12)
    ax.set_title(f"Top {top_n} Non-Pokemon by Pokemon Quality (Pythia-6.9B)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pokemon_quality_ranking_6.9b.png"), dpi=150)
    plt.close()
    print("Saved 6.9B ranking plot")


def plot_6b_pca(train_data, best_layer, nonpokemon_data):
    """PCA for 6.9B model."""
    from sklearn.decomposition import PCA

    acts = train_data["activations"][best_layer].numpy()
    labels = train_data["labels"].numpy()

    pca = PCA(n_components=2, random_state=SEED)
    acts_2d = pca.fit_transform(acts)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    pokemon_mask = labels == 1
    nonpokemon_mask = labels == 0
    ax.scatter(acts_2d[pokemon_mask, 0], acts_2d[pokemon_mask, 1],
               c="#e74c3c", alpha=0.5, s=30, label="Pokemon", edgecolors="white", linewidth=0.3)
    ax.scatter(acts_2d[nonpokemon_mask, 0], acts_2d[nonpokemon_mask, 1],
               c="#3498db", alpha=0.5, s=30, label="Non-Pokemon", edgecolors="white", linewidth=0.3)

    # Project non-Pokemon scoring set
    np_acts = nonpokemon_data["activations"][best_layer].numpy()
    np_2d = pca.transform(np_acts)
    categories = nonpokemon_data["categories"]
    highlight_cats = {"digimon": "#e67e22", "mythical_creatures": "#9b59b6", "fictional_characters": "#f1c40f"}
    for cat, color in highlight_cats.items():
        mask = [c == cat for c in categories]
        if any(mask):
            idx = np.array(mask)
            ax.scatter(np_2d[idx, 0], np_2d[idx, 1],
                       c=color, alpha=0.7, s=50, label=cat, marker="^",
                       edgecolors="black", linewidth=0.5)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=12)
    ax.set_title(f"PCA of Residual Stream Activations - Pythia-6.9B (Layer {best_layer})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pca_visualization_6.9b.png"), dpi=150)
    plt.close()
    print("Saved 6.9B PCA plot")


def main():
    # Analyze both models
    sweep_1b, scores_1b, best_1b, ref_1b = analyze_model(ACTS_DIR_1B, "Pythia-1.4B")
    sweep_6b, scores_6b, best_6b, ref_6b = analyze_model(ACTS_DIR_6B, "Pythia-6.9B")

    # Comparison plots
    print("\n=== Cross-Model Comparison ===")
    plot_comparison(sweep_1b, sweep_6b)
    merged, pearson_r, spearman_rho = plot_quality_comparison(scores_1b, scores_6b)
    plot_6b_ranking(scores_6b, ref_6b)

    # 6.9B PCA
    train_data_6b = torch.load(os.path.join(ACTS_DIR_6B, "train_activations.pt"), weights_only=False)
    nonpokemon_data_6b = torch.load(os.path.join(ACTS_DIR_6B, "nonpokemon_activations.pt"), weights_only=False)
    plot_6b_pca(train_data_6b, best_6b, nonpokemon_data_6b)

    # Save 6.9B scores
    scores_6b.to_csv(os.path.join(RESULTS_DIR, "pokemon_quality_scores_6.9b.csv"), index=False)
    sweep_6b.to_csv(os.path.join(RESULTS_DIR, "layer_sweep_6.9b.csv"), index=False)

    # Save comparison data
    comparison = {
        "pythia_1.4b": {
            "best_layer": best_1b,
            "best_lr_accuracy": sweep_1b["lr_accuracy"].max(),
            "best_dim_accuracy": sweep_1b["dim_accuracy"].max(),
            "n_layers": len(sweep_1b),
        },
        "pythia_6.9b": {
            "best_layer": best_6b,
            "best_lr_accuracy": sweep_6b["lr_accuracy"].max(),
            "best_dim_accuracy": sweep_6b["dim_accuracy"].max(),
            "n_layers": len(sweep_6b),
        },
        "cross_model_correlation": {
            "pearson_r": float(pearson_r),
            "spearman_rho": float(spearman_rho),
        },
    }
    with open(os.path.join(RESULTS_DIR, "model_comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"Pythia-1.4B: best LR acc = {sweep_1b['lr_accuracy'].max():.4f} at layer {best_1b}")
    print(f"Pythia-6.9B: best LR acc = {sweep_6b['lr_accuracy'].max():.4f} at layer {best_6b}")
    print(f"Cross-model Spearman rho = {spearman_rho:.4f}")
    print("\nDone!")


if __name__ == "__main__":
    main()
