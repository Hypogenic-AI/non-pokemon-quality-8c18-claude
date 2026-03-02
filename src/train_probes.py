"""
Train linear probes to find the 'Pokemon direction' in LLM activation space.
Performs layer sweep, trains difference-in-means and logistic regression probes,
and scores non-Pokemon entities by their Pokemon quality.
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
from datetime import datetime

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = "/workspaces/non-pokemon-quality-8c18-claude"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ACTS_DIR = os.path.join(RESULTS_DIR, "activations")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


class DifferenceInMeansProbe:
    """Mass-mean probe: direction = mean(positive) - mean(negative).
    Following Marks & Tegmark (2023)."""

    def __init__(self, direction, bias):
        self.direction = direction  # (hidden_dim,)
        self.bias = bias

    @classmethod
    def from_data(cls, acts, labels):
        """Compute the difference-in-means direction."""
        pos_mask = labels == 1
        neg_mask = labels == 0
        pos_mean = acts[pos_mask].mean(dim=0)
        neg_mean = acts[neg_mask].mean(dim=0)
        direction = pos_mean - neg_mean
        direction = direction / direction.norm()  # normalize
        # Bias: threshold at the midpoint
        pos_proj = (acts[pos_mask] @ direction).mean().item()
        neg_proj = (acts[neg_mask] @ direction).mean().item()
        bias = -(pos_proj + neg_proj) / 2
        return cls(direction, bias)

    def predict(self, acts):
        scores = acts @ self.direction + self.bias
        return (scores > 0).long()

    def score(self, acts):
        """Raw projection score (higher = more Pokemon-like)."""
        return (acts @ self.direction).numpy()


def train_logistic_probe(train_acts, train_labels):
    """Train a logistic regression probe."""
    clf = LogisticRegression(max_iter=1000, random_state=SEED, C=1.0)
    clf.fit(train_acts.numpy(), train_labels.numpy())
    direction = torch.tensor(clf.coef_[0], dtype=torch.float32)
    direction = direction / direction.norm()
    return clf, direction


def layer_sweep(train_data, test_split=0.2):
    """Sweep across all layers to find optimal probe layer."""
    acts_dict = train_data["activations"]
    labels = train_data["labels"]
    n_layers = len(acts_dict)

    # Split into train/test
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(indices, test_size=test_split, random_state=SEED, stratify=labels.numpy())

    results = []
    for layer_idx in range(n_layers):
        acts = acts_dict[layer_idx]
        train_acts = acts[train_idx]
        test_acts = acts[test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]

        # Difference-in-means probe
        dim_probe = DifferenceInMeansProbe.from_data(train_acts, train_labels)
        dim_preds = dim_probe.predict(test_acts)
        dim_acc = (dim_preds == test_labels).float().mean().item()

        # Logistic regression probe
        lr_clf, lr_direction = train_logistic_probe(train_acts, train_labels)
        lr_preds = lr_clf.predict(test_acts.numpy())
        lr_acc = accuracy_score(test_labels.numpy(), lr_preds)
        lr_probs = lr_clf.predict_proba(test_acts.numpy())[:, 1]
        try:
            lr_auroc = roc_auc_score(test_labels.numpy(), lr_probs)
        except ValueError:
            lr_auroc = 0.5

        # Cosine similarity between the two directions
        cos_sim = torch.nn.functional.cosine_similarity(
            dim_probe.direction.unsqueeze(0),
            lr_direction.unsqueeze(0)
        ).item()

        # Random baseline
        random_dir = torch.randn_like(dim_probe.direction)
        random_dir = random_dir / random_dir.norm()
        random_scores = test_acts @ random_dir
        random_preds = (random_scores > random_scores.median()).long()
        random_acc = (random_preds == test_labels).float().mean().item()

        results.append({
            "layer": layer_idx,
            "dim_accuracy": dim_acc,
            "lr_accuracy": lr_acc,
            "lr_auroc": lr_auroc,
            "direction_cosine_sim": cos_sim,
            "random_accuracy": random_acc,
        })

    return pd.DataFrame(results), train_idx, test_idx


def plot_layer_sweep(df_sweep):
    """Plot classification accuracy across layers."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.plot(df_sweep["layer"], df_sweep["dim_accuracy"], "o-", label="Difference-in-Means", color="#e74c3c", linewidth=2)
    ax.plot(df_sweep["layer"], df_sweep["lr_accuracy"], "s-", label="Logistic Regression", color="#3498db", linewidth=2)
    ax.plot(df_sweep["layer"], df_sweep["random_accuracy"], "x--", label="Random Direction", color="#95a5a6", linewidth=1)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Chance")
    ax.set_xlabel("Layer", fontsize=13)
    ax.set_ylabel("Test Accuracy", fontsize=13)
    ax.set_title("Pokemon Classification Accuracy Across Layers", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "layer_sweep.png"), dpi=150)
    plt.close()
    print(f"Saved layer sweep plot to {PLOTS_DIR}/layer_sweep.png")


def compute_pokemon_quality(nonpokemon_data, train_data, best_layer, train_idx):
    """Score all non-Pokemon entities by projection onto the Pokemon direction."""
    # Train probe on full training set at best layer
    train_acts = train_data["activations"][best_layer][train_idx]
    train_labels = train_data["labels"][train_idx]

    dim_probe = DifferenceInMeansProbe.from_data(train_acts, train_labels)

    # Score non-Pokemon entities
    nonpokemon_acts = nonpokemon_data["activations"][best_layer]
    scores = dim_probe.score(nonpokemon_acts)

    # Also score the training Pokemon and non-Pokemon for reference
    all_train_acts = train_data["activations"][best_layer]
    all_train_scores = dim_probe.score(all_train_acts)

    results = pd.DataFrame({
        "entity": nonpokemon_data["entities"],
        "category": nonpokemon_data["categories"],
        "pokemon_quality": scores,
    })
    results = results.sort_values("pokemon_quality", ascending=False)

    # Add reference stats
    pokemon_mask = train_data["labels"] == 1
    nonpokemon_mask = train_data["labels"] == 0
    ref_stats = {
        "pokemon_mean_score": all_train_scores[pokemon_mask.numpy()].mean(),
        "pokemon_std_score": all_train_scores[pokemon_mask.numpy()].std(),
        "nonpokemon_mean_score": all_train_scores[nonpokemon_mask.numpy()].mean(),
        "nonpokemon_std_score": all_train_scores[nonpokemon_mask.numpy()].std(),
    }

    return results, dim_probe, ref_stats


def plot_pokemon_quality_ranking(df_scores, ref_stats, top_n=40):
    """Plot the top non-Pokemon entities by Pokemon quality."""
    top = df_scores.head(top_n).copy()
    top = top.iloc[::-1]  # reverse for horizontal barplot

    # Color by category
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
    bars = ax.barh(range(len(top)), top["pokemon_quality"], color=colors, edgecolor="white", linewidth=0.5)

    # Reference lines
    ax.axvline(x=ref_stats["pokemon_mean_score"], color="red", linestyle="--", alpha=0.7, label=f"Pokemon mean ({ref_stats['pokemon_mean_score']:.2f})")
    ax.axvline(x=ref_stats["nonpokemon_mean_score"], color="blue", linestyle="--", alpha=0.7, label=f"Non-Pokemon mean ({ref_stats['nonpokemon_mean_score']:.2f})")

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{row['entity']} ({row['category']})" for _, row in top.iterrows()], fontsize=9)
    ax.set_xlabel("Pokemon Quality Score (projection onto Pokemon direction)", fontsize=12)
    ax.set_title(f"Top {top_n} Non-Pokemon Entities by Pokemon Quality", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pokemon_quality_ranking.png"), dpi=150)
    plt.close()
    print(f"Saved Pokemon quality ranking to {PLOTS_DIR}/pokemon_quality_ranking.png")


def plot_category_boxplot(df_scores, ref_stats):
    """Box plot of Pokemon quality scores by category."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    category_order = df_scores.groupby("category")["pokemon_quality"].median().sort_values(ascending=False).index.tolist()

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

    palette = {cat: category_colors.get(cat, "#bdc3c7") for cat in category_order}
    sns.boxplot(data=df_scores, x="category", y="pokemon_quality", order=category_order,
                palette=palette, ax=ax, showfliers=True)
    sns.stripplot(data=df_scores, x="category", y="pokemon_quality", order=category_order,
                  color="black", size=3, alpha=0.4, ax=ax)

    ax.axhline(y=ref_stats["pokemon_mean_score"], color="red", linestyle="--", alpha=0.5, label="Pokemon mean")
    ax.axhline(y=ref_stats["nonpokemon_mean_score"], color="blue", linestyle="--", alpha=0.5, label="Non-Pokemon mean")

    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Pokemon Quality Score", fontsize=12)
    ax.set_xlabel("")
    ax.set_title("Pokemon Quality Score Distribution by Category", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "category_boxplot.png"), dpi=150)
    plt.close()
    print(f"Saved category boxplot to {PLOTS_DIR}/category_boxplot.png")


def plot_pca(train_data, best_layer, nonpokemon_data=None):
    """PCA visualization of Pokemon vs non-Pokemon representations."""
    from sklearn.decomposition import PCA

    acts = train_data["activations"][best_layer].numpy()
    labels = train_data["labels"].numpy()

    pca = PCA(n_components=2, random_state=SEED)
    acts_2d = pca.fit_transform(acts)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Plot Pokemon
    pokemon_mask = labels == 1
    nonpokemon_mask = labels == 0
    ax.scatter(acts_2d[pokemon_mask, 0], acts_2d[pokemon_mask, 1],
               c="#e74c3c", alpha=0.5, s=30, label="Pokemon", edgecolors="white", linewidth=0.3)
    ax.scatter(acts_2d[nonpokemon_mask, 0], acts_2d[nonpokemon_mask, 1],
               c="#3498db", alpha=0.5, s=30, label="Non-Pokemon", edgecolors="white", linewidth=0.3)

    # If we have non-Pokemon scoring data, project it too
    if nonpokemon_data is not None:
        np_acts = nonpokemon_data["activations"][best_layer].numpy()
        np_2d = pca.transform(np_acts)
        categories = nonpokemon_data["categories"]
        category_colors = {
            "digimon": "#e67e22",
            "mythical_creatures": "#9b59b6",
            "fictional_characters": "#f1c40f",
        }
        for cat, color in category_colors.items():
            mask = [c == cat for c in categories]
            if any(mask):
                idx = np.array(mask)
                ax.scatter(np_2d[idx, 0], np_2d[idx, 1],
                           c=color, alpha=0.7, s=50, label=cat, marker="^",
                           edgecolors="black", linewidth=0.5)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=12)
    ax.set_title(f"PCA of Residual Stream Activations (Layer {best_layer})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pca_visualization.png"), dpi=150)
    plt.close()
    print(f"Saved PCA plot to {PLOTS_DIR}/pca_visualization.png")

    return pca


def run_statistical_tests(df_scores):
    """Run statistical tests on category-level differences."""
    categories = df_scores["category"].unique()
    groups = [df_scores[df_scores["category"] == c]["pokemon_quality"].values for c in categories]

    # Kruskal-Wallis test
    kw_stat, kw_pval = stats.kruskal(*groups)

    # Pairwise comparisons (top categories)
    pairwise_results = []
    interesting_pairs = [
        ("digimon", "real_animals"),
        ("digimon", "everyday_objects"),
        ("mythical_creatures", "real_animals"),
        ("mythical_creatures", "everyday_objects"),
        ("real_animals", "everyday_objects"),
        ("fictional_characters", "everyday_objects"),
        ("digimon", "mythical_creatures"),
    ]

    for cat1, cat2 in interesting_pairs:
        g1 = df_scores[df_scores["category"] == cat1]["pokemon_quality"].values
        g2 = df_scores[df_scores["category"] == cat2]["pokemon_quality"].values
        if len(g1) > 0 and len(g2) > 0:
            u_stat, u_pval = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            # Cohen's d
            pooled_std = np.sqrt((g1.std()**2 + g2.std()**2) / 2)
            cohens_d = (g1.mean() - g2.mean()) / pooled_std if pooled_std > 0 else 0
            pairwise_results.append({
                "comparison": f"{cat1} vs {cat2}",
                "cat1_mean": g1.mean(),
                "cat2_mean": g2.mean(),
                "u_statistic": u_stat,
                "p_value": u_pval,
                "cohens_d": cohens_d,
            })

    return {
        "kruskal_wallis": {"statistic": kw_stat, "p_value": kw_pval},
        "pairwise": pairwise_results,
    }


def bootstrap_accuracy(predictions, labels, n_bootstrap=1000):
    """Bootstrap confidence interval for accuracy."""
    accs = []
    n = len(labels)
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, size=n)
        acc = (predictions[idx] == labels[idx]).mean()
        accs.append(acc)
    accs = np.array(accs)
    return {
        "mean": accs.mean(),
        "ci_lower": np.percentile(accs, 2.5),
        "ci_upper": np.percentile(accs, 97.5),
    }


def main():
    print("=" * 60)
    print("POKEMON DIRECTION PROBING EXPERIMENT")
    print("=" * 60)

    # Load activations
    print("\nLoading activations...")
    train_data = torch.load(os.path.join(ACTS_DIR, "train_activations.pt"), weights_only=False)
    nonpokemon_data = torch.load(os.path.join(ACTS_DIR, "nonpokemon_activations.pt"), weights_only=False)
    print(f"Loaded {len(train_data['labels'])} training statements, {len(nonpokemon_data['entities'])} non-Pokemon entities")

    # Layer sweep
    print("\n=== Layer Sweep ===")
    df_sweep, train_idx, test_idx = layer_sweep(train_data)
    print(df_sweep.to_string(index=False))
    plot_layer_sweep(df_sweep)

    # Find best layer
    best_layer_dim = df_sweep.loc[df_sweep["dim_accuracy"].idxmax(), "layer"]
    best_layer_lr = df_sweep.loc[df_sweep["lr_accuracy"].idxmax(), "layer"]
    best_acc_dim = df_sweep["dim_accuracy"].max()
    best_acc_lr = df_sweep["lr_accuracy"].max()
    print(f"\nBest layer (Diff-in-Means): {best_layer_dim} (acc={best_acc_dim:.4f})")
    print(f"Best layer (LogReg):        {best_layer_lr} (acc={best_acc_lr:.4f})")

    # Use the best layer from logistic regression (generally more reliable)
    best_layer = int(best_layer_lr)
    print(f"\nUsing layer {best_layer} for downstream analysis")

    # Bootstrap CI for best layer accuracy
    test_acts = train_data["activations"][best_layer][test_idx]
    test_labels = train_data["labels"][test_idx]
    train_acts = train_data["activations"][best_layer][train_idx]
    train_labels_split = train_data["labels"][train_idx]

    dim_probe = DifferenceInMeansProbe.from_data(train_acts, train_labels_split)
    dim_preds = dim_probe.predict(test_acts).numpy()
    dim_ci = bootstrap_accuracy(dim_preds, test_labels.numpy())
    print(f"Diff-in-Means accuracy: {dim_ci['mean']:.4f} [{dim_ci['ci_lower']:.4f}, {dim_ci['ci_upper']:.4f}]")

    lr_clf, lr_dir = train_logistic_probe(train_acts, train_labels_split)
    lr_preds = lr_clf.predict(test_acts.numpy())
    lr_ci = bootstrap_accuracy(lr_preds, test_labels.numpy())
    print(f"LogReg accuracy:        {lr_ci['mean']:.4f} [{lr_ci['ci_lower']:.4f}, {lr_ci['ci_upper']:.4f}]")

    # Pokemon Quality Scoring
    print("\n=== Pokemon Quality Scoring ===")
    df_scores, probe, ref_stats = compute_pokemon_quality(nonpokemon_data, train_data, best_layer, train_idx)
    print(f"\nReference stats:")
    print(f"  Pokemon mean score:     {ref_stats['pokemon_mean_score']:.4f} +/- {ref_stats['pokemon_std_score']:.4f}")
    print(f"  Non-Pokemon mean score: {ref_stats['nonpokemon_mean_score']:.4f} +/- {ref_stats['nonpokemon_std_score']:.4f}")

    print(f"\nTop 30 non-Pokemon by Pokemon Quality:")
    print(df_scores.head(30).to_string(index=False))

    print(f"\nBottom 10 non-Pokemon by Pokemon Quality:")
    print(df_scores.tail(10).to_string(index=False))

    # Category-level statistics
    print("\n=== Category-Level Analysis ===")
    cat_stats = df_scores.groupby("category")["pokemon_quality"].agg(["mean", "std", "median", "count"])
    cat_stats = cat_stats.sort_values("mean", ascending=False)
    print(cat_stats.to_string())

    # Plots
    plot_pokemon_quality_ranking(df_scores, ref_stats)
    plot_category_boxplot(df_scores, ref_stats)
    plot_pca(train_data, best_layer, nonpokemon_data)

    # Statistical tests
    print("\n=== Statistical Tests ===")
    stat_results = run_statistical_tests(df_scores)
    print(f"Kruskal-Wallis test: H={stat_results['kruskal_wallis']['statistic']:.4f}, p={stat_results['kruskal_wallis']['p_value']:.6f}")
    print("\nPairwise comparisons:")
    for r in stat_results["pairwise"]:
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else "ns"
        print(f"  {r['comparison']:40s} d={r['cohens_d']:+.3f}  p={r['p_value']:.6f} {sig}")

    # Save all results
    all_results = {
        "layer_sweep": df_sweep.to_dict(orient="records"),
        "best_layer": best_layer,
        "dim_accuracy_ci": dim_ci,
        "lr_accuracy_ci": lr_ci,
        "reference_stats": {k: float(v) for k, v in ref_stats.items()},
        "category_stats": cat_stats.reset_index().to_dict(orient="records"),
        "statistical_tests": {
            "kruskal_wallis": {k: float(v) for k, v in stat_results["kruskal_wallis"].items()},
            "pairwise": [{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in r.items()} for r in stat_results["pairwise"]],
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(RESULTS_DIR, "probe_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    df_scores.to_csv(os.path.join(RESULTS_DIR, "pokemon_quality_scores.csv"), index=False)
    df_sweep.to_csv(os.path.join(RESULTS_DIR, "layer_sweep.csv"), index=False)

    print(f"\nAll results saved to {RESULTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
