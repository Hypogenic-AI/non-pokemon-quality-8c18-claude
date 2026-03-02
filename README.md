# Do Any Non-Pokemon Have Non-Trivial Pokemon Quality?

A mechanistic interpretability study investigating how the concept "X is a Pokemon" is encoded in LLM residual stream activations, and what non-Pokemon entities are closest to being Pokemon in the model's internal representation.

## Key Findings

- **Pokemon membership is linearly encoded**: Linear probes on the residual stream achieve **90.7% accuracy** (Pythia-1.4B) and **96.6% accuracy** (Pythia-6.9B) at distinguishing Pokemon from non-Pokemon entities.
- **Digimon are the most Pokemon-like non-Pokemon**: Digimon entities (Myotismon, Garurumon, WarGreymon, etc.) project most strongly onto the "Pokemon direction." The model even confuses Agumon for a Pokemon in free generation.
- **Clear Pokemon-likeness hierarchy exists**: Digimon > mythical creatures > plants/real animals > everyday objects > famous people/foods. All major category differences are statistically significant (Kruskal-Wallis p < 1e-19).
- **Consistent across model sizes**: Pokemon quality rankings correlate between Pythia-1.4B and 6.9B (Spearman rho = 0.64).

## Project Structure

```
.
├── REPORT.md              # Full research report with results
├── README.md              # This file
├── planning.md            # Research plan
├── literature_review.md   # Literature review
├── resources.md           # Resource catalog
├── src/                   # Experiment code
│   ├── extract_activations.py      # Activation extraction (1.4B)
│   ├── extract_activations_6.9b.py # Activation extraction (6.9B)
│   ├── train_probes.py             # Probe training & Pokemon quality scoring
│   ├── analyze_6.9b.py             # Cross-model comparison analysis
│   ├── causal_validation.py        # Causal intervention (1.4B)
│   └── causal_validation_6.9b.py   # Causal intervention (6.9B)
├── datasets/              # Input data
│   ├── pokemon_true_false.csv      # 586 labeled statements
│   ├── non_pokemon_entities.csv    # 286 non-Pokemon for scoring
│   └── all_pokemon.csv             # Reference: 809 Pokemon
├── results/               # Output data
│   ├── plots/                      # All visualizations
│   ├── activations/                # Pythia-1.4B activations
│   ├── activations_6.9b/           # Pythia-6.9B activations
│   ├── pokemon_quality_scores.csv  # Non-Pokemon rankings (1.4B)
│   ├── pokemon_quality_scores_6.9b.csv  # Non-Pokemon rankings (6.9B)
│   ├── probe_results.json          # Full probe results
│   └── model_comparison.json       # Cross-model stats
├── papers/                # Reference papers
└── code/                  # Reference code repositories
```

## How to Reproduce

```bash
# Set up environment
uv venv && source .venv/bin/activate
uv add torch transformers accelerate numpy pandas matplotlib seaborn scikit-learn scipy tqdm

# Extract activations (requires GPU)
export USER="researcher"
python src/extract_activations.py        # Pythia-1.4B
python src/extract_activations_6.9b.py   # Pythia-6.9B (optional)

# Train probes and score entities
python src/train_probes.py               # Main experiment
python src/analyze_6.9b.py               # Cross-model comparison

# Causal validation
python src/causal_validation_6.9b.py
```

Requires NVIDIA GPU with 16+ GB VRAM (A6000, A100, etc.).

## Method

Following Marks & Tegmark (2023) "The Geometry of Truth":
1. Present model with "[Entity] is a Pokemon." statements
2. Extract residual stream activations at the last token position
3. Compute "Pokemon direction" via difference-in-means
4. Project non-Pokemon entities onto this direction for continuous scoring

See `REPORT.md` for full methodology and results.
