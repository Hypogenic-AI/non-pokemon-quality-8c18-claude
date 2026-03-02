# Literature Review: Do Any Non-Pokemon Have Non-Trivial Pokemon Quality?

## Research Area Overview

This research investigates whether the concept "is a Pokemon" is encoded as a linear direction in the internal representations of large language models (LLMs), and whether this direction can be used to identify non-Pokemon entities that are "closest to being Pokemon" according to the model's internal representation. The research sits at the intersection of **mechanistic interpretability**, **representation engineering**, and **linear probing** of neural network representations.

The core hypothesis draws on the **linear representation hypothesis**: high-level concepts (including categorical membership like "is a Pokemon") are represented as directions in LLM activation space. If true, we can extract a "Pokemon direction," project non-Pokemon entities onto it, and discover which non-Pokemon have the highest "Pokemon quality" — i.e., the strongest projection onto this direction.

## Key Papers

### Paper 1: The Geometry of Truth (Marks & Tegmark, 2023)
- **Authors**: Samuel Marks, Max Tegmark
- **Year**: 2023 (Published at COLM 2024)
- **Source**: arXiv:2310.06824
- **Key Contribution**: Demonstrates that LLMs linearly represent the truth/falsehood of factual statements, with clear linear separation visible in PCA plots. Introduces **mass-mean probing** (difference-in-means) as a simple but effective technique for identifying concept directions.
- **Methodology**:
  - Curates datasets of simple true/false statements (e.g., "The city of X is in Y")
  - Uses patching experiments to localize truth representations to specific hidden states (group (b): over end-of-statement punctuation tokens, in middle layers)
  - Trains linear probes (logistic regression, mass-mean, CCS) and tests cross-dataset generalization
  - Performs causal interventions by adding/subtracting the truth direction to flip model outputs
- **Datasets Used**: Custom true/false datasets: cities, sp_en_trans, larger_than, smaller_than, negated versions, conjunctions, disjunctions; uncurated datasets from prior work
- **Results**:
  - Linear structure clearly visible in PCA visualizations at sufficient model scale
  - Probes generalize across topically and structurally diverse datasets, especially at scale (70B > 13B > 7B)
  - Mass-mean probes are most **causally implicated** in model outputs (highest NIE scores)
  - Training on statements AND their opposites improves generalization
- **Code Available**: Yes — https://github.com/saprmarks/geometry-of-truth
- **Relevance to Our Research**: **Directly applicable**. The exact same methodology (difference-in-means probing, PCA visualization, causal interventions) applies to "is a Pokemon" as a binary concept. We replace "true/false" with "Pokemon/non-Pokemon" and use the resulting direction to score non-Pokemon entities.

### Paper 2: The Linear Representation Hypothesis and the Geometry of Large Language Models (Park, Choe, & Veitch, 2023)
- **Authors**: Kiho Park, Yo Joong Choe, Victor Veitch
- **Year**: 2023 (Published at ICML 2024)
- **Source**: arXiv:2311.03658
- **Key Contribution**: Formalizes the linear representation hypothesis using counterfactual pairs and causal language. Proves theoretical connections between three notions of linear representation: subspace (direction), measurement (probing), and intervention (steering). Introduces the **causal inner product**.
- **Methodology**:
  - Defines concepts as binary variables (e.g., male⇒female) with counterfactual pairs
  - Shows that **unembedding representations** connect to measurement/probing (Theorem 2.2)
  - Shows that **embedding representations** connect to intervention/steering (Theorem 2.5)
  - Identifies a non-Euclidean inner product (the **causal inner product**, M = Cov(γ)^{-1}) under which causally separable concepts are orthogonal
  - Validates on 27 concepts from the Big Analogy Test Set using LLaMA-2-7B
- **Results**:
  - Counterfactual pairs align with estimated concept directions
  - Causally separable concepts are approximately orthogonal under the causal inner product
  - The causal inner product unifies embedding and unembedding representations
- **Code Available**: Yes — https://github.com/KihoPark/linear_rep_geometry
- **Relevance to Our Research**: Provides theoretical grounding for why a "Pokemon direction" should exist. The difference-in-means of Pokemon vs. non-Pokemon entity representations should approximate this direction. The causal inner product framework suggests this direction can be used for both measurement (scoring how Pokemon-like something is) and intervention (making the model treat a non-Pokemon as a Pokemon).

### Paper 3: Representation Engineering: A Top-Down Approach to AI Transparency (Zou et al., 2023)
- **Authors**: Andy Zou, Long Phan, Sarah Chen, et al.
- **Year**: 2023
- **Source**: arXiv:2310.01405
- **Key Contribution**: Introduces Representation Engineering (RepE) as a framework for monitoring and controlling high-level cognitive phenomena in LLMs. Proposes Linear Artificial Tomography (LAT) as a baseline for extracting concept representations.
- **Methodology**:
  - **LAT Pipeline**: (1) Design stimulus/task to elicit concept, (2) Collect neural activity at each layer, (3) Model via PCA or linear classifier
  - For concepts: present stimuli varying in the concept, extract activations at last token positions
  - For functions: use experimental vs. reference prompts (e.g., "Pretend you're honest" vs "dishonest")
  - **Representation Control**: Add/subtract concept direction vectors to steer model behavior
- **Datasets Used**: Various safety-relevant datasets; uses both labeled and unlabeled stimuli
- **Results**: RepE can read and control a wide range of concepts: honesty, harmlessness, power-seeking, emotion, fairness, knowledge editing
- **Code Available**: Yes — https://github.com/andyzoujm/representation-engineering
- **Relevance to Our Research**: The RepE framework directly applies to extracting a "Pokemon" concept direction. We can use LAT-style stimulus design (e.g., "X is a Pokemon" prompts) and representation reading to extract the Pokemon direction, then use representation control to investigate what happens when we "add Pokemon quality" to non-Pokemon entities.

### Paper 4: Inference-Time Intervention: Eliciting Truthful Answers from a Language Model (Li et al., 2023)
- **Authors**: Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg
- **Year**: 2023
- **Source**: arXiv:2306.03819
- **Key Contribution**: Shows that LLMs have internal representations of truthfulness that can be leveraged at inference time. Uses attention head probing to identify "truthful heads" and shifts activations to improve truthfulness.
- **Methodology**: Probes attention heads for truthfulness, identifies most informative heads, applies activation shifting at inference time
- **Code Available**: Yes — https://github.com/likenneth/honest_llama
- **Relevance**: Demonstrates the viability of probing for binary concept directions and using them for intervention. The head-level probing could help identify which attention heads encode "Pokemon knowledge."

### Paper 5: Discovering Latent Knowledge in Language Models Without Supervision (Burns et al., 2022)
- **Authors**: Collin Burns, Haotian Ye, Dan Klein, Jacob Steinhardt
- **Year**: 2022
- **Source**: arXiv:2212.03827
- **Key Contribution**: Introduces Contrast-Consistent Search (CCS), an unsupervised method for finding truth directions by enforcing logical consistency between contrast pairs.
- **Relevance**: CCS could be applied as an alternative to supervised probing for finding the Pokemon direction, using Pokemon/non-Pokemon contrast pairs.

### Paper 6: Language Models Represent Space and Time (Gurnee & Tegmark, 2023)
- **Authors**: Wes Gurnee, Max Tegmark
- **Year**: 2023
- **Source**: arXiv:2310.02207
- **Key Contribution**: Shows that LLMs develop linear representations of spatial (latitude/longitude) and temporal (year) information, demonstrating that LLMs build structured world models.
- **Relevance**: Demonstrates that concepts beyond truth/falsehood (including categorical/spatial concepts) are linearly represented, supporting the hypothesis that "Pokemon membership" could also be linearly encoded.

### Paper 7: Finding Neurons in a Haystack: Case Studies with Sparse Probing (Gurnee et al., 2023)
- **Authors**: Wes Gurnee, Neel Nanda, et al.
- **Year**: 2023
- **Source**: arXiv:2309.00941
- **Key Contribution**: Uses sparse probing to find small sets of neurons encoding specific features. Shows that many high-level features (e.g., "is a basketball-related entity") are encoded by a surprisingly small number of neurons.
- **Relevance**: Sparse probing methodology could identify individual neurons encoding "Pokemon-ness" and reveal whether the concept is distributed or localized.

### Paper 8: Steering Llama 2 via Contrastive Activation Addition (Turner et al., 2023)
- **Authors**: Alexander Turner, et al.
- **Year**: 2023
- **Source**: arXiv:2308.10718
- **Key Contribution**: Introduces Contrastive Activation Addition (CAA) — computing difference vectors from contrastive prompt pairs and adding them to steer model behavior.
- **Relevance**: CAA methodology directly applies: we could steer a model by adding the "Pokemon direction" to non-Pokemon entity representations and observe how the model's behavior changes.

### Paper 9: Sparse Autoencoders Find Highly Interpretable Features in Language Models (Cunningham et al., 2023)
- **Authors**: Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, Lee Sharkey
- **Year**: 2023
- **Source**: arXiv:2310.01166
- **Key Contribution**: Demonstrates that sparse autoencoders (SAEs) can decompose LLM activations into monosemantic, interpretable features, addressing the polysemanticity problem.
- **Relevance**: SAEs could potentially identify a dedicated "Pokemon" feature in the decomposed representation, providing an alternative to probing-based approaches.

### Paper 10: Refusal in Language Models Is Mediated by a Single Direction (Arditi et al., 2024)
- **Authors**: Andy Arditi, et al.
- **Year**: 2024
- **Source**: arXiv:2406.19236
- **Key Contribution**: Shows that refusal behavior in LLMs is mediated by a single direction in activation space, which can be ablated to remove refusal.
- **Relevance**: Demonstrates that even complex behavioral concepts can be captured by single linear directions, supporting the plausibility of a "Pokemon direction."

### Paper 11: COPEN: Probing Conceptual Knowledge in Pre-trained Language Models (Li et al., 2022)
- **Authors**: Hao Li, et al.
- **Year**: 2022
- **Source**: arXiv:2210.07229
- **Key Contribution**: Introduces a benchmark for probing conceptual knowledge (properties, taxonomy, causal relations) in pre-trained language models.
- **Relevance**: Directly relevant as a benchmark for probing taxonomic knowledge (e.g., "is X a member of category Y?"), which is exactly what we're doing with Pokemon.

## Common Methodologies

### 1. Difference-in-Means / Mass-Mean Probing
Used in: Marks & Tegmark (2023), Park et al. (2023), Zou et al. (2023), Turner et al. (2023)
- Compute mean activation for positive examples (Pokemon) and negative examples (non-Pokemon)
- The difference vector serves as the concept direction
- Simple, optimization-free, and often more causally implicated than trained probes

### 2. Linear Probing (Logistic Regression)
Used in: All probing papers
- Train a linear classifier on LLM activations to predict concept membership
- The learned weight vector approximates the concept direction
- May pick up correlated features rather than the true concept direction

### 3. PCA Visualization
Used in: Marks & Tegmark (2023), Li et al. (2023)
- Project activations onto top principal components
- Visualize separation between concept categories
- Quick diagnostic for whether linear structure exists

### 4. Causal Interventions
Used in: Marks & Tegmark (2023), Li et al. (2023b), Turner et al. (2023)
- Add/subtract concept direction to/from model activations
- Measure whether this changes model outputs in the expected way
- Validates that the direction is causally involved, not just correlational

### 5. Sparse Autoencoders
Used in: Cunningham et al. (2023), and many follow-up works
- Train SAEs on LLM activations to learn interpretable features
- Can identify monosemantic features corresponding to specific concepts

## Standard Baselines

- **Random direction**: Accuracy of a random direction as a probe
- **Logistic regression probe**: Standard supervised linear probe
- **CCS probe**: Unsupervised probe using contrast-consistent search
- **Few-shot prompting**: Model's own classification via prompting

## Evaluation Metrics

- **Classification accuracy**: How well the probe separates the two classes
- **Out-of-distribution generalization**: How well probes trained on one dataset transfer to others
- **Normalized Indirect Effect (NIE)**: Measures causal influence of interventions
- **Cosine similarity**: Alignment between concept directions from different sources

## Datasets in the Literature

- **Geometry of Truth datasets** (Marks & Tegmark): cities, sp_en_trans, larger_than, etc. — Available at the repo
- **TruthfulQA** (Lin et al., 2022): Benchmark for measuring LLM truthfulness
- **Big Analogy Test Set (BATS 3.0)** (Gladkova et al., 2016): Counterfactual word pairs for 22 concepts
- **Custom Pokemon dataset**: Created for this project (see datasets/)

## Gaps and Opportunities

1. **Novel concept category**: No prior work has examined "Pokemon membership" as a concept direction. This is a fun, well-defined binary concept that is clearly known by modern LLMs.

2. **Graded concept membership**: While prior work focuses on binary true/false, our research uniquely asks about **degrees** of concept membership — which non-Pokemon are *closest* to being Pokemon? This extends the linear representation framework beyond classification to scoring.

3. **Pop culture concepts**: Most work focuses on factual knowledge (geography, language) or safety-relevant concepts (truthfulness, harmlessness). Studying fictional category membership tests whether the same linear structure applies to pop culture knowledge.

4. **Cross-category analysis**: By scoring diverse non-Pokemon entities (real animals, mythical creatures, Digimon, everyday objects), we can examine whether the "Pokemon quality" direction captures meaningful semantic structure.

## Recommendations for Our Experiment

### Recommended Approach
1. **Model**: Use a LLaMA-family model (e.g., LLaMA-2-7B or LLaMA-2-13B) for consistency with prior work
2. **Activation extraction**: Extract residual stream activations at middle layers (guided by patching experiments), over the last token position of the entity name
3. **Probe training**: Use difference-in-means (mass-mean probe) as the primary method; compare with logistic regression
4. **Statement format**: "[Entity name] is a Pokemon." following the Geometry of Truth template
5. **Evaluation**:
   - Classification accuracy on held-out Pokemon/non-Pokemon
   - Cross-validation with different Pokemon splits
   - Score ALL non-Pokemon entities by projection onto the Pokemon direction
   - Rank non-Pokemon by "Pokemon quality" and analyze which categories score highest

### Recommended Datasets
- **Training/test**: `pokemon_true_false.csv` (300 Pokemon + 286 non-Pokemon entities)
- **Scoring**: `non_pokemon_entities.csv` (all non-Pokemon entities for quality scoring)
- **Reference**: `all_pokemon.csv` (complete list of 809 Pokemon with metadata)

### Recommended Metrics
- Classification accuracy (binary: is it a Pokemon?)
- Projection magnitude onto the Pokemon direction (continuous: how Pokemon-like is it?)
- PCA visualization showing Pokemon vs. non-Pokemon separation
- Category-level analysis (which categories of non-Pokemon score highest?)

### Methodological Considerations
- **Layer selection**: Truth representations emerge in middle layers; we should scan all layers and identify where Pokemon/non-Pokemon separation is strongest
- **Token position**: Use the last token of the entity name, or the period/end-of-statement token
- **Model scale**: Larger models should show stronger linear structure (per Geometry of Truth findings)
- **Confounding features**: Be aware that the "Pokemon direction" might capture "fictional entity" or "Japanese media" rather than specifically "Pokemon." Use Digimon as a control to test this.
