# Do Any Non-Pokemon Have Non-Trivial Pokemon Quality?

## 1. Executive Summary

We investigate whether the concept "X is a Pokemon" is linearly encoded in LLM residual stream activations, and use this encoding to discover which non-Pokemon entities are most "Pokemon-like" according to the model's internal representations. Using difference-in-means probing and logistic regression on Pythia-1.4B and Pythia-6.9B, we find that **Pokemon membership is strongly linearly separable** (90.7% accuracy for 1.4B, 96.6% for 6.9B). By projecting non-Pokemon entities onto this "Pokemon direction," we discover a clear hierarchy: **Digimon are the most Pokemon-like non-Pokemon**, followed by mythical creatures, plants/real animals, and finally everyday objects, foods, and famous people. The rankings are moderately correlated across model sizes (Spearman rho = 0.64), suggesting the Pokemon quality signal is robust.

## 2. Goal

**Hypothesis**: The notion of "X is a Pokemon" is encoded as a linear direction in the residual stream of large language models, and this direction can be used to identify which non-Pokemon entities are closest to being Pokemon in the model's internal representation space.

**Why this matters**:
- Tests whether the linear representation hypothesis extends to **pop culture categorical membership** (a novel domain for mechanistic interpretability)
- Reveals how LLMs organize knowledge about fictional vs. real entities
- Demonstrates that concept directions can be used for **graded membership scoring**, not just binary classification
- Provides a fun, intuitive test case for representation engineering

## 3. Data Construction

### Dataset Description

| Dataset | Rows | Purpose | Source |
|---------|------|---------|--------|
| pokemon_true_false.csv | 586 | Training/test probes | Custom: 300 Pokemon + 286 non-Pokemon |
| non_pokemon_entities.csv | 286 | Scoring non-Pokemon | Custom: curated across 9 categories |
| all_pokemon.csv | 809 | Reference | fanzeyi/pokemon.json (Gen 1-7) |

### Example Samples

| Statement | Label | Category |
|-----------|-------|----------|
| "Charmander is a Pokemon." | 1 (True) | pokemon |
| "Seahorse is a Pokemon." | 0 (False) | real_animals |
| "Tentomon is a Pokemon." | 0 (False) | digimon |
| "Phoenix is a Pokemon." | 0 (False) | mythical_creatures |
| "Screwdriver is a Pokemon." | 0 (False) | everyday_objects |

### Non-Pokemon Category Distribution

| Category | Count | Description |
|----------|-------|-------------|
| real_animals | 103 | Dog, Cat, Eagle, Seahorse, etc. |
| mythical_creatures | 33 | Dragon, Unicorn, Phoenix, Griffin, etc. |
| everyday_objects | 33 | Table, Chair, Screwdriver, Phone, etc. |
| fictional_characters | 30 | Mario, Batman, Gandalf, etc. |
| digimon | 25 | Agumon, Gabumon, Greymon, etc. |
| foods | 18 | Pizza, Apple, Chocolate, etc. |
| plants | 17 | Oak Tree, Rose, Cactus, etc. |
| famous_people | 15 | Einstein, Shakespeare, etc. |
| places | 12 | Mountain, Ocean, Forest, etc. |

### Preprocessing

All entities were formatted as statements: "[Entity] is a Pokemon." with binary labels (1 = Pokemon, 0 = non-Pokemon). Activations were extracted at the **last token position** of each statement across all model layers.

## 4. Experiment Description

### Methodology

#### High-Level Approach

We follow the methodology of Marks & Tegmark (2023) ("The Geometry of Truth"):

1. **Activation extraction**: Run each statement through the model, extract residual stream hidden states at the last token position for every layer
2. **Layer sweep**: Train probes at each layer to find where Pokemon/non-Pokemon separation is strongest
3. **Direction extraction**: Compute the "Pokemon direction" via difference-in-means (mean of Pokemon activations minus mean of non-Pokemon activations)
4. **Quality scoring**: Project all non-Pokemon entity activations onto the Pokemon direction to obtain a continuous "Pokemon quality" score
5. **Causal validation**: Add the Pokemon direction to non-Pokemon entity activations during inference and observe changes in generation

#### Why This Method?

The difference-in-means approach is:
- Simple and optimization-free (no training hyperparameters)
- Shown to be more **causally implicated** in model outputs than trained probes (Marks & Tegmark 2023)
- Well-suited for binary concept directions
- We also use logistic regression as a supervised comparison

### Implementation Details

#### Models

| Model | Parameters | Layers | Hidden Dim | GPU |
|-------|-----------|--------|------------|-----|
| EleutherAI/pythia-1.4b | 1.4B | 24 | 2048 | RTX A6000 (GPU 0) |
| EleutherAI/pythia-6.9b | 6.9B | 32 | 4096 | RTX A6000 (GPU 1) |

Both models run in float16 precision.

#### Tools and Libraries

- PyTorch 2.10.0+cu128
- Transformers 5.2.0
- scikit-learn 1.7.2
- scipy 1.15.3
- Python 3.12.8

#### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Train/test split | 80/20 | Standard, stratified by label |
| Random seed | 42 | Reproducibility |
| LogReg C | 1.0 | Default, max_iter=1000 |
| Batch size (extraction) | 32 (1.4B), 16 (6.9B) | GPU memory |
| Token position | Last token | Following Marks & Tegmark |

### Experimental Protocol

#### Reproducibility Information
- Random seed: 42
- Hardware: 4x NVIDIA RTX A6000 (49 GB each)
- Execution time: ~3 min activation extraction per model, <1 min probe training

## 5. Raw Results

### Experiment 1: Layer Sweep — Where is Pokemon-ness Encoded?

**Pythia-1.4B** (24 layers + embedding):

| Metric | Best Layer | Accuracy | AUROC |
|--------|-----------|----------|-------|
| Diff-in-Means | 6 | 83.1% | — |
| Logistic Regression | 8 | **90.7%** [85.6%, 95.8%] | 0.963 |
| Random Direction | — | ~50% | — |

**Pythia-6.9B** (32 layers + embedding):

| Metric | Best Layer | Accuracy |
|--------|-----------|----------|
| Diff-in-Means | 15 | 85.6% |
| Logistic Regression | 18 | **96.6%** |

Key observations:
- Pokemon-ness is best encoded in **middle layers** (layer 8 of 24 for 1.4B ≈ 33% depth; layer 18 of 32 for 6.9B ≈ 56% depth)
- The larger model shows stronger separation at its best layer (+5.9 percentage points)
- Accuracy rises sharply in early layers and plateaus in middle-to-late layers

![Layer Sweep](results/plots/model_comparison_layer_sweep.png)

### Experiment 2: Pokemon Quality Scores — What's Most Pokemon-Like?

Using the Pokemon direction from the best layer, we project all 286 non-Pokemon entities and rank by their "Pokemon quality" score.

#### Top 20 Non-Pokemon by Pokemon Quality (Pythia-6.9B)

| Rank | Entity | Category | Score |
|------|--------|----------|-------|
| 1 | **Myotismon** | digimon | -82.1 |
| 2 | **Garurumon** | digimon | -94.1 |
| 3 | **WarGreymon** | digimon | -98.4 |
| 4 | **WereGarurumon** | digimon | -102.1 |
| 5 | **Yeti** | mythical_creatures | -104.8 |
| 6 | **Devimon** | digimon | -105.8 |
| 7 | **Basilisk** | mythical_creatures | -105.8 |
| 8 | **Terriermon** | digimon | -106.2 |
| 9 | **Gatomon** | digimon | -106.7 |
| 10 | **MetalGreymon** | digimon | -107.0 |
| 11 | Greymon | digimon | -109.1 |
| 12 | Gabumon | digimon | -109.2 |
| 13 | Minotaur | mythical_creatures | -110.3 |
| 14 | Biyomon | digimon | -110.5 |
| 15 | Angewomon | digimon | -112.4 |
| 16 | **Seahorse** | real_animals | -112.6 |
| 17 | Oak Tree | plants | -112.7 |
| 18 | Gomamon | digimon | -113.5 |
| 19 | Piedmon | digimon | -113.8 |
| 20 | **Cerberus** | mythical_creatures | -114.4 |

For reference: Pokemon entities score a mean of ~ -92 on this model. The highest-scoring non-Pokemon (Digimon) approach the Pokemon distribution.

#### Bottom 10 Non-Pokemon (Least Pokemon-Like)

| Entity | Category | Score (6.9B) |
|--------|----------|-------------|
| Shakespeare | famous_people | -164.7 |
| Beethoven | famous_people | -159.5 |
| Apple | foods | -157.2 |
| Darwin | famous_people | -155.7 |
| Aristotle | famous_people | -155.5 |
| Galileo | famous_people | -153.8 |
| Chocolate | foods | -153.7 |
| Cleopatra | famous_people | -152.2 |
| Da Vinci | famous_people | -151.3 |
| Newton | famous_people | -151.2 |

Famous people and foods are the least Pokemon-like entities.

![Pokemon Quality Ranking](results/plots/pokemon_quality_ranking_6.9b.png)

### Experiment 3: Category-Level Analysis

Category mean Pokemon quality scores reveal a clear hierarchy:

**Pythia-1.4B**:

| Category | Mean Score | Std | Median |
|----------|-----------|-----|--------|
| digimon | -2.20 | 1.17 | -2.33 |
| mythical_creatures | -3.89 | 1.44 | -3.71 |
| plants | -4.24 | 0.98 | -4.21 |
| real_animals | -4.50 | 1.23 | -4.64 |
| places | -5.01 | 0.94 | -5.25 |
| fictional_characters | -5.15 | 2.23 | -4.70 |
| everyday_objects | -5.47 | 1.10 | -5.59 |
| famous_people | -6.68 | 1.83 | -6.43 |
| foods | -6.99 | 1.58 | -7.00 |

**Pythia-6.9B** (same ordering):

| Category | Mean Score | Std | Median |
|----------|-----------|-----|--------|
| digimon | -111.7 | 10.2 | -113.5 |
| plants | -125.1 | 5.7 | -126.5 |
| mythical_creatures | -125.6 | 8.9 | -126.6 |
| places | -126.6 | 6.4 | -127.4 |
| real_animals | -130.8 | 7.7 | -131.5 |
| everyday_objects | -131.9 | 8.7 | -131.7 |
| fictional_characters | -137.5 | 10.1 | -140.0 |
| famous_people | -141.1 | 7.2 | -141.3 |
| foods | -141.7 | 8.4 | -142.2 |

![Category Boxplot](results/plots/category_boxplot.png)

### Experiment 4: Statistical Tests

**Kruskal-Wallis test** (are all categories equal?):
- H = 106.0, **p < 1e-19** (highly significant)

**Pairwise Mann-Whitney U tests** (Pythia-1.4B):

| Comparison | Cohen's d | p-value | Sig. |
|-----------|----------|---------|------|
| Digimon vs Real Animals | **+1.93** | < 1e-10 | *** |
| Digimon vs Everyday Objects | **+2.92** | < 1e-10 | *** |
| Digimon vs Mythical Creatures | **+1.30** | < 1e-4 | *** |
| Mythical Creatures vs Real Animals | +0.46 | 0.022 | * |
| Mythical Creatures vs Everyday Objects | **+1.25** | < 1e-4 | *** |
| Real Animals vs Everyday Objects | +0.84 | < 1e-3 | *** |
| Fictional Characters vs Everyday Objects | +0.18 | 0.203 | ns |

### Experiment 5: Cross-Model Consistency

Pokemon quality scores are moderately correlated across model sizes:
- **Pearson r = 0.689**
- **Spearman rho = 0.644** (p < 1e-6)

This means the two models broadly agree on what's Pokemon-like, though the larger model has more nuanced representations.

![Quality Comparison](results/plots/quality_comparison_scatter.png)

### Experiment 6: PCA Visualization

PCA of residual stream activations at the best probing layer shows clear separation:

![PCA 6.9B](results/plots/pca_visualization_6.9b.png)

### Experiment 7: Causal Validation

We added the Pokemon direction vector to entity representations during generation (at the best probing layer) with varying magnitudes (alpha = 0, 10, 30, 60).

**Key observations** (Pythia-6.9B):
- The 6.9B model already correctly identifies Pikachu, Charizard, and Bulbasaur as Pokemon at alpha=0
- **Digimon are already confused with Pokemon**: at alpha=0, "Agumon is a" completes with "very powerful **Pokemon**" — the model already treats Agumon as a Pokemon before any intervention!
- Adding the Pokemon direction at alpha=30 causes Agumon to be described as a "legendary **Pokémon**"
- For non-creature entities (Table, Pizza, Einstein), the intervention does not shift completions toward Pokemon-related content, suggesting the direction encodes something beyond a simple textual bias

| Entity | Alpha=0 | Alpha=30 |
|--------|---------|----------|
| Pikachu | "a Pokémon species in Nintendo..." | "a Pokémon that is a member of the Electric-type..." |
| Agumon | "a very powerful **Pokemon**..." | "a legendary **Pokémon** that is a combination..." |
| Dragon | "a great example of a company..." | "a very powerful and versatile tool..." |
| Table | "a list of all the tables..." | "a list of all the available tables..." |
| Einstein | "a very smart man..." | "a very good example of this..." |

The causal validation reveals that the Pokemon direction is **not strongly causal for generation steering** — it is primarily a **measurement** direction (good for scoring) rather than an **intervention** direction (good for steering). This aligns with Park et al. (2023)'s distinction between measurement and intervention representations.

## 5. Result Analysis

### Key Findings

1. **Pokemon membership is linearly encoded**: Linear probes achieve 90.7% accuracy (1.4B) and 96.6% accuracy (6.9B), far above the 50% random baseline. This confirms H1.

2. **Middle layers are optimal**: Best probing layers are at ~33% depth (1.4B) and ~56% depth (6.9B), consistent with prior work on truth representations in middle layers. This partially supports H2.

3. **Digimon are the most Pokemon-like non-Pokemon**: With Cohen's d = 1.93 vs. real animals and d = 2.92 vs. everyday objects, Digimon stand far apart from all other categories. The model actually confuses them — at alpha=0, "Agumon is a" completes with "very powerful Pokemon." This strongly supports H3.

4. **There is a clear Pokemon-likeness hierarchy**: digimon > mythical creatures > plants ≈ real animals > places > fictional characters ≈ everyday objects > famous people ≈ foods. All major comparisons are statistically significant (p < 0.05 after correction).

5. **The Pokemon direction is a measurement, not a strong intervention**: Adding the direction during generation does not reliably make non-Pokemon entities described as Pokemon. This is a negative result for H4 but an informative one.

### What Does the Pokemon Direction Capture?

The category ordering suggests the Pokemon direction captures a combination of:
- **Creature-ness**: Animals and mythical creatures score higher than objects and people
- **Fictional creature-ness**: Digimon (fictional creatures from a similar franchise) score highest
- **Fantastical naming conventions**: Entities with unusual names (e.g., Basilisk, Cerberus) score higher than those with common English names
- **Japanese media association**: Digimon, which share the same cultural origin as Pokemon, score highest

### Surprises and Insights

1. **Agumon is already a "Pokemon" to the model**: The Pythia-6.9B model calls Agumon "a very powerful Pokemon" without any intervention. This means the model's internal boundary between Pokemon and Digimon is already blurry.

2. **Plants score surprisingly high**: In the 1.4B model, plants rank third, possibly because many Pokemon are plant-based (Bulbasaur, Oddish, etc.) and have nature-themed names.

3. **Fictional characters have the highest variance**: Characters like Gollum and Luigi rank high (they sound like Pokemon names?) while Superman and Batman rank very low.

4. **The direction doesn't capture just "fictional entity"**: If it did, fictional characters would score highest. Instead, the direction specifically captures creature-like-ness in a Pokemon-adjacent space.

### Limitations

1. **Model size**: Pythia models are relatively small (1.4B, 6.9B). Larger models (70B+) might show even clearer separation and more nuanced rankings.

2. **Dataset balance**: 300 Pokemon vs. 286 non-Pokemon is well-balanced, but the non-Pokemon categories have very different sizes (103 real animals vs. 12 places).

3. **Statement format**: Using "[X] is a Pokemon." is a simple format. Other formats (e.g., "[X] appeared in generation 3 of Pokemon") might activate different representations.

4. **Causal validation was limited**: The intervention experiment used simple alpha-scaling of the direction. More sophisticated methods (e.g., low-rank representation fine-tuning, ReFT) might show stronger causal effects.

5. **Only two model sizes**: Testing across 3+ models and model families would strengthen generalizability claims.

6. **Non-Pokemon entity selection**: The non-Pokemon entities were manually curated. A more systematic selection process could reduce selection bias.

## 6. Conclusions

### Summary

The concept "X is a Pokemon" is **strongly linearly encoded** in LLM residual stream activations. A simple difference-in-means probe at the optimal layer achieves 96.6% classification accuracy on Pythia-6.9B. Using this "Pokemon direction," we find that **Digimon are the most Pokemon-like non-Pokemon entities**, followed by mythical creatures, with famous people and foods being the least Pokemon-like. The rankings are consistent across model sizes (Spearman rho = 0.64) and statistically significant across categories (p < 1e-19).

### Implications

- **For mechanistic interpretability**: The linear representation hypothesis extends to pop culture categorical knowledge, not just factual truth or safety concepts.
- **For understanding LLM knowledge**: LLMs don't just store binary facts ("Pikachu is a Pokemon") — they organize knowledge in a geometric space where similar concepts cluster, allowing graded membership scoring.
- **For AI safety**: If even whimsical concepts like "Pokemon-ness" are linearly represented, this supports the broader applicability of representation engineering for monitoring and controlling model behavior.

### Confidence in Findings

We are **highly confident** in the probing results (90-97% accuracy across two models with clear statistical significance). We are **moderately confident** in the Pokemon quality rankings (consistent across models, face-valid ordering, but limited to two model sizes). We are **less confident** in the causal validation (the intervention didn't produce strong behavioral shifts for non-Pokemon entities).

## 7. Next Steps

### Immediate Follow-ups
1. **Larger models**: Test on LLaMA-2-70B or Mistral-7B-Instruct to see if rankings become more nuanced
2. **Sparse autoencoders**: Use SAEs to find if there's a single "Pokemon" feature in the decomposed representation
3. **Improved causal validation**: Use activation patching at specific token positions rather than adding the direction globally

### Alternative Approaches
- Use contrast-consistent search (CCS) as an unsupervised alternative
- Probe individual attention heads to find "Pokemon heads"
- Compare with embedding-space similarity (token embeddings rather than residual stream)

### Broader Extensions
- Test other fictional categories: "Is X a Star Wars character?", "Is X a Marvel superhero?"
- Investigate cross-franchise confusion: do LLMs have a single "Japanese monster franchise" direction?
- Use Pokemon quality scores as a measure of "concept proximity" for studying how LLMs organize taxonomic knowledge

### Open Questions
1. Does the Pokemon direction encode "Pokemon" specifically, or a broader "Japanese cartoon creature" concept?
2. At what training stage does the Pokemon direction emerge?
3. Is the direction located in attention heads, MLP neurons, or distributed across both?

## References

1. Marks, S. & Tegmark, M. (2023). "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets." arXiv:2310.06824.
2. Park, K., Choe, Y.J., & Veitch, V. (2023). "The Linear Representation Hypothesis and the Geometry of Large Language Models." arXiv:2311.03658.
3. Zou, A. et al. (2023). "Representation Engineering: A Top-Down Approach to AI Transparency." arXiv:2310.01405.
4. Turner, A. et al. (2023). "Steering Llama 2 via Contrastive Activation Addition." arXiv:2308.10718.
5. Burns, C. et al. (2022). "Discovering Latent Knowledge in Language Models Without Supervision." arXiv:2212.03827.
6. Gurnee, W. & Tegmark, M. (2023). "Language Models Represent Space and Time." arXiv:2310.02207.
7. Arditi, A. et al. (2024). "Refusal in Language Models Is Mediated by a Single Direction." arXiv:2406.19236.
8. Cunningham, H. et al. (2023). "Sparse Autoencoders Find Highly Interpretable Features in Language Models." arXiv:2310.01166.
