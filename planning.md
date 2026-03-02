# Research Plan: Do Any Non-Pokemon Have Non-Trivial Pokemon Quality?

## Motivation & Novelty Assessment

### Why This Research Matters
The linear representation hypothesis — that high-level concepts are encoded as directions in LLM activation space — has been demonstrated for truth, spatial/temporal knowledge, and safety-relevant concepts. However, it has never been tested on **pop culture categorical membership** like "is a Pokemon." Understanding how LLMs encode such knowledge tells us about:
1. How models organize fictional vs. factual taxonomic knowledge
2. Whether categorical boundaries are sharp or graded in representation space
3. What latent "similarity" structure exists between entities the model knows about

### Gap in Existing Work
Based on the literature review, all prior linear probing studies focus on:
- Truth/falsehood (Marks & Tegmark, Burns et al.)
- Spatial/temporal concepts (Gurnee & Tegmark)
- Safety concepts — honesty, harmlessness (Zou et al., Li et al.)
- General factual knowledge (Hernandez et al.)

**No work** has examined fictional category membership (e.g., Pokemon, Digimon, Star Wars characters) as a linear direction. Furthermore, no work has specifically asked: given a concept direction, which **out-of-category** entities project most strongly onto it? This "graded membership" analysis extends binary probing to a continuous scoring paradigm.

### Our Novel Contribution
1. **First mechanistic study of fictional category membership** in LLMs
2. **Graded membership analysis**: scoring non-Pokemon entities by their projection onto the "Pokemon direction" to discover which non-Pokemon are closest to being Pokemon
3. **Cross-category analysis**: comparing Pokemon-quality scores across semantic categories (real animals, Digimon, mythical creatures, everyday objects, etc.)
4. **Validation via causal intervention**: testing whether adding the Pokemon direction to entity representations changes model behavior

### Experiment Justification
- **Experiment 1 (Probe Training & Layer Sweep)**: Necessary to establish that the Pokemon concept *is* linearly encoded and to find the optimal layer.
- **Experiment 2 (Pokemon Quality Scoring)**: The core research question — which non-Pokemon have the highest Pokemon quality? This is the main novel contribution.
- **Experiment 3 (PCA Visualization)**: Provides intuitive visual evidence of the representation structure.
- **Experiment 4 (Causal Validation)**: Validates that the direction is causally meaningful, not just correlational.

## Research Question
Is the concept "X is a Pokemon" linearly encoded in LLM residual stream activations, and if so, which non-Pokemon entities have the highest projection onto this "Pokemon direction"?

## Background and Motivation
Modern LLMs encode a vast array of knowledge about the world, including knowledge about fictional universes. Pokemon is a well-defined category of ~800+ named creatures that any large LLM has been trained on. The linear representation hypothesis suggests this categorical membership should be encoded as a direction in activation space. If we can find this direction, we can use it as a continuous "Pokemon-ness" score for any entity, revealing what the model considers most Pokemon-like among things that aren't actually Pokemon.

## Hypothesis Decomposition
1. **H1**: There exists a linear direction in the residual stream of LLMs that separates Pokemon from non-Pokemon entities with high accuracy (>90%).
2. **H2**: This direction is strongest in middle-to-late layers (consistent with Marks & Tegmark findings for truth).
3. **H3**: Digimon and mythical creatures project more strongly onto the Pokemon direction than everyday objects and famous people.
4. **H4**: Adding the Pokemon direction vector to non-Pokemon entity representations causes the model to output Pokemon-consistent responses.

## Proposed Methodology

### Approach
We use the **difference-in-means probing** methodology from the Geometry of Truth paper, adapted for Pokemon membership. We:
1. Present the model with statements of the form "[Entity] is a Pokemon." for both Pokemon and non-Pokemon entities
2. Extract residual stream activations at the last token position across all layers
3. Compute the Pokemon direction as the difference between mean Pokemon activations and mean non-Pokemon activations
4. Train linear probes (logistic regression, mass-mean) to validate the direction
5. Project all non-Pokemon entities onto this direction to get "Pokemon quality" scores
6. Validate causally by adding the direction to activations during inference

### Model Selection
**Primary model**: GPT-2 XL (1.5B parameters) or Pythia-6.9B
- These models are small enough to run locally with our GPU setup
- They have sufficient knowledge of Pokemon (trained on internet data)
- We can access full internal activations (not possible with API-only models)
- Consistent with the mechanistic interpretability literature

**Backup**: If results are weak, try LLaMA-2-7B for stronger representations.

### Experimental Steps

#### Step 1: Activation Extraction
- Load model onto GPU
- For each statement in pokemon_true_false.csv, run a forward pass
- Extract residual stream activations at the last token position for all layers
- Save activations as tensors

#### Step 2: Layer Sweep
- For each layer, train a difference-in-means probe and logistic regression probe
- Compute classification accuracy on held-out test set (80/20 split)
- Identify the layer with the best separation

#### Step 3: Pokemon Direction Extraction
- At the best layer, compute the Pokemon direction via difference-in-means
- Also extract the direction from logistic regression weights
- Compare directions via cosine similarity

#### Step 4: Pokemon Quality Scoring
- Project all non-Pokemon entity activations onto the Pokemon direction
- Rank by projection magnitude
- Analyze by category (real animals, Digimon, mythical creatures, etc.)

#### Step 5: PCA Visualization
- Reduce activations to 2D via PCA at the best layer
- Color-code by label (Pokemon vs. non-Pokemon) and by category
- Look for cluster structure

#### Step 6: Causal Validation
- For top-scoring non-Pokemon entities, add the Pokemon direction to their activations
- Check if the model's next-token predictions change in a Pokemon-consistent way
- Example: does "Seahorse is a" complete differently with/without the Pokemon direction?

### Baselines
1. **Random direction**: Classification accuracy using a random unit vector
2. **Logistic regression probe**: Standard supervised baseline
3. **Few-shot prompting**: Ask the model directly "Is X a Pokemon?" to compare internal vs. behavioral knowledge

### Evaluation Metrics
1. **Binary classification accuracy** (probe quality)
2. **AUROC** (probe quality across thresholds)
3. **Pokemon Quality Score** (projection magnitude, continuous)
4. **Category-level mean scores** (which categories score highest?)
5. **Cosine similarity** between different probe directions

### Statistical Analysis Plan
- Report accuracy with 95% confidence intervals (bootstrap, n=1000)
- Compare category-level scores with Kruskal-Wallis test (non-parametric)
- Post-hoc pairwise comparisons with Bonferroni correction
- Effect size: Cohen's d for category comparisons
- Significance level: α = 0.05

## Expected Outcomes
- **If H1 supported**: >90% classification accuracy at best layer, confirming Pokemon membership is linearly encoded
- **If H3 supported**: Digimon and mythical creatures will rank highest in Pokemon quality; everyday objects lowest
- **Interesting regardless**: The ranking of specific non-Pokemon entities reveals what features the model associates with "Pokemon-ness" (creature-like, fantastical, Japanese media, etc.)

## Timeline and Milestones
1. Environment setup & activation extraction: ~20 min
2. Layer sweep & probe training: ~15 min
3. Pokemon quality scoring & ranking: ~15 min
4. PCA visualization: ~10 min
5. Causal validation experiments: ~20 min
6. Analysis & documentation: ~30 min

## Potential Challenges
1. **Model may not know enough Pokemon**: Mitigated by using well-known Pokemon (Gen 1-7 all appear frequently on the internet)
2. **Direction may capture "fictional entity" not "Pokemon"**: Mitigated by including Digimon as a control — if the direction is truly Pokemon-specific, Digimon should score lower than Pokemon but possibly higher than real animals
3. **Small dataset**: 300 Pokemon + 286 non-Pokemon is modest but sufficient for linear probing (similar sizes used in Geometry of Truth)
4. **GPU memory**: RTX A6000 has 49GB, more than sufficient for any model up to 13B

## Success Criteria
1. Binary classification accuracy >85% at best layer
2. Clear PCA separation between Pokemon and non-Pokemon
3. Meaningful ranking of non-Pokemon entities (face-valid ordering)
4. Statistically significant differences between category-level scores
5. Some evidence of causal influence from the Pokemon direction
