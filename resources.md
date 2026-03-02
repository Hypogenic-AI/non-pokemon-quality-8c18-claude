# Resources Catalog

## Summary

This document catalogs all resources gathered for the research project "Do Any Non-Pokemon Have Non-Trivial Pokemon Quality?", which investigates whether the concept "is a Pokemon" is linearly encoded in LLM representations and can be used to identify non-Pokemon entities with high "Pokemon quality."

## Papers
Total papers downloaded: 21

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| The Geometry of Truth | Marks, Tegmark | 2023 | papers/marks2023_geometry_of_truth.pdf | **Core reference**: linear truth representations, mass-mean probing |
| The Linear Representation Hypothesis | Park, Choe, Veitch | 2023 | papers/park2023_linear_representation_hypothesis.pdf | **Core reference**: theoretical foundation, causal inner product |
| Representation Engineering | Zou et al. | 2023 | papers/zou2023_representation_engineering.pdf | **Core reference**: RepE framework, LAT pipeline |
| Inference-Time Intervention | Li et al. | 2023 | papers/li2023_inference_time_intervention.pdf | Attention head probing for truthfulness |
| Discovering Latent Knowledge | Burns et al. | 2022 | papers/burns2022_discovering_latent_knowledge.pdf | CCS unsupervised probing method |
| Language Models Represent Space and Time | Gurnee, Tegmark | 2023 | papers/gurnee2023_language_models_space_time.pdf | Linear world model representations |
| Finding Neurons in a Haystack | Gurnee et al. | 2023 | papers/gurnee2023_finding_neurons_haystack.pdf | Sparse probing methodology |
| Steering Llama 2 via CAA | Turner et al. | 2023 | papers/turner2023_steering_llama2_contrastive.pdf | Contrastive Activation Addition |
| Improving Activation Steering | Todd et al. | 2023 | papers/todd2023_improving_activation_steering.pdf | Mean-centring for better steering |
| Refusal Mediated by Single Direction | Arditi et al. | 2024 | papers/arditi2024_refusal_single_direction.pdf | Single-direction concept control |
| Emergent Linear Representations | Nanda et al. | 2023 | papers/nanda2023_emergent_linear_representations.pdf | Linear representations in world models |
| Linearity of Relation Decoding | Hernandez et al. | 2023 | papers/hernandez2023_linearity_relation_decoding.pdf | Linear relational knowledge |
| Implicit Representations of Meaning | Li et al. | 2021 | papers/li2021_implicit_representations.pdf | Probing meaning representations |
| Sparse Autoencoders Find Interpretable Features | Cunningham et al. | 2023 | papers/cunningham2023_sparse_autoencoders.pdf | SAE methodology |
| ReFT: Representation Finetuning | Wu et al. | 2024 | papers/wu2024_reft.pdf | Low-rank representation interventions |
| In-Context Learning Creates Task Vectors | Hendel et al. | 2023 | papers/hendel2023_in_context_task_vectors.pdf | Task vectors from ICL |
| COPEN: Probing Conceptual Knowledge | Li et al. | 2022 | papers/li2022_copen.pdf | Conceptual knowledge probing benchmark |
| Beyond Single Concept Vector | Zhao et al. | 2024 | papers/zhao2024_beyond_single_concept_vector.pdf | Gaussian concept subspaces |
| Exploring Concept Depth | Ren et al. | 2024 | papers/ren2024_concept_depth.pdf | Layer-wise concept acquisition |
| TruthX | Zhang et al. | 2024 | papers/zhang2024_truthx.pdf | Truthful space editing |
| Mechanistic Interpretability Review | Bereska, Gavves | 2024 | papers/bereska2024_mechanistic_interpretability_review.pdf | Comprehensive survey |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets created: 4

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| pokemon_true_false.csv | Custom | 586 rows | Binary classification | datasets/pokemon_true_false.csv | Main training/test dataset |
| non_pokemon_entities.csv | Custom | 286 rows | Scoring | datasets/non_pokemon_entities.csv | All non-Pokemon for quality scoring |
| all_pokemon.csv | fanzeyi/pokemon.json | 809 rows | Reference | datasets/all_pokemon.csv | Complete Pokemon list |
| pokemon_names.json | fanzeyi/pokemon.json | 809 entries | Reference | datasets/pokemon_names.json | Structured Pokemon data |

See datasets/README.md for detailed descriptions.

## Code Repositories
Total repositories cloned: 4

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| geometry-of-truth | github.com/saprmarks/geometry-of-truth | Primary codebase: probes, activation extraction | code/geometry-of-truth/ | **Main reference implementation** |
| representation-engineering | github.com/andyzoujm/representation-engineering | RepE framework for concept extraction/control | code/representation-engineering/ | General RepE framework |
| linear_rep_geometry | github.com/KihoPark/linear_rep_geometry | Causal inner product implementation | code/linear_rep_geometry/ | Theoretical tools |
| honest_llama | github.com/likenneth/honest_llama | ITI: attention head probing | code/honest_llama/ | Head-level probing |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
- Used paper-finder service with 7 different search queries covering: probing, linear representations, mechanistic interpretability, concept bottleneck models, representation engineering, truth directions, sparse autoencoders
- Total unique papers found: 274 across all searches
- Selected top 21 papers based on relevance score (≥2) and citation count, prioritizing papers directly related to linear probing, concept directions, and binary classification in LLM representations
- Deep read 3 core papers; skimmed remaining papers via abstracts from search results

### Selection Criteria
- **Core papers**: Must demonstrate linear probing for binary concepts in LLMs (Geometry of Truth, Linear Rep Hypothesis, RepE)
- **Supporting papers**: Must provide relevant methodology (CAA, SAE, CCS), theory (emergent representations, concept depth), or evaluation frameworks (COPEN, concept probing)
- **Excluded**: Papers focused purely on vision models, papers without clear methodological contribution to our specific task

### Challenges Encountered
- Some paper-finder searches timed out; successfully completed 4/7 searches
- Pokemon-specific interpretability research does not exist; this is a novel application
- No existing "Pokemon membership" dataset; created custom dataset from Pokemon database

### Gaps and Workarounds
- No existing benchmark for fictional category membership probing; created custom Pokemon/non-Pokemon dataset
- Limited to Gen 1-7 Pokemon (809 entities) from available JSON data; sufficient for experiments
- Non-Pokemon entities manually curated to span semantic gradient from "very Pokemon-like" to "not at all Pokemon-like"

## Recommendations for Experiment Design

### 1. Primary Dataset
**pokemon_true_false.csv** — 300 Pokemon + 286 non-Pokemon entities in the statement format "[Entity] is a Pokemon." with binary labels. Split 80/20 for train/test.

### 2. Baseline Methods
- **Difference-in-means (mass-mean probe)**: Primary method, following Marks & Tegmark (2023)
- **Logistic regression probe**: Standard supervised baseline
- **CCS probe**: Unsupervised baseline using Pokemon/non-Pokemon contrast pairs
- **Random baseline**: Random direction for comparison

### 3. Evaluation Metrics
- Binary classification accuracy on held-out Pokemon/non-Pokemon
- Projection scores on the Pokemon direction for all non-Pokemon entities
- PCA visualizations showing Pokemon/non-Pokemon separation
- Category-level ranking (which non-Pokemon categories score highest?)
- Causal intervention experiments (does adding the Pokemon direction make the model treat entities as Pokemon?)

### 4. Code to Adapt/Reuse
**geometry-of-truth** is the most directly reusable codebase:
- `generate_acts.py`: Adapt for our Pokemon statements
- `probes.py`: Use MMProbe and LRProbe directly
- `interventions.py`: Adapt for Pokemon-direction interventions

### 5. Key Experimental Questions
1. Is there a clear linear separation between Pokemon and non-Pokemon in LLM representations?
2. Which layer shows the strongest separation?
3. Which non-Pokemon entities have the highest "Pokemon quality" (projection onto the Pokemon direction)?
4. Do Digimon score higher than real animals? Do mythical creatures score higher than everyday objects?
5. Does adding the "Pokemon direction" to a non-Pokemon entity's representation cause the model to treat it as a Pokemon?
6. Is the Pokemon direction robust across different model sizes?
