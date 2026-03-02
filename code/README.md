# Cloned Repositories

## Repo 1: geometry-of-truth
- **URL**: https://github.com/saprmarks/geometry-of-truth
- **Purpose**: Primary codebase for probing LLM representations of true/false concepts. Contains the exact probe implementations (LR, mass-mean, CCS) and activation extraction pipeline we will adapt.
- **Location**: code/geometry-of-truth/
- **Key files**:
  - `generate_acts.py`: Extracts hidden state activations from LLMs for given statements
  - `probes.py`: Implements LRProbe, MMProbe (mass-mean), and CCSProbe
  - `interventions.py`: Causal intervention experiments
  - `datasets/`: Reference datasets showing the expected CSV format
  - `generalization.ipynb`: Notebook for probe generalization experiments
- **Dependencies**: PyTorch, transformers, nnsight, pandas
- **Notes**: This is the most directly useful repo. Our experiment will closely follow this codebase, replacing truth/falsehood datasets with Pokemon/non-Pokemon datasets.

## Repo 2: representation-engineering
- **URL**: https://github.com/andyzoujm/representation-engineering
- **Purpose**: General framework for representation engineering (RepE), including Linear Artificial Tomography (LAT) for concept extraction and representation control.
- **Location**: code/representation-engineering/
- **Key files**:
  - `repe/`: Core library for representation engineering
  - `examples/`: Example notebooks for various concepts (honesty, emotion, etc.)
- **Dependencies**: PyTorch, transformers
- **Notes**: Provides a more general framework than geometry-of-truth. Could be used for representation control experiments (steering model to treat non-Pokemon as Pokemon).

## Repo 3: linear_rep_geometry
- **URL**: https://github.com/KihoPark/linear_rep_geometry
- **Purpose**: Implementation of the causal inner product framework for understanding geometry of linear representations in LLMs.
- **Location**: code/linear_rep_geometry/
- **Key files**:
  - Analysis notebooks for validating the causal inner product
  - Code for estimating concept directions from counterfactual pairs
- **Dependencies**: PyTorch, transformers
- **Notes**: Provides theoretical tools for the causal inner product, which can ensure our Pokemon direction is geometrically meaningful.

## Repo 4: honest_llama
- **URL**: https://github.com/likenneth/honest_llama
- **Purpose**: Inference-Time Intervention (ITI) for eliciting truthful answers from LLMs by probing attention heads and shifting activations.
- **Location**: code/honest_llama/
- **Key files**:
  - Probing scripts for identifying informative attention heads
  - Intervention code for activation shifting
- **Dependencies**: PyTorch, transformers
- **Notes**: Provides attention-head-level probing methodology that could complement our layer-level analysis.
