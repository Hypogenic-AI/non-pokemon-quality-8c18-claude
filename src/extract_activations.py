"""
Extract residual stream activations from an LLM for Pokemon/non-Pokemon statements.
Saves activations per layer for downstream probing.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Paths
BASE_DIR = "/workspaces/non-pokemon-quality-8c18-claude"
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "pokemon_true_false.csv")
NON_POKEMON_PATH = os.path.join(BASE_DIR, "datasets", "non_pokemon_entities.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ACTS_DIR = os.path.join(RESULTS_DIR, "activations")
os.makedirs(ACTS_DIR, exist_ok=True)


def load_model_and_tokenizer(model_name="EleutherAI/pythia-1.4b", device="cuda:0"):
    """Load model and tokenizer. We use Pythia-1.4B as a good balance of
    capability and speed. It has solid Pokemon knowledge from internet training data."""
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device,
        output_hidden_states=True,
    )
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, Hidden dim: {model.config.hidden_size}")
    return model, tokenizer


def extract_activations(statements, model, tokenizer, device="cuda:0", batch_size=32):
    """Extract residual stream activations at the last token position for all layers.

    Returns: dict mapping layer_idx -> tensor of shape (n_statements, hidden_dim)
    """
    n_layers = model.config.num_hidden_layers + 1  # +1 for embedding layer
    all_acts = {i: [] for i in range(n_layers)}

    for start in tqdm(range(0, len(statements), batch_size), desc="Extracting activations"):
        batch = statements[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        hidden_states = outputs.hidden_states  # tuple of (n_layers+1) tensors

        # Get last non-padding token position for each sequence
        attention_mask = inputs["attention_mask"]
        # last_token_idx: for each sequence, index of last real token
        last_token_idx = attention_mask.sum(dim=1) - 1  # shape: (batch_size,)

        for layer_idx, layer_hidden in enumerate(hidden_states):
            # layer_hidden: (batch_size, seq_len, hidden_dim)
            batch_acts = []
            for i in range(layer_hidden.size(0)):
                act = layer_hidden[i, last_token_idx[i], :].cpu().float()
                batch_acts.append(act)
            all_acts[layer_idx].append(torch.stack(batch_acts))

    # Concatenate all batches
    for layer_idx in all_acts:
        all_acts[layer_idx] = torch.cat(all_acts[layer_idx], dim=0)

    return all_acts


def main():
    device = "cuda:0"
    model_name = "EleutherAI/pythia-1.4b"

    # Load data
    df_train = pd.read_csv(DATASET_PATH)
    df_nonpokemon = pd.read_csv(NON_POKEMON_PATH)

    print(f"Training dataset: {len(df_train)} statements ({df_train['label'].sum()} Pokemon, {(1-df_train['label']).sum():.0f} non-Pokemon)")
    print(f"Non-Pokemon scoring set: {len(df_nonpokemon)} entities")

    # Load model
    model, tokenizer = load_model_and_tokenizer(model_name, device)

    # Extract activations for training/test data
    print("\n=== Extracting activations for training/test data ===")
    train_statements = df_train["statement"].tolist()
    train_acts = extract_activations(train_statements, model, tokenizer, device)

    # Save training activations and labels
    train_labels = torch.tensor(df_train["label"].values, dtype=torch.long)
    train_categories = df_train["category"].tolist()
    train_entities = df_train["entity"].tolist()

    torch.save({
        "activations": train_acts,
        "labels": train_labels,
        "categories": train_categories,
        "entities": train_entities,
        "statements": train_statements,
    }, os.path.join(ACTS_DIR, "train_activations.pt"))
    print(f"Saved training activations: {train_acts[0].shape[0]} statements, {len(train_acts)} layers")

    # Extract activations for non-Pokemon scoring set
    print("\n=== Extracting activations for non-Pokemon scoring set ===")
    nonpokemon_statements = df_nonpokemon["statement"].tolist()
    nonpokemon_acts = extract_activations(nonpokemon_statements, model, tokenizer, device)

    nonpokemon_entities = df_nonpokemon["entity"].tolist()
    nonpokemon_categories = df_nonpokemon["category"].tolist()

    torch.save({
        "activations": nonpokemon_acts,
        "entities": nonpokemon_entities,
        "categories": nonpokemon_categories,
        "statements": nonpokemon_statements,
    }, os.path.join(ACTS_DIR, "nonpokemon_activations.pt"))
    print(f"Saved non-Pokemon activations: {nonpokemon_acts[0].shape[0]} statements, {len(nonpokemon_acts)} layers")

    # Save config
    config = {
        "model_name": model_name,
        "seed": SEED,
        "n_train_statements": len(train_statements),
        "n_nonpokemon_statements": len(nonpokemon_statements),
        "n_layers": len(train_acts),
        "hidden_dim": train_acts[0].shape[1],
        "timestamp": datetime.now().isoformat(),
        "device": device,
    }
    with open(os.path.join(RESULTS_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\nDone! Activations saved to:", ACTS_DIR)


if __name__ == "__main__":
    main()
