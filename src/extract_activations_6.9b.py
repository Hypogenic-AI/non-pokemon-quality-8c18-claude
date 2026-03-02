"""
Extract residual stream activations from Pythia-6.9B for comparison with 1.4B.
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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = "/workspaces/non-pokemon-quality-8c18-claude"
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "pokemon_true_false.csv")
NON_POKEMON_PATH = os.path.join(BASE_DIR, "datasets", "non_pokemon_entities.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ACTS_DIR_6B = os.path.join(RESULTS_DIR, "activations_6.9b")
os.makedirs(ACTS_DIR_6B, exist_ok=True)


def extract_activations(statements, model, tokenizer, device="cuda:0", batch_size=16):
    n_layers = model.config.num_hidden_layers + 1
    all_acts = {i: [] for i in range(n_layers)}

    for start in tqdm(range(0, len(statements), batch_size), desc="Extracting activations"):
        batch = statements[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        hidden_states = outputs.hidden_states
        attention_mask = inputs["attention_mask"]
        last_token_idx = attention_mask.sum(dim=1) - 1

        for layer_idx, layer_hidden in enumerate(hidden_states):
            batch_acts = []
            for i in range(layer_hidden.size(0)):
                act = layer_hidden[i, last_token_idx[i], :].cpu().float()
                batch_acts.append(act)
            all_acts[layer_idx].append(torch.stack(batch_acts))

    for layer_idx in all_acts:
        all_acts[layer_idx] = torch.cat(all_acts[layer_idx], dim=0)

    return all_acts


def main():
    device = "cuda:1"  # Use second GPU
    model_name = "EleutherAI/pythia-6.9b"

    df_train = pd.read_csv(DATASET_PATH)
    df_nonpokemon = pd.read_csv(NON_POKEMON_PATH)

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map=device,
        output_hidden_states=True,
    )
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, Hidden dim: {model.config.hidden_size}")

    # Extract training activations
    print("\n=== Extracting activations for training/test data ===")
    train_statements = df_train["statement"].tolist()
    train_acts = extract_activations(train_statements, model, tokenizer, device, batch_size=16)

    train_labels = torch.tensor(df_train["label"].values, dtype=torch.long)
    train_categories = df_train["category"].tolist()
    train_entities = df_train["entity"].tolist()

    torch.save({
        "activations": train_acts,
        "labels": train_labels,
        "categories": train_categories,
        "entities": train_entities,
        "statements": train_statements,
    }, os.path.join(ACTS_DIR_6B, "train_activations.pt"))

    # Extract non-Pokemon activations
    print("\n=== Extracting activations for non-Pokemon scoring set ===")
    nonpokemon_statements = df_nonpokemon["statement"].tolist()
    nonpokemon_acts = extract_activations(nonpokemon_statements, model, tokenizer, device, batch_size=16)

    torch.save({
        "activations": nonpokemon_acts,
        "entities": df_nonpokemon["entity"].tolist(),
        "categories": df_nonpokemon["category"].tolist(),
        "statements": nonpokemon_statements,
    }, os.path.join(ACTS_DIR_6B, "nonpokemon_activations.pt"))

    config = {
        "model_name": model_name,
        "seed": SEED,
        "n_layers": len(train_acts),
        "hidden_dim": train_acts[0].shape[1],
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ACTS_DIR_6B, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Done! Activations saved to:", ACTS_DIR_6B)


if __name__ == "__main__":
    main()
