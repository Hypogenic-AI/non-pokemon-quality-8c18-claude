"""
Causal validation with Pythia-6.9B: test whether adding the Pokemon direction
changes model completions to be more Pokemon-related.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = "/workspaces/non-pokemon-quality-8c18-claude"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ACTS_DIR = os.path.join(RESULTS_DIR, "activations_6.9b")


def get_pokemon_direction(train_data, layer, train_idx):
    acts = train_data["activations"][layer][train_idx]
    labels = train_data["labels"][train_idx]
    pos_mean = acts[labels == 1].mean(dim=0)
    neg_mean = acts[labels == 0].mean(dim=0)
    direction = pos_mean - neg_mean
    return direction / direction.norm()


def generate_with_intervention(model, tokenizer, prompt, direction, layer, alpha, device="cuda:1", max_new_tokens=40):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    def make_hook(direction_vec, alpha_val):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
                hidden = hidden + alpha_val * direction_vec.to(hidden.device).to(hidden.dtype)
                return (hidden,) + tuple(output[1:])
            elif isinstance(output, torch.Tensor):
                return output + alpha_val * direction_vec.to(output.device).to(output.dtype)
            else:
                return output
        return hook_fn

    target_layer = model.gpt_neox.layers[layer]
    hook = target_layer.register_forward_hook(make_hook(direction, alpha))

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        )
    hook.remove()
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def main():
    device = "cuda:1"
    model_name = "EleutherAI/pythia-6.9b"

    # Load probe results
    with open(os.path.join(RESULTS_DIR, "model_comparison.json")) as f:
        comparison = json.load(f)
    best_layer = comparison["pythia_6.9b"]["best_layer"]
    print(f"Using best layer: {best_layer}")

    # Load activations to compute direction
    train_data = torch.load(os.path.join(ACTS_DIR, "train_activations.pt"), weights_only=False)
    indices = np.arange(len(train_data["labels"]))
    train_idx, _ = train_test_split(indices, test_size=0.2, random_state=SEED,
                                     stratify=train_data["labels"].numpy())
    direction = get_pokemon_direction(train_data, best_layer, train_idx)

    # Load model
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map=device)
    model.eval()

    # Test prompts
    test_cases = [
        # High Pokemon-quality non-Pokemon
        ("Seahorse", "Seahorse is a"),
        ("Dragon", "Dragon is a"),
        ("Salamander", "Salamander is a"),
        ("Chameleon", "Chameleon is a"),
        ("Phoenix", "Phoenix is a"),
        ("Unicorn", "Unicorn is a"),
        # Digimon
        ("Agumon", "Agumon is a"),
        ("Gabumon", "Gabumon is a"),
        # Low Pokemon-quality
        ("Table", "Table is a"),
        ("Pizza", "Pizza is a"),
        ("Einstein", "Einstein is a"),
        # Actual Pokemon
        ("Pikachu", "Pikachu is a"),
        ("Charizard", "Charizard is a"),
        ("Bulbasaur", "Bulbasaur is a"),
    ]

    alphas = [0, 10, 30, 60]
    results = []

    print("\n=== Causal Validation Experiments (Pythia-6.9B) ===\n")
    for entity, prompt in test_cases:
        for alpha in alphas:
            if alpha == 0:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=40, do_sample=False)
                generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                generated = generate_with_intervention(model, tokenizer, prompt, direction, best_layer, alpha, device)

            results.append({
                "entity": entity, "prompt": prompt,
                "alpha": alpha, "generated": generated.strip(),
            })
            if alpha in [0, 30]:
                gen_short = generated.strip()[:120]
                print(f"  [{entity:12s}] alpha={alpha:3d}: {gen_short}")
        print()

    # Analyze Pokemon-ness of completions
    pokemon_keywords = [
        "pokemon", "pokémon", "type", "evolve", "evolution",
        "trainer", "battle", "gym", "pokedex", "pokédex",
        "fire type", "water type", "grass type", "electric type",
        "psychic type", "ghost type", "dragon type",
        "level", "move", "ability", "hp", "attack", "defense",
    ]

    for r in results:
        text = r["generated"].lower()
        r["pokemon_keyword_count"] = sum(1 for kw in pokemon_keywords if kw in text)
        r["contains_pokemon"] = "pokemon" in text or "pokémon" in text

    print("\n=== Summary ===")
    for alpha in alphas:
        subset = [r for r in results if r["alpha"] == alpha]
        avg_kw = np.mean([r["pokemon_keyword_count"] for r in subset])
        pct = np.mean([r["contains_pokemon"] for r in subset]) * 100
        print(f"Alpha={alpha:3d}: avg_pokemon_keywords={avg_kw:.2f}, pct_mentioning_pokemon={pct:.0f}%")

    # Save
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, "causal_validation_6.9b.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "causal_results_6.9b.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nDone!")


if __name__ == "__main__":
    main()
