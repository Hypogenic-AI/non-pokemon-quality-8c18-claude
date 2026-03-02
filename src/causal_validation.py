"""
Causal validation: test whether adding the 'Pokemon direction' to non-Pokemon
entity representations causes the model to generate Pokemon-consistent completions.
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
ACTS_DIR = os.path.join(RESULTS_DIR, "activations")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def get_pokemon_direction(train_data, layer, train_idx):
    """Compute the Pokemon direction at a given layer."""
    acts = train_data["activations"][layer][train_idx]
    labels = train_data["labels"][train_idx]
    pos_mean = acts[labels == 1].mean(dim=0)
    neg_mean = acts[labels == 0].mean(dim=0)
    direction = pos_mean - neg_mean
    return direction


def generate_with_intervention(model, tokenizer, prompt, direction, layer, alpha, device="cuda:0", max_new_tokens=30):
    """Generate text with the Pokemon direction added at a specific layer.

    Uses a forward hook to add alpha * direction to the residual stream at the specified layer.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Hook to add direction
    hook_handles = []

    def make_hook(direction_vec, alpha_val):
        def hook_fn(module, input, output):
            # Handle different output formats
            if isinstance(output, tuple):
                hidden = output[0]
                hidden = hidden + alpha_val * direction_vec.to(hidden.device).to(hidden.dtype)
                return (hidden,) + tuple(output[1:])
            elif isinstance(output, torch.Tensor):
                return output + alpha_val * direction_vec.to(output.device).to(output.dtype)
            else:
                # BaseModelOutput or similar - modify hidden_states in place
                hidden = output[0] if hasattr(output, '__getitem__') else output.last_hidden_state
                hidden = hidden + alpha_val * direction_vec.to(hidden.device).to(hidden.dtype)
                if hasattr(output, 'last_hidden_state'):
                    output.last_hidden_state = hidden
                return output
        return hook_fn

    # Get the layer module
    # For GPT-NeoX (Pythia) models: model.gpt_neox.layers[layer]
    if hasattr(model, 'gpt_neox'):
        target_layer = model.gpt_neox.layers[layer]
    elif hasattr(model, 'transformer'):
        target_layer = model.transformer.h[layer]
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        target_layer = model.model.layers[layer]
    else:
        raise ValueError("Unknown model architecture")

    hook = target_layer.register_forward_hook(make_hook(direction, alpha))
    hook_handles.append(hook)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy for reproducibility
            temperature=1.0,
        )

    # Remove hooks
    for h in hook_handles:
        h.remove()

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def run_causal_experiment(model, tokenizer, direction, layer, device="cuda:0"):
    """Run causal validation experiments.

    Tests:
    1. Pokemon completion: "Pikachu is a type of" -> should say Pokemon-related things
    2. Non-Pokemon with direction added: "Cat is a type of" + Pokemon direction -> does it shift?
    3. Direct statements: "[Entity] is a" with and without direction
    """
    results = []

    # Test entities and prompts
    test_prompts = [
        # Non-Pokemon entities that scored high
        ("Seahorse", "Seahorse is a"),
        ("Dragon", "Dragon is a"),
        ("Salamander", "Salamander is a"),
        ("Fox", "Fox is a"),
        ("Chameleon", "Chameleon is a"),
        ("Turtle", "Turtle is a"),
        ("Phoenix", "Phoenix is a"),
        ("Unicorn", "Unicorn is a"),
        ("Griffin", "Griffin is a"),
        # Digimon (interesting control)
        ("Agumon", "Agumon is a"),
        ("Gabumon", "Gabumon is a"),
        # Low-scoring entities
        ("Table", "Table is a"),
        ("Computer", "Computer is a"),
        ("Einstein", "Einstein is a"),
        ("Pizza", "Pizza is a"),
        # Pokemon (should already talk Pokemon)
        ("Pikachu", "Pikachu is a"),
        ("Charizard", "Charizard is a"),
    ]

    # Vary the strength of intervention
    alphas = [0, 5, 15, 30]

    for entity, prompt in test_prompts:
        for alpha in alphas:
            if alpha == 0:
                # No intervention - just normal generation
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
                generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                generated = generate_with_intervention(
                    model, tokenizer, prompt, direction, layer, alpha, device
                )

            results.append({
                "entity": entity,
                "prompt": prompt,
                "alpha": alpha,
                "generated": generated.strip(),
            })
            if alpha in [0, 15]:
                print(f"  [{entity:12s}] alpha={alpha:3d}: {generated.strip()[:100]}")

    return results


def analyze_causal_results(results):
    """Analyze how Pokemon-related the generated text is."""
    pokemon_keywords = [
        "pokemon", "pokémon", "pok\u00e9mon", "type", "evolve", "evolution",
        "trainer", "battle", "gym", "pokedex", "pokédex",
        "fire", "water", "grass", "electric", "psychic", "ghost", "dragon",
        "normal", "fighting", "flying", "poison", "ground", "rock", "bug",
        "steel", "ice", "dark", "fairy",  # Pokemon types
        "hp", "attack", "defense", "speed",  # Pokemon stats
        "level", "move", "ability",
    ]

    for r in results:
        text = r["generated"].lower()
        keyword_count = sum(1 for kw in pokemon_keywords if kw in text)
        r["pokemon_keyword_count"] = keyword_count
        r["contains_pokemon"] = "pokemon" in text or "pokémon" in text

    return results


def main():
    device = "cuda:0"
    model_name = "EleutherAI/pythia-1.4b"

    # Load probe results to get best layer
    with open(os.path.join(RESULTS_DIR, "probe_results.json")) as f:
        probe_results = json.load(f)
    best_layer = probe_results["best_layer"]
    print(f"Using best layer: {best_layer}")

    # Load activations to compute direction
    train_data = torch.load(os.path.join(ACTS_DIR, "train_activations.pt"), weights_only=False)
    indices = np.arange(len(train_data["labels"]))
    train_idx, _ = train_test_split(indices, test_size=0.2, random_state=SEED,
                                     stratify=train_data["labels"].numpy())
    direction = get_pokemon_direction(train_data, best_layer, train_idx)
    # Normalize
    direction = direction / direction.norm()
    print(f"Pokemon direction computed. Norm before normalize: {direction.norm():.4f}")

    # Load model
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map=device
    )
    model.eval()

    # Run experiments
    print("\n=== Causal Validation Experiments ===")
    print("Adding Pokemon direction to residual stream during generation\n")
    results = run_causal_experiment(model, tokenizer, direction, best_layer, device)
    results = analyze_causal_results(results)

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, "causal_validation_results.csv"), index=False)

    # Summary analysis
    print("\n=== Causal Validation Summary ===")
    for alpha in [0, 5, 15, 30]:
        subset = [r for r in results if r["alpha"] == alpha]
        avg_kw = np.mean([r["pokemon_keyword_count"] for r in subset])
        pct_pokemon = np.mean([r["contains_pokemon"] for r in subset]) * 100
        print(f"Alpha={alpha:3d}: avg_pokemon_keywords={avg_kw:.2f}, pct_mentioning_pokemon={pct_pokemon:.0f}%")

    with open(os.path.join(RESULTS_DIR, "causal_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nCausal validation complete!")


if __name__ == "__main__":
    main()
