# Datasets

This directory contains datasets for the "Pokemon quality" research project.

## Dataset 1: pokemon_true_false.csv

### Overview
- **Source**: Custom-created for this project
- **Size**: 586 rows (300 Pokemon, 286 non-Pokemon)
- **Format**: CSV with columns: statement, label, entity, category
- **Task**: Binary classification — is the entity a Pokemon?

### Structure
```csv
statement,label,entity,category
Pikachu is a Pokemon.,1,Pikachu,pokemon
Dog is a Pokemon.,0,Dog,real_animals
```

### Non-Pokemon Categories
- `real_animals`: 100+ real animal species
- `mythical_creatures`: 33 mythological beings (dragon, unicorn, etc.)
- `digimon`: 26 Digimon characters (critical control group)
- `fictional_characters`: 30 characters from games, movies, comics
- `everyday_objects`: 33 common objects
- `foods`: 18 food items
- `famous_people`: 15 historical figures
- `plants`: 17 plant species
- `places`: 12 geographical features

## Dataset 2: non_pokemon_entities.csv

### Overview
- **Source**: Custom-created for this project
- **Size**: 286 non-Pokemon entities
- **Format**: CSV with columns: entity, category, statement
- **Purpose**: Score all non-Pokemon entities by "Pokemon quality" using the learned direction

## Dataset 3: all_pokemon.csv

### Overview
- **Source**: https://github.com/fanzeyi/pokemon.json
- **Size**: 809 Pokemon (Generations 1-7)
- **Format**: CSV with columns: id, name, type, generation
- **Purpose**: Complete reference list of Pokemon names with metadata

## Dataset 4: pokemon_names.json

### Overview
- **Source**: https://github.com/fanzeyi/pokemon.json
- **Size**: 809 Pokemon entries
- **Format**: JSON with fields: name, id, type, generation
- **Purpose**: Structured Pokemon data for experiment setup

## Download Instructions

All datasets in this directory are small enough to be committed to git. No additional downloads needed.

The raw Pokemon data was downloaded from:
```bash
wget https://raw.githubusercontent.com/fanzeyi/pokemon.json/master/pokedex.json -O datasets/pokemon_raw.json
```

## Notes
- The training dataset (pokemon_true_false.csv) samples 300 of 809 Pokemon randomly (seed=42) to allow held-out evaluation on remaining Pokemon
- Digimon entities are critical controls: they share aesthetic and naming conventions with Pokemon but are NOT Pokemon
- Non-Pokemon categories were chosen to span a semantic gradient from "very Pokemon-like" (mythical creatures, Digimon) to "not at all Pokemon-like" (everyday objects, famous people)
