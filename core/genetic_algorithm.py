"""
genetic_algorithm.py
--------------------
Core Genetic Algorithm logic for Neural Architecture Search.

IMPROVEMENTS in this version:
  - Genome now carries activation function + dropout rate (not just layer sizes)
  - Expanded layer size pool including 1024
  - Tournament selection replaces pure top-k (more diversity)
  - Crossover now mixes activation and dropout too
  - Mutation also mutates activation and dropout rate
  - Max layers increased to 6
"""

import hashlib
import json
import random
import numpy as np

# ── Reproducibility & Caching Tools ───────────────────────────────────────────

def set_seed(seed: int = 42):
    """
    Seed random number generators for Python, NumPy, and TensorFlow.
    Ensures reproducibility across search runs and genetic operations.

    Note:
        Exact numerical reproducibility across different hardware or GPU
        environments can still vary slightly due to non-deterministic
        underlying TensorFlow and CUDA operations.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def canonical_genome_repr(genome: dict) -> tuple:
    """
    Return a canonical, hashable representation of a genome.
    Normalizes layer sizes as integers, float rounding for dropout,
    and lowercase string normalization for activation and optimizer.
    """
    layers = tuple(int(x) for x in genome.get('layers', []))
    activation = str(genome.get('activation', 'relu')).strip().lower()
    dropout = round(float(genome.get('dropout', 0.0)), 4)
    optimizer = str(genome.get('optimizer', 'adam')).strip().lower()
    return (layers, activation, dropout, optimizer)


def hash_genome(genome: dict) -> str:
    """Return a deterministic SHA-256 hex digest for a genome."""
    rep = canonical_genome_repr(genome)
    encoded = json.dumps(rep, sort_keys=True)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


class FitnessCache:
    """
    In-memory fitness cache scoped to an individual NAS search run.
    Avoids retraining identical architectures within the same search run.
    """
    def __init__(self):
        self._cache = {}
        self._hits = 0
        self._misses = 0

    def get(self, genome: dict):
        key = canonical_genome_repr(genome)
        if key in self._cache:
            self._hits += 1
            return self._cache[key]
        return None

    def set(self, genome: dict, fitness: float, num_params: int):
        if fitness is None:
            return
        try:
            fitness_val = float(fitness)
            if np.isnan(fitness_val) or np.isinf(fitness_val):
                return
        except (ValueError, TypeError):
            return

        key = canonical_genome_repr(genome)
        self._cache[key] = (fitness_val, int(num_params))
        self._misses += 1

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def size(self) -> int:
        return len(self._cache)

    def clear(self):
        self._cache.clear()
        self._hits = 0
        self._misses = 0


def calculate_population_diversity(population: list) -> dict:
    """
    Calculate diversity statistics for a population of genomes.

    Returns:
        dict with:
          - unique_count: number of distinct architecture configurations
          - total_count: total population size
          - diversity_ratio: unique_count / total_count (0.0 to 1.0)
    """
    if not population:
        return {'unique_count': 0, 'total_count': 0, 'diversity_ratio': 0.0}
    unique_keys = {canonical_genome_repr(g) for g in population}
    unique_count = len(unique_keys)
    total_count = len(population)
    diversity_ratio = round(unique_count / total_count, 4)
    return {
        'unique_count': unique_count,
        'total_count': total_count,
        'diversity_ratio': diversity_ratio
    }


def _get_rng(rng=None):
    return rng if rng is not None else random


# ── Search Space ──────────────────────────────────────────────────────────────

# Layer neuron count options
LAYER_SIZE_OPTIONS = [16, 32, 64, 128, 256, 512, 1024]

# Activation function options — GA will evolve the best one
ACTIVATION_OPTIONS = ['relu', 'tanh', 'elu', 'selu']

# Dropout rate options — GA will evolve the best one
# Removed 0.4 and 0.5: high dropout cripples shallow networks and hurts
# fitness evaluations, causing GA to wrongly discard good architectures.
DROPOUT_OPTIONS = [0.0, 0.1, 0.2, 0.3]

# Optimizer options — GA also evolves the optimizer
OPTIMIZER_OPTIONS = ['adam', 'rmsprop', 'adamw']

# Architecture depth limits
MIN_LAYERS = 1
MAX_LAYERS = 6


# ── Genome Structure ──────────────────────────────────────────────────────────
# A genome is a dict:
# {
#   'layers':     [128, 64, 32],   ← list of hidden layer sizes
#   'activation': 'relu',          ← activation function for all hidden layers
#   'dropout':    0.2,             ← dropout rate after each hidden layer
#   'optimizer':  'adam'           ← evolved optimizer
# }


def random_genome(rng=None) -> dict:
    """
    Create one random genome — a full neural network blueprint.

    Returns:
        dict with keys: layers, activation, dropout, optimizer
    """
    r = _get_rng(rng)
    num_layers = r.randint(MIN_LAYERS, MAX_LAYERS)
    return {
        'layers':     [r.choice(LAYER_SIZE_OPTIONS) for _ in range(num_layers)],
        'activation': r.choice(ACTIVATION_OPTIONS),
        'dropout':    r.choice(DROPOUT_OPTIONS),
        'optimizer':  r.choice(OPTIMIZER_OPTIONS)
    }


def init_population(pop_size: int, rng=None) -> list:
    """
    Initialize a population of random genomes.

    Args:
        pop_size: How many individuals in generation 1
        rng: Optional random.Random instance for isolated reproducibility
    Returns:
        List of genome dicts
    """
    return [random_genome(rng=rng) for _ in range(pop_size)]


def tournament_selection(scored_population: list, top_k: int, tournament_size: int = 3, rng=None) -> list:
    """
    Tournament selection — more diverse than pure top-k.

    How it works:
      Repeat top_k times:
        - Randomly pick tournament_size candidates from the population
        - The best one among them wins and is selected
    
    This gives weaker individuals a small chance of being selected,
    which keeps diversity high and prevents premature convergence.

    Args:
        scored_population: List of (genome, fitness_score) tuples
        top_k: How many survivors to select
        tournament_size: How many compete in each mini-tournament
        rng: Optional random.Random instance
    Returns:
        List of selected genomes (without scores)
    """
    r = _get_rng(rng)
    selected = []
    for _ in range(top_k):
        tournament = r.sample(
            scored_population,
            min(tournament_size, len(scored_population))
        )
        winner = max(tournament, key=lambda x: x[1])
        selected.append(winner[0])
    return selected


def crossover(parent_a: dict, parent_b: dict, rng=None) -> dict:
    """
    Combine two parent genomes to produce a child genome.

    Layer crossover:  randomly pick each layer from either parent
    Activation:       randomly pick from either parent
    Dropout:          randomly pick from either parent

    Args:
        parent_a: First parent genome dict
        parent_b: Second parent genome dict
        rng: Optional random.Random instance
    Returns:
        Child genome dict
    """
    r = _get_rng(rng)
    layers_a = parent_a['layers']
    layers_b = parent_b['layers']

    child_length = r.choice([len(layers_a), len(layers_b)])
    child_layers = []

    for i in range(child_length):
        options = []
        if i < len(layers_a):
            options.append(layers_a[i])
        if i < len(layers_b):
            options.append(layers_b[i])
        child_layers.append(r.choice(options))

    child_activation = r.choice([parent_a['activation'], parent_b['activation']])
    child_dropout    = r.choice([parent_a['dropout'],    parent_b['dropout']])
    child_optimizer  = r.choice([
        parent_a.get('optimizer', 'adam'),
        parent_b.get('optimizer', 'adam')
    ])

    return {
        'layers':     child_layers if child_layers else [r.choice(LAYER_SIZE_OPTIONS)],
        'activation': child_activation,
        'dropout':    child_dropout,
        'optimizer':  child_optimizer
    }


def mutate(genome: dict, mutation_rate: float = 0.3, rng=None) -> dict:
    """
    Apply random mutations to a genome.

    Possible mutations:
      1. Change a layer size
      2. Add a new layer
      3. Remove a layer
      4. Change the activation function
      5. Change the dropout rate
      6. Change the optimizer

    Args:
        genome: The genome dict to mutate
        mutation_rate: Probability that any mutation happens
        rng: Optional random.Random instance
    Returns:
        Mutated genome dict (original is not modified)
    """
    r = _get_rng(rng)
    genome = {
        'layers':     genome['layers'].copy(),
        'activation': genome['activation'],
        'dropout':    genome['dropout'],
        'optimizer':  genome.get('optimizer', 'adam')
    }

    if r.random() < mutation_rate:
        mutation_type = r.choice([
            'change_layer', 'add_layer', 'remove_layer',
            'change_activation', 'change_dropout', 'change_optimizer'
        ])

        if mutation_type == 'change_layer' and genome['layers']:
            idx = r.randint(0, len(genome['layers']) - 1)
            genome['layers'][idx] = r.choice(LAYER_SIZE_OPTIONS)

        elif mutation_type == 'add_layer' and len(genome['layers']) < MAX_LAYERS:
            idx = r.randint(0, len(genome['layers']))
            genome['layers'].insert(idx, r.choice(LAYER_SIZE_OPTIONS))

        elif mutation_type == 'remove_layer' and len(genome['layers']) > MIN_LAYERS:
            idx = r.randint(0, len(genome['layers']) - 1)
            genome['layers'].pop(idx)

        elif mutation_type == 'change_activation':
            genome['activation'] = r.choice(ACTIVATION_OPTIONS)

        elif mutation_type == 'change_dropout':
            genome['dropout'] = r.choice(DROPOUT_OPTIONS)

        elif mutation_type == 'change_optimizer':
            genome['optimizer'] = r.choice(OPTIMIZER_OPTIONS)

    return genome


def create_next_generation(
    scored_population: list,
    pop_size: int,
    top_k: int = 5,
    mutation_rate: float = 0.3,
    tournament_size: int = 3,
    rng=None
) -> list:
    """
    Full evolution pipeline for one generation:
    Tournament Selection → Elitism → Crossover → Mutation

    Args:
        scored_population: List of (genome, fitness_score) tuples
        pop_size: Size of the next generation
        top_k: How many survivors (parents)
        mutation_rate: Probability of mutation
        tournament_size: Candidates per tournament round
        rng: Optional random.Random instance
    Returns:
        New population of genome dicts
    """
    r = _get_rng(rng)
    elite = tournament_selection(scored_population, top_k, tournament_size, rng=rng)

    best_genome = max(scored_population, key=lambda x: x[1])[0]
    new_population = [best_genome]

    for g in elite:
        if len(new_population) < pop_size:
            new_population.append(g)

    while len(new_population) < pop_size:
        parent_a = r.choice(elite)
        parent_b = r.choice(elite)
        child    = crossover(parent_a, parent_b, rng=rng)
        child    = mutate(child, mutation_rate, rng=rng)
        new_population.append(child)

    return new_population


def genome_to_label(genome: dict) -> str:
    """
    Convert a genome dict to a human-readable string for display.

    Example: "layers=[128, 64] | relu | drop=0.2 | adam"
    """
    opt = genome.get('optimizer', 'adam')
    return f"layers={genome['layers']} | {genome['activation']} | drop={genome['dropout']} | {opt}"
