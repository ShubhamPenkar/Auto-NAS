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
    learning_rate = round(float(genome.get('learning_rate', DEFAULT_LEARNING_RATE)), 8)
    l2 = round(float(genome.get('l2', DEFAULT_L2)), 8)
    return (layers, activation, dropout, optimizer, learning_rate, l2)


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
        self._genomes = {}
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
        self._genomes[key] = genome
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

    def __contains__(self, genome: dict) -> bool:
        """Whether a genome was already evaluated (does not count as a cache hit)."""
        return canonical_genome_repr(genome) in self._cache

    def top_genomes(self, n: int) -> list:
        """The n best distinct genomes evaluated so far, best first."""
        ranked = sorted(self._cache, key=lambda k: self._cache[k][0], reverse=True)
        return [self._genomes[k] for k in ranked[:n]]

    def clear(self):
        self._cache.clear()
        self._genomes.clear()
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

# Training settings. Genomes without these keys use the defaults.
LEARNING_RATE_OPTIONS = [0.0003, 0.001, 0.003]
DEFAULT_LEARNING_RATE = 0.001
L2_OPTIONS = [1e-5, 1e-4, 1e-3]
DEFAULT_L2 = 1e-4

# Architecture depth limits
MIN_LAYERS = 1
MAX_LAYERS = 6


# ── Genome Structure ──────────────────────────────────────────────────────────
# A genome is a dict:
# {
#   'layers':     [128, 64, 32],   ← list of hidden layer sizes
#   'activation': 'relu',          ← activation function for all hidden layers
#   'dropout':    0.2,             ← dropout rate after each hidden layer
#   'optimizer':  'adam',          ← evolved optimizer
#   'learning_rate': 0.001,        ← evolved learning rate
#   'l2':         0.0001           ← evolved L2 weight penalty
# }


def random_genome(rng=None) -> dict:
    """
    Create one random genome — a full neural network blueprint.

    Returns:
        dict with keys: layers, activation, dropout, optimizer, learning_rate, l2
    """
    r = _get_rng(rng)
    num_layers = r.randint(MIN_LAYERS, MAX_LAYERS)
    return {
        'layers':     [r.choice(LAYER_SIZE_OPTIONS) for _ in range(num_layers)],
        'activation': r.choice(ACTIVATION_OPTIONS),
        'dropout':    r.choice(DROPOUT_OPTIONS),
        'optimizer':  r.choice(OPTIMIZER_OPTIONS),
        'learning_rate': r.choice(LEARNING_RATE_OPTIONS),
        'l2':         r.choice(L2_OPTIONS)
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
        'optimizer':  child_optimizer,
        'learning_rate': r.choice([
            parent_a.get('learning_rate', DEFAULT_LEARNING_RATE),
            parent_b.get('learning_rate', DEFAULT_LEARNING_RATE)
        ]),
        'l2': r.choice([parent_a.get('l2', DEFAULT_L2), parent_b.get('l2', DEFAULT_L2)])
    }


def _different(options: list, current, r):
    """Pick any option except the current value."""
    return r.choice([o for o in options if o != current])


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
      7. Change the learning rate
      8. Change the L2 penalty

    A triggered mutation always changes the genome.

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
        'optimizer':  genome.get('optimizer', 'adam'),
        'learning_rate': genome.get('learning_rate', DEFAULT_LEARNING_RATE),
        'l2':         genome.get('l2', DEFAULT_L2)
    }

    if r.random() < mutation_rate:
        # Only offer mutations that are possible for this genome
        mutation_types = ['change_layer', 'change_activation', 'change_dropout',
                          'change_optimizer', 'change_learning_rate', 'change_l2']
        if len(genome['layers']) < MAX_LAYERS:
            mutation_types.append('add_layer')
        if len(genome['layers']) > MIN_LAYERS:
            mutation_types.append('remove_layer')
        mutation_type = r.choice(mutation_types)

        if mutation_type == 'change_layer':
            idx = r.randint(0, len(genome['layers']) - 1)
            genome['layers'][idx] = _different(LAYER_SIZE_OPTIONS, genome['layers'][idx], r)

        elif mutation_type == 'add_layer':
            idx = r.randint(0, len(genome['layers']))
            genome['layers'].insert(idx, r.choice(LAYER_SIZE_OPTIONS))

        elif mutation_type == 'remove_layer':
            idx = r.randint(0, len(genome['layers']) - 1)
            genome['layers'].pop(idx)

        elif mutation_type == 'change_activation':
            genome['activation'] = _different(ACTIVATION_OPTIONS, genome['activation'], r)

        elif mutation_type == 'change_dropout':
            genome['dropout'] = _different(DROPOUT_OPTIONS, genome['dropout'], r)

        elif mutation_type == 'change_optimizer':
            genome['optimizer'] = _different(OPTIMIZER_OPTIONS, genome['optimizer'], r)

        elif mutation_type == 'change_learning_rate':
            genome['learning_rate'] = _different(LEARNING_RATE_OPTIONS, genome['learning_rate'], r)

        elif mutation_type == 'change_l2':
            genome['l2'] = _different(L2_OPTIONS, genome['l2'], r)

    return genome


def create_next_generation(
    scored_population: list,
    pop_size: int,
    top_k: int = 5,
    mutation_rate: float = 0.3,
    tournament_size: int = 3,
    rng=None,
    already_evaluated=()
) -> list:
    """
    Full evolution pipeline for one generation:
    Tournament Selection (mating pool) → Elitism (preserve best) → Crossover → Mutation

    Args:
        scored_population: List of (genome, fitness_score) tuples
        pop_size: Size of the next generation
        top_k: How many candidate parents to select into the mating pool
        mutation_rate: Probability of mutation
        tournament_size: Candidates per tournament round
        rng: Optional random.Random instance
        already_evaluated: Container of genomes (e.g. a FitnessCache). Offspring found in it,
                           or repeated within the new generation, are mutated until new, so
                           the budget goes on untried architectures.
    Returns:
        New population of genome dicts
    """
    r = _get_rng(rng)
    # Select mating pool of parents via tournament selection
    parents = tournament_selection(scored_population, top_k, tournament_size, rng=rng)

    # Elitism: retain the single best individual to ensure monotonic best-fitness tracking
    best_genome = max(scored_population, key=lambda x: x[1])[0]
    new_population = [best_genome]
    new_keys = {canonical_genome_repr(best_genome)}

    # Generate offspring via crossover and mutation until population size is reached
    while len(new_population) < pop_size:
        parent_a = r.choice(parents)
        parent_b = r.choice(parents)
        child    = crossover(parent_a, parent_b, rng=rng)
        child    = mutate(child, mutation_rate, rng=rng)
        for _ in range(50):
            if canonical_genome_repr(child) not in new_keys and child not in already_evaluated:
                break
            child = mutate(child, 1.0, rng=rng)
        new_keys.add(canonical_genome_repr(child))
        new_population.append(child)

    return new_population


def genome_to_label(genome: dict) -> str:
    """
    Convert a genome dict to a human-readable string for display.

    Example: "layers=[128, 64] | relu | drop=0.2 | adam | lr=0.001 | l2=0.0001"
    """
    opt = genome.get('optimizer', 'adam')
    label = f"layers={genome['layers']} | {genome['activation']} | drop={genome['dropout']} | {opt}"
    if 'learning_rate' in genome:
        label += f" | lr={genome['learning_rate']}"
    if 'l2' in genome:
        label += f" | l2={genome['l2']}"
    return label


def run_ga_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    pop_size: int = 10,
    generations: int = 5,
    top_k: int = 4,
    mutation_rate: float = 0.25,
    epochs: int = 20,
    fitness_cache: FitnessCache = None,
    compute_fitness_fn = None,
    on_genome_evaluated = None,
    on_generation_completed = None,
    rng = None
) -> dict:
    """
    Execute the Genetic Algorithm search loop across multiple generations.

    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        num_classes: Number of classification classes
        pop_size: Number of candidate genomes per generation
        generations: Number of evolutionary generations to run
        top_k: Number of parent survivors selected in tournament selection
        mutation_rate: Mutation probability for offspring
        epochs: Epochs per candidate model evaluation during search
        fitness_cache: Optional FitnessCache instance (created if None)
        compute_fitness_fn: Optional callable (genome, X_train, y_train, X_val, y_val,
                            problem_type, num_classes, epochs) -> (fitness, num_params, history)
        on_genome_evaluated: Optional callback(gen, idx, total, genome, label, fitness, num_params, was_cached)
        on_generation_completed: Optional callback(gen, gen_results, gen_stat, unique_stats,
                                                   gen_cache_hits, best_score, best_genome)
        rng: Optional random.Random instance for isolated reproducibility

    Returns:
        dict with:
            - best_genome: best genome dictionary found
            - best_fitness: highest fitness score achieved
            - generation_stats: list of generation metrics dicts
            - fitness_cache: the FitnessCache instance
            - final_population: last generation's population
            - last_generation_results: ranked list of the last generation's scored genomes
    """
    if fitness_cache is None:
        fitness_cache = FitnessCache()

    if compute_fitness_fn is None:
        from core.model_builder import compute_fitness as default_compute_fitness
        compute_fitness_fn = default_compute_fitness

    population = init_population(pop_size, rng=rng)
    generation_stats = []
    global_best_genome = None
    global_best_score = -np.inf
    last_gen_results = []

    for gen in range(1, generations + 1):
        scored_population = []
        gen_results = []
        unique_stats = calculate_population_diversity(population)
        gen_cache_hits = 0

        for idx, genome in enumerate(population):
            label = genome_to_label(genome)
            cached_entry = fitness_cache.get(genome)
            if cached_entry is not None:
                fitness, num_params = cached_entry
                was_cached = True
                gen_cache_hits += 1
            else:
                fitness, num_params, _ = compute_fitness_fn(
                    genome, X_train, y_train, X_val, y_val,
                    'classification', num_classes, epochs=epochs
                )
                fitness_cache.set(genome, fitness, num_params)
                was_cached = False

            scored_population.append((genome, fitness))
            gen_results.append({
                'genome':  genome,
                'label':   label,
                'fitness': fitness,
                'params':  num_params,
                'cached':  was_cached
            })

            if fitness > global_best_score:
                global_best_score  = fitness
                global_best_genome = genome

            if on_genome_evaluated:
                on_genome_evaluated(
                    gen, idx, len(population), genome, label, fitness, num_params, was_cached
                )

        gen_results.sort(key=lambda x: x['fitness'], reverse=True)
        best_g = gen_results[0]['fitness']
        avg_g  = round(float(np.mean([r['fitness'] for r in gen_results])), 5)

        gen_stat = {
            'generation':       gen,
            'best_fitness':     best_g,
            'avg_fitness':      avg_g,
            'unique_genomes':   unique_stats['unique_count'],
            'diversity_ratio':  unique_stats['diversity_ratio'],
            'cache_hits':       gen_cache_hits,
            'total_cache_hits': fitness_cache.hits
        }
        generation_stats.append(gen_stat)
        last_gen_results = gen_results

        if on_generation_completed:
            on_generation_completed(
                gen, gen_results, gen_stat, unique_stats, gen_cache_hits,
                global_best_score, global_best_genome, generation_stats
            )

        if gen < generations:
            population = create_next_generation(
                scored_population, pop_size, top_k, mutation_rate, rng=rng,
                already_evaluated=fitness_cache
            )

    return {
        'best_genome': global_best_genome,
        'best_fitness': global_best_score,
        'generation_stats': generation_stats,
        'fitness_cache': fitness_cache,
        'final_population': population,
        'last_generation_results': last_gen_results
    }
