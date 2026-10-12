"""
core/random_search.py
---------------------
Random Architecture Search baseline for Auto-NAS.
Samples candidate architectures uniformly from the exact same search space
used by the Genetic Algorithm, without evolutionary operators
(no crossover, no mutation, no tournament selection).

Reuses the same candidate evaluation and in-memory fitness caching.
"""

import random
import time
from typing import Optional, Dict, Any, List, Callable
import numpy as np

from core.genetic_algorithm import (
    random_genome,
    canonical_genome_repr,
    FitnessCache,
    genome_to_label,
    _get_rng
)


def run_random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    budget: int = 20,
    target_unique_evaluations: Optional[int] = None,
    epochs: int = 20,
    fitness_cache: Optional[FitnessCache] = None,
    compute_fitness_fn: Optional[Callable] = None,
    on_candidate_evaluated: Optional[Callable] = None,
    rng: Optional[random.Random] = None,
    max_attempts: Optional[int] = None
) -> Dict[str, Any]:
    """
    Execute Random Architecture Search over the Auto-NAS search space.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (never test data)
        y_val: Validation labels (never test data)
        num_classes: Number of classification classes
        budget: Maximum candidate evaluation attempts (used if target_unique_evaluations is None)
        target_unique_evaluations: If specified, search continues until this many unique
                                   architectures have been evaluated (or max_attempts reached).
        epochs: Epochs per candidate model during search
        fitness_cache: Optional FitnessCache instance (created if None)
        compute_fitness_fn: Optional callable for candidate fitness evaluation
        on_candidate_evaluated: Optional callback(step, genome, label, fitness, params, was_cached, best_score)
        rng: Optional random.Random instance for isolated reproducibility
        max_attempts: Optional safety limit on total attempts when targeting unique evaluations

    Returns:
        dict containing:
            - best_genome: architecture dictionary with highest validation fitness
            - best_fitness: highest validation accuracy achieved
            - total_evaluations: total candidate evaluation attempts
            - unique_evaluations: number of distinct architectures evaluated
            - cache_hits: number of evaluations served from cache
            - trajectory: step-by-step record of evaluations
            - fitness_cache: the FitnessCache instance
    """
    if fitness_cache is None:
        fitness_cache = FitnessCache()

    if compute_fitness_fn is None:
        from core.model_builder import compute_fitness as default_compute_fitness
        compute_fitness_fn = default_compute_fitness

    r = _get_rng(rng)

    if target_unique_evaluations is not None:
        target_unique = max(1, int(target_unique_evaluations))
        limit_attempts = max_attempts if max_attempts is not None else target_unique * 10
    else:
        target_unique = None
        limit_attempts = max(1, int(budget))

    global_best_genome = None
    global_best_score = -np.inf
    trajectory = []
    step = 0

    while step < limit_attempts:
        step += 1
        genome = random_genome(rng=r)
        label = genome_to_label(genome)

        cached_entry = fitness_cache.get(genome)
        if cached_entry is not None:
            fitness, num_params = cached_entry
            was_cached = True
        else:
            fitness, num_params, _ = compute_fitness_fn(
                genome, X_train, y_train, X_val, y_val,
                'classification', num_classes, epochs=epochs
            )
            fitness_cache.set(genome, fitness, num_params)
            was_cached = False

        if fitness > global_best_score:
            global_best_score = fitness
            global_best_genome = genome

        step_record = {
            'step': step,
            'genome': genome,
            'label': label,
            'fitness': fitness,
            'params': num_params,
            'cached': was_cached,
            'best_fitness': global_best_score,
            'unique_count': fitness_cache.size
        }
        trajectory.append(step_record)

        if on_candidate_evaluated:
            on_candidate_evaluated(
                step, genome, label, fitness, num_params, was_cached, global_best_score
            )

        if target_unique is not None and fitness_cache.size >= target_unique:
            break

    return {
        'best_genome': global_best_genome,
        'best_fitness': global_best_score,
        'total_evaluations': step,
        'unique_evaluations': fitness_cache.size,
        'cache_hits': fitness_cache.hits,
        'trajectory': trajectory,
        'fitness_cache': fitness_cache
    }
