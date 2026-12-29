"""
tests/test_ga_stability.py
--------------------------
Tests for Auto-NAS Phase 2:
1. Reproducible random seeds (Python, NumPy, TensorFlow, isolated RNGs).
2. Stable canonical genome representation and hashing for equivalent configurations.
3. Fitness caching and duplicate-evaluation avoidance.
4. Cache isolation between independent search runs.
5. Correct diversity and fitness statistics.
6. Compatibility with existing Phase 1 preprocessing and evaluation.
"""

import os
import sys
import random
from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.genetic_algorithm import (
    set_seed,
    canonical_genome_repr,
    hash_genome,
    FitnessCache,
    calculate_population_diversity,
    random_genome,
    init_population,
    crossover,
    mutate,
    create_next_generation,
    tournament_selection
)
from utils.preprocessor import preprocess


# ─────────────────────────────────────────────────────────────────────────────
# 1. RANDOM SEED REPRODUCIBILITY TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_set_seed_produces_identical_initial_population():
    """Verify that calling set_seed produces identical populations across repeated runs."""
    set_seed(42)
    pop1 = init_population(15)

    set_seed(42)
    pop2 = init_population(15)

    assert pop1 == pop2

    # Different seed should yield different population
    set_seed(999)
    pop3 = init_population(15)
    assert pop1 != pop3


def test_isolated_rng_reproducibility():
    """Verify that providing an isolated random.Random instance produces deterministic outputs."""
    rng1 = random.Random(12345)
    rng2 = random.Random(12345)

    g1 = random_genome(rng=rng1)
    g2 = random_genome(rng=rng2)

    assert g1 == g2


def test_crossover_and_mutation_deterministic_with_rng():
    """Verify crossover and mutation reproduce identically when using controlled RNG."""
    parent_a = {'layers': [128, 64], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}
    parent_b = {'layers': [256, 32, 16], 'activation': 'tanh', 'dropout': 0.2, 'optimizer': 'rmsprop'}

    rng1 = random.Random(42)
    child1 = crossover(parent_a, parent_b, rng=rng1)
    mutated1 = mutate(child1, mutation_rate=0.5, rng=rng1)

    rng2 = random.Random(42)
    child2 = crossover(parent_a, parent_b, rng=rng2)
    mutated2 = mutate(child2, mutation_rate=0.5, rng=rng2)

    assert child1 == child2
    assert mutated1 == mutated2


# ─────────────────────────────────────────────────────────────────────────────
# 2. CANONICAL GENOME REPRESENTATION AND HASHING TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_canonical_repr_and_hash_invariance_to_key_order():
    """Verify that dictionary key insertion order does not alter canonical repr or hash."""
    g1 = {'layers': [128, 64], 'activation': 'relu', 'dropout': 0.2, 'optimizer': 'adam'}
    g2 = {'optimizer': 'adam', 'dropout': 0.2, 'layers': [128, 64], 'activation': 'relu'}

    assert canonical_genome_repr(g1) == canonical_genome_repr(g2)
    assert hash_genome(g1) == hash_genome(g2)


def test_canonical_repr_normalizes_casing_and_types():
    """Verify that string casing, layer tuples vs lists, and float precision normalize cleanly."""
    g1 = {'layers': [64, 32], 'activation': 'relu', 'dropout': 0.2, 'optimizer': 'adam'}
    g2 = {'layers': (64, 32), 'activation': 'RELU  ', 'dropout': 0.20000001, 'optimizer': '  Adam'}

    assert canonical_genome_repr(g1) == canonical_genome_repr(g2)
    assert hash_genome(g1) == hash_genome(g2)


def test_distinct_genomes_produce_different_hashes():
    """Verify that different architectures produce distinct canonical representations and hashes."""
    g1 = {'layers': [128, 64], 'activation': 'relu', 'dropout': 0.2, 'optimizer': 'adam'}
    g2 = {'layers': [128, 32], 'activation': 'relu', 'dropout': 0.2, 'optimizer': 'adam'}
    g3 = {'layers': [128, 64], 'activation': 'tanh', 'dropout': 0.2, 'optimizer': 'adam'}
    g4 = {'layers': [128, 64], 'activation': 'relu', 'dropout': 0.3, 'optimizer': 'adam'}

    hashes = {hash_genome(g1), hash_genome(g2), hash_genome(g3), hash_genome(g4)}
    assert len(hashes) == 4


# ─────────────────────────────────────────────────────────────────────────────
# 3. FITNESS CACHE TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_fitness_cache_records_and_retrieves():
    """Verify basic get/set, cache hit tracking, and size reporting in FitnessCache."""
    cache = FitnessCache()
    genome = {'layers': [64, 32], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}

    assert cache.get(genome) is None
    assert cache.hits == 0

    cache.set(genome, 0.8875, 5400)
    assert cache.size == 1
    assert cache.misses == 1

    result = cache.get(genome)
    assert result == (0.8875, 5400)
    assert cache.hits == 1

    # Equivalent genome with different key order hits cache
    equiv_genome = {'dropout': 0.1, 'layers': (64, 32), 'optimizer': 'adam', 'activation': 'relu'}
    result2 = cache.get(equiv_genome)
    assert result2 == (0.8875, 5400)
    assert cache.hits == 2


def test_fitness_cache_rejects_invalid_evaluations():
    """Verify FitnessCache ignores None, NaN, and Inf fitness values."""
    cache = FitnessCache()
    genome = {'layers': [32], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adam'}

    cache.set(genome, None, 100)
    assert cache.get(genome) is None
    assert cache.size == 0

    cache.set(genome, float('nan'), 100)
    assert cache.get(genome) is None
    assert cache.size == 0

    cache.set(genome, float('inf'), 100)
    assert cache.get(genome) is None
    assert cache.size == 0


def test_fitness_cache_isolation_between_runs():
    """Verify two independent FitnessCache instances do not leak cached entries."""
    cache_run1 = FitnessCache()
    cache_run2 = FitnessCache()

    genome = {'layers': [128], 'activation': 'elu', 'dropout': 0.2, 'optimizer': 'adamw'}
    cache_run1.set(genome, 0.91, 1024)

    assert cache_run1.get(genome) == (0.91, 1024)
    assert cache_run2.get(genome) is None
    assert cache_run2.hits == 0
    assert cache_run2.size == 0


def test_duplicate_evaluation_avoidance_with_mock():
    """Verify that multiple identical genomes only trigger model training once."""
    cache = FitnessCache()
    mock_evaluator = MagicMock(return_value=(0.85, 2048))

    # Population with 6 items, but only 2 unique architectures (3 copies each)
    g_a = {'layers': [64], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}
    g_b = {'layers': [128], 'activation': 'tanh', 'dropout': 0.2, 'optimizer': 'rmsprop'}
    population = [g_a, g_a.copy(), g_a.copy(), g_b, g_b.copy(), g_b.copy()]

    evaluated_results = []
    for g in population:
        cached = cache.get(g)
        if cached is not None:
            fit, params = cached
        else:
            fit, params = mock_evaluator(g)
            cache.set(g, fit, params)
        evaluated_results.append((fit, params))

    # Evaluator should be invoked exactly twice (once for g_a, once for g_b)
    assert mock_evaluator.call_count == 2
    assert cache.hits == 4
    assert len(evaluated_results) == 6
    assert all(r == (0.85, 2048) for r in evaluated_results)


# ─────────────────────────────────────────────────────────────────────────────
# 4. POPULATION DIVERSITY TRACKING TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_population_diversity_calculation():
    """Verify unique count and diversity ratio calculation for homogeneous and mixed populations."""
    g1 = {'layers': [64], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}
    g2 = {'layers': [128], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}

    # 10 identical individuals -> diversity 1/10 = 0.1
    all_same = [g1.copy() for _ in range(10)]
    div_same = calculate_population_diversity(all_same)
    assert div_same['unique_count'] == 1
    assert div_same['total_count'] == 10
    assert div_same['diversity_ratio'] == pytest.approx(0.10)

    # 5 of g1, 5 of g2 -> diversity 2/10 = 0.2
    mixed = [g1.copy() for _ in range(5)] + [g2.copy() for _ in range(5)]
    div_mixed = calculate_population_diversity(mixed)
    assert div_mixed['unique_count'] == 2
    assert div_mixed['total_count'] == 10
    assert div_mixed['diversity_ratio'] == pytest.approx(0.20)


def test_empty_population_diversity():
    """Verify diversity calculation handles an empty population gracefully without ZeroDivisionError."""
    div = calculate_population_diversity([])
    assert div['unique_count'] == 0
    assert div['total_count'] == 0
    assert div['diversity_ratio'] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. INTEGRATION & COMPATIBILITY WITH PREPROCESSING SEEDING
# ─────────────────────────────────────────────────────────────────────────────

def test_preprocess_reproducible_splits_with_seed():
    """Verify that preprocess respects random_state and produces deterministic splits."""
    np.random.seed(42)
    df = pd.DataFrame({
        'feat1': np.random.randn(40),
        'feat2': np.random.randn(40),
        'target': [0] * 20 + [1] * 20
    })

    X_tr1, X_v1, X_te1, y_tr1, y_v1, y_te1, _, _ = preprocess(df, 'target', random_state=123)
    X_tr2, X_v2, X_te2, y_tr2, y_v2, y_te2, _, _ = preprocess(df, 'target', random_state=123)
    X_tr3, X_v3, X_te3, y_tr3, y_v3, y_te3, _, _ = preprocess(df, 'target', random_state=999)

    np.testing.assert_array_equal(X_tr1, X_tr2)
    np.testing.assert_array_equal(y_tr1, y_tr2)

    # Different seed should yield different split indexing
    assert not np.array_equal(y_tr1, y_tr3)
