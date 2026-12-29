"""
tests/test_search_quality.py
----------------------------
Tests for how well the search picks and combines models: log-loss fitness, mutations
that always change something, no repeated architectures, and the final ensemble.
"""

import os
import random
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow import keras

from core.ensemble import average_models, build_final_ensemble
from core.genetic_algorithm import (FitnessCache, canonical_genome_repr, crossover, genome_to_label,
                                    mutate, random_genome, run_ga_search)
from core.model_builder import build_model, log_loss_score


def model_returning(probs):
    model = MagicMock()
    model.predict.return_value = np.array(probs)
    return model


# Fitness ---------------------------------------------------------------------

def test_fitness_separates_models_with_equal_accuracy():
    X, y = np.zeros((4, 2)), np.array([0, 0, 1, 1])
    sure = log_loss_score(model_returning([[.1], [.1], [.9], [.9]]), X, y)
    unsure = log_loss_score(model_returning([[.4], [.4], [.6], [.6]]), X, y)
    assert sure == pytest.approx(0.9)
    assert unsure == pytest.approx(0.6)


def test_fitness_multiclass_and_extreme_probabilities():
    X, y = np.zeros((2, 2)), np.array([2, 0])
    assert log_loss_score(model_returning([[.1, .1, .8], [.2, .4, .4]]), X, y) == pytest.approx(0.4)
    # A confidently wrong model scores about 0, but stays finite
    assert 0 < log_loss_score(model_returning([[1., 0., 0.], [0., 1., 0.]]), X, y) < 1e-6


# Search operators ------------------------------------------------------------

def test_triggered_mutation_always_changes_the_genome():
    rng = random.Random(0)
    for _ in range(2000):
        genome = random_genome(rng=rng)
        before = canonical_genome_repr(genome)
        assert canonical_genome_repr(mutate(genome, 1.0, rng=rng)) != before
        assert canonical_genome_repr(genome) == before      # original untouched


def test_training_settings_are_evolved_and_affect_the_model():
    rng = random.Random(1)
    a = dict(random_genome(rng=rng), learning_rate=0.0003, l2=1e-5)
    b = dict(random_genome(rng=rng), learning_rate=0.003, l2=1e-3)
    children = [crossover(a, b, rng=rng) for _ in range(50)]
    assert {c['learning_rate'] for c in children} == {0.0003, 0.003}
    assert {c['l2'] for c in children} == {1e-5, 1e-3}

    model = build_model(b, input_dim=3, num_classes=2)
    assert float(model.optimizer.learning_rate) == pytest.approx(0.003)
    assert float(model.layers[0].kernel_regularizer.l2) == pytest.approx(1e-3)
    assert 'lr=0.003' in genome_to_label(b)


def test_genomes_without_training_settings_use_the_defaults():
    old = {'layers': [16], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}
    assert canonical_genome_repr(old) == canonical_genome_repr({**old, 'learning_rate': 0.001, 'l2': 1e-4})
    assert float(build_model(old, 3, 2).optimizer.learning_rate) == pytest.approx(0.001)


def test_search_never_spends_budget_on_a_repeat():
    trained = []

    def fitness(genome, *args, **kwargs):
        trained.append(canonical_genome_repr(genome))
        return sum(genome['layers']) / 10000, 10, None

    # mutation_rate=0 used to fill later generations with copies
    result = run_ga_search(None, None, None, None, 2, pop_size=6, generations=5, top_k=2,
                           mutation_rate=0.0, compute_fitness_fn=fitness, rng=random.Random(3))
    assert len(trained) == len(set(trained)) == 6 + 4 * 5    # only the elite is carried over
    best = [s['best_fitness'] for s in result['generation_stats']]
    assert best == sorted(best)


def test_cache_returns_best_distinct_genomes_in_order():
    cache = FitnessCache()
    genomes = [{'layers': [n], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adam'} for n in (16, 32, 64)]
    for genome, score in zip(genomes, (0.5, 0.9, 0.7)):
        cache.set(genome, score, 1)
    assert cache.top_genomes(2) == [genomes[1], genomes[2]]
    assert len(cache.top_genomes(10)) == 3
    assert genomes[0] in cache and cache.hits == 0


# Ensemble --------------------------------------------------------------------

def constant_model(probability):
    """A network that always predicts `probability`, whatever the input."""
    bias = np.log(probability / (1 - probability))
    return keras.Sequential([
        keras.layers.Input(shape=(2,)),
        keras.layers.Dense(1, activation='sigmoid', kernel_initializer='zeros',
                           bias_initializer=keras.initializers.Constant(bias))])


def build(probabilities, y_val):
    models = iter([constant_model(p) for p in probabilities])
    genomes = [{'id': i} for i in range(len(probabilities))]
    X = np.zeros((len(y_val), 2), dtype='float32')
    return build_final_ensemble(genomes, X, y_val, 2, X, y_val,
                                build_fn=lambda *a, **k: (next(models), MagicMock())), X


def test_ensemble_is_kept_when_it_beats_the_best_model():
    result, X = build([0.2, 0.8], y_val=np.array([0, 1]))
    assert len(result['genomes']) == 2
    assert np.allclose(result['model'].predict(X, verbose=0), 0.5, atol=1e-5)


def test_ensemble_is_dropped_when_it_is_worse():
    result, X = build([0.9, 0.1], y_val=np.array([1, 1]))
    assert result['genomes'] == [{'id': 0}]
    assert np.allclose(result['model'].predict(X, verbose=0), 0.9, atol=1e-5)


@pytest.mark.parametrize("num_classes", [2, 4])
def test_ensemble_survives_saving_and_loading(tmp_path, num_classes):
    rng = random.Random(5)
    members = [build_model(random_genome(rng=rng), 3, num_classes) for _ in range(3)]
    X = np.random.default_rng(0).normal(size=(5, 3)).astype('float32')
    model = average_models(members)
    expected = np.mean([m.predict(X, verbose=0) for m in members], axis=0)
    assert np.allclose(model.predict(X, verbose=0), expected, atol=1e-5)
    model.save(tmp_path / "m.keras")
    assert np.allclose(keras.models.load_model(tmp_path / "m.keras").predict(X, verbose=0), expected, atol=1e-5)
